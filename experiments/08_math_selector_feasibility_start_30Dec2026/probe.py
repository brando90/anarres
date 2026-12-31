"""Run the candidate probe. Point HF_HOME_PRIMARY and HF_HOME_ALT at read-only caches."""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "surrogate-models/prospective-natural-math-rl-v2"
SCRIPT = OLD / "run_natural_math_prospective_rl.py"
COHORTS = tuple(f"cohort_{i}" for i in range(6, 14))
SOURCE = "bd582a75dd395e43f5c4ea5fa06651e69df7eb4253170d5e7d4ab60edeb4fad2"
ORIGINAL = "6ee2db9c2077eade3a9779f95a7f4f6712b1881f0a8c7926a81e6b6a4952c38c"
DATA = (
    ("openai___gsm8k/main/0.0.0/740312add88f781978c0658806c59bc2815b9866", "gsm8k"),
    (
        "DigitalLearningGmbH___math-lighteval/default/0.0.0/0530c78699ea5e8eb5530600900e1f328b48acad",
        "math-lighteval",
    ),
)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


require(digest(SCRIPT) == SOURCE, "upstream script changed")
spec = importlib.util.spec_from_file_location("natural_math_v2", SCRIPT)
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)


def save(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n")
    tmp.replace(path)


def split(out):
    from datasets import Dataset

    old = OLD / "results/natural_math_cohorts.json"
    require(digest(old) == ORIGINAL, "old split changed")
    root = Path(os.environ["HF_HOME_PRIMARY"]) / "datasets"
    files = [
        root / folder / f"{stem}-{part}.arrow"
        for folder, stem in DATA
        for part in ("train", "test")
    ]
    doc = v2.build_natural_disjoint_cohorts(
        *(list(Dataset.from_file(str(f))) for f in files), n_cohorts=14
    )
    for cid, rows in json.loads(old.read_text())["cohorts"].items():
        require(doc["cohorts"][cid] == rows, f"{cid} differs from original")
    require(doc["total_unique_tasks_allocated"] == 4704, "split size")
    manifest = {"input_sha256": {f.name: digest(f) for f in files}, "cohorts": {}}
    tasks = {}
    for cid in COHORTS:
        data = doc["cohorts"][cid]
        tasks[cid] = {}
        ids = {"eval": [t["task_id"] for t in data["eval_tasks"]]}
        for env, pool in data["environments"].items():
            ordered = sorted(pool, key=lambda t: v2.sha256_str("w4::" + t["task_id"]))
            ids[env] = [t["task_id"] for t in ordered]
            tasks[cid][env] = ordered[:16]
        manifest["cohorts"][cid] = ids
    path = out / "manifest.json"
    if path.exists():
        require(json.loads(path.read_text()) == manifest, "manifest changed")
    else:
        save(path, manifest)
    print("split validated", digest(path), flush=True)
    return tasks


def seed_for(i, cid, j):
    return 20261230 + 1000 * i + 10 * int(cid.split("_")[1]) + j


def run(out, tasks, batch):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    for i, policy in enumerate(v2.NOMINATED_POLICIES):
        pid = policy["policy_id"]
        if all((out / f"{pid}_{cid}.json").exists() for cid in COHORTS):
            continue
        snapshot = Path(v2._resolve_model_dir(policy))
        require(snapshot.name == policy["revision"] and snapshot.is_dir(), "unpinned checkpoint")
        tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            snapshot, torch_dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
        ).eval()
        print("loaded", pid, torch.cuda.get_device_name(0), flush=True)
        for cid in COHORTS:
            path = out / f"{pid}_{cid}.json"
            if path.exists():
                continue
            panel = {
                "model": pid,
                "cohort": cid,
                "revision": policy["revision"],
                "batch": batch,
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "device": torch.cuda.get_device_name(0),
                "manifest": digest(out / "manifest.json"),
                "environments": {},
            }
            for j, env in enumerate(v2.ENV_NAMES):
                start = time.monotonic()
                seed = seed_for(i, cid, j)
                rows, stats = v2.evaluate_policy_on_tasks(
                    model,
                    tok,
                    tasks[cid][env],
                    group_size=8,
                    temperature=0.7,
                    batch_size=batch,
                    seed=seed,
                )
                require(
                    stats["scored_attempts"] == 128 and not stats["infra_errors"], "incomplete cell"
                )
                panel["environments"][env] = {
                    "seed": seed,
                    "items": [
                        [
                            row["task_id"],
                            "".join(str(a["strict_pass"]) for a in row["attempts"]),
                            [a["generated_tokens"] for a in row["attempts"]],
                        ]
                        for row in rows
                    ],
                }
                print(
                    pid,
                    cid,
                    env,
                    "seconds",
                    round(time.monotonic() - start, 2),
                    "peak MiB",
                    torch.cuda.max_memory_allocated() // 2**20,
                    flush=True,
                )
            save(path, panel)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split-only", action="store_true")
    parser.add_argument("--batch", type=int, choices=(32, 128), default=128)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    selected = split(args.out)
    if not args.split_only:
        run(args.out, selected, args.batch)
