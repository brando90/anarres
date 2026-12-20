#!/usr/bin/env python3
"""Render pinned clinical-documentation tasks without changing source content."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

MTS_FILES = {
    "candidate": ["MTS-Dialog-TrainingSet.csv"],
    "development": ["MTS-Dialog-ValidationSet.csv"],
    "prospective": [
        "MTS-Dialog-TestSet-1-MEDIQA-Chat-2023.csv",
        "MTS-Dialog-TestSet-2-MEDIQA-Sum-2023.csv",
    ],
}

ACI_FILES = {
    "candidate": ["train.csv"],
    "development": ["valid.csv"],
    "prospective": [
        "clinicalnlp_taskB_test1.csv",
        "clinicalnlp_taskC_test2.csv",
        "clef_taskC_test3.csv",
    ],
}

MTS_SPLIT_NAMES = {
    "MTS-Dialog-TrainingSet.csv": "train",
    "MTS-Dialog-ValidationSet.csv": "validation",
    "MTS-Dialog-TestSet-1-MEDIQA-Chat-2023.csv": "test1",
    "MTS-Dialog-TestSet-2-MEDIQA-Sum-2023.csv": "test2",
}

ACI_SPLIT_NAMES = {
    "train.csv": "train",
    "valid.csv": "validation",
    "clinicalnlp_taskB_test1.csv": "test1",
    "clinicalnlp_taskC_test2.csv": "test2",
    "clef_taskC_test3.csv": "test3",
}


def digest_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_digest(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def clean(value: str) -> str:
    return value.replace("\r\n", "\n").replace("\r", "\n").strip()


def pair_digest(dialogue: str, reference: str) -> str:
    normalized = " ".join(dialogue.split()) + "\n" + " ".join(reference.split())
    return digest_text(normalized)


def render_record(
    task_id: str,
    source: str,
    partition: str,
    dialogue: str,
    reference: str,
    section: str,
) -> dict:
    if source == "mts_dialog":
        instruction = (
            "Write only the requested clinical-note section. Use only information supported "
            "by the conversation. Do not add absent findings, diagnoses, treatments, or plans."
        )
        request = f"SECTION\n{section}\n\nCONVERSATION\n{dialogue}"
    else:
        instruction = (
            "Write a complete clinical visit note from the conversation. Use only information "
            "supported by the conversation. Do not add absent findings, diagnoses, treatments, "
            "or plans."
        )
        request = f"CONVERSATION\n{dialogue}"
    core = {
        "task_id": task_id,
        "source": source,
        "partition": partition,
        "section": section,
        "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": request},
        ],
        "reference": reference,
        "source_sha256": digest_text(dialogue),
        "reference_sha256": digest_text(reference),
    }
    return {**core, "render_sha256": canonical_digest(core)}


def mts_rows(root: Path, partition: str) -> list[dict]:
    records = []
    protected = set()
    if partition == "candidate":
        for protected_partition in ("development", "prospective"):
            for filename in MTS_FILES[protected_partition]:
                path = root / "Main-Dataset" / filename
                with path.open(encoding="utf-8-sig", newline="") as handle:
                    for row in csv.DictReader(handle):
                        protected.add(
                            pair_digest(clean(row["dialogue"]), clean(row["section_text"]))
                        )
    seen = set()
    for filename in MTS_FILES[partition]:
        path = root / "Main-Dataset" / filename
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                dialogue = clean(row["dialogue"])
                reference = clean(row["section_text"])
                content_digest = pair_digest(dialogue, reference)
                if content_digest in protected or content_digest in seen:
                    continue
                seen.add(content_digest)
                section = row["section_header"].strip().upper()
                identity = f"mts_dialog:{MTS_SPLIT_NAMES[filename]}:{row['ID']}"
                records.append(
                    render_record(identity, "mts_dialog", partition, dialogue, reference, section)
                )
    return records


def aci_rows(root: Path, partition: str) -> list[dict]:
    records = []
    for filename in ACI_FILES[partition]:
        path = root / "data" / "challenge_data" / filename
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                dialogue = clean(row["dialogue"])
                reference = clean(row["note"])
                identity = f"aci_bench:{ACI_SPLIT_NAMES[filename]}:{row['encounter_id']}"
                records.append(
                    render_record(
                        identity, "aci_bench", partition, dialogue, reference, "FULL_NOTE"
                    )
                )
    return records


def render(mts_root: Path, aci_root: Path, partition: str) -> list[dict]:
    rows = mts_rows(mts_root, partition) + aci_rows(aci_root, partition)
    task_ids = [row["task_id"] for row in rows]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("rendered task identities are not unique")
    return sorted(rows, key=lambda row: row["task_id"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mts-dialog", type=Path, required=True)
    parser.add_argument("--aci-bench", type=Path, required=True)
    parser.add_argument("--partition", choices=sorted(MTS_FILES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = render(args.mts_dialog, args.aci_bench, args.partition)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"partition": args.partition, "tasks": len(rows)}, sort_keys=True))


if __name__ == "__main__":
    main()
