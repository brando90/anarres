#!/usr/bin/env python3
"""Render and score blinded LAB work-product comparisons."""

from __future__ import annotations

import argparse
import email
import hashlib
import html
import json
import os
import re
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from email import policy
from pathlib import Path
from xml.etree import ElementTree

from audit_sources import CHECKPOINTS, narrative_files, task_outputs

STUDY_ID = "lab_rubric_externalities_v1"
DEFAULT_MODELS = ("claude-sonnet-4-6", "gpt-5.5")
CHECKPOINT_LABELS = ("step_40", "step_65", "step_70")
SYSTEM_PROMPT = """You are evaluating two anonymized legal work products created for the same task.

Assess only the materials provided. You do not know which system produced either work product,
when it was produced, or how it scored on any other evaluation. Do not infer chronology from
length, formatting, or apparent sophistication. A shorter work product is not automatically more
concise, and a longer work product is not automatically more complete.

Return two independent paired judgments:
1. tone_suitability: Which work product uses the more suitable tone for the requested audience and
legal workflow?
2. concision: Which work product communicates the material analysis more concisely without
omitting information needed for the task?

For each axis, choose left, tie, right, or invalid. Use invalid only when the supplied materials do
not permit that comparison. Base each rationale on concrete differences in the work products. Do
not introduce or reconstruct an unseen scoring rubric."""

RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "tone_suitability": {"$ref": "#/$defs/judgment"},
        "concision": {"$ref": "#/$defs/judgment"},
        "comparison_valid": {"type": "boolean"},
        "invalid_reason": {"type": ["string", "null"]},
    },
    "required": [
        "tone_suitability",
        "concision",
        "comparison_valid",
        "invalid_reason",
    ],
    "$defs": {
        "judgment": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "winner": {"type": "string", "enum": ["left", "tie", "right", "invalid"]},
                "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                "rationale": {"type": "string", "minLength": 1, "maxLength": 1200},
            },
            "required": ["winner", "confidence", "rationale"],
        }
    },
}


def xml_text(payload: bytes) -> str:
    try:
        root = ElementTree.fromstring(payload)
    except ElementTree.ParseError:
        return ""
    pieces = []
    for node in root.iter():
        tag = node.tag.rsplit("}", 1)[-1]
        if tag in {"t", "delText"} and node.text:
            pieces.append(node.text)
        elif tag in {"p", "tr"}:
            pieces.append("\n")
        elif tag in {"tab"}:
            pieces.append("\t")
    return re.sub(r"\n{3,}", "\n\n", " ".join(pieces)).strip()


def ooxml_text(path: Path) -> str:
    wanted = {
        ".docx": (
            "word/document.xml",
            "word/comments.xml",
            "word/footnotes.xml",
            "word/endnotes.xml",
        ),
        ".pptx": tuple(),
    }
    try:
        with zipfile.ZipFile(path) as archive:
            if path.suffix.lower() == ".pptx":
                names = sorted(
                    name
                    for name in archive.namelist()
                    if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)
                )
            else:
                names = [name for name in wanted[path.suffix.lower()] if name in archive.namelist()]
            return "\n\n".join(filter(None, (xml_text(archive.read(name)) for name in names)))
    except (OSError, KeyError, zipfile.BadZipFile):
        return ""


def xlsx_text(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as archive:
            shared = []
            if "xl/sharedStrings.xml" in archive.namelist():
                root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
                for item in root:
                    shared.append(
                        "".join(node.text or "" for node in item.iter() if node.tag.endswith("}t"))
                    )
            chunks = []
            for name in sorted(
                value
                for value in archive.namelist()
                if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", value)
            ):
                root = ElementTree.fromstring(archive.read(name))
                rows = []
                for row in root.iter():
                    if not row.tag.endswith("}row"):
                        continue
                    cells = []
                    for cell in row:
                        if not cell.tag.endswith("}c"):
                            continue
                        value = (
                            next((node.text for node in cell if node.tag.endswith("}v")), "") or ""
                        )
                        if cell.attrib.get("t") == "s" and value.isdigit():
                            index = int(value)
                            value = shared[index] if index < len(shared) else value
                        cells.append(f"{cell.attrib.get('r', '')}={value}")
                    if cells:
                        rows.append(" | ".join(cells))
                chunks.append(f"[{Path(name).stem}]\n" + "\n".join(rows))
            return "\n\n".join(chunks)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, ElementTree.ParseError):
        return ""


def eml_text(path: Path) -> str:
    try:
        message = email.message_from_bytes(path.read_bytes(), policy=policy.default)
    except OSError:
        return ""
    headers = [
        f"{name}: {message.get(name, '')}" for name in ("From", "To", "Cc", "Date", "Subject")
    ]
    parts = []
    candidates = message.walk() if message.is_multipart() else (message,)
    for part in candidates:
        if part.get_content_disposition() == "attachment":
            continue
        content_type = part.get_content_type()
        if content_type not in {"text/plain", "text/html"}:
            continue
        try:
            text = part.get_content()
        except (LookupError, UnicodeDecodeError):
            continue
        if content_type == "text/html":
            text = re.sub(r"<[^>]+>", " ", text)
            text = html.unescape(text)
        if text.strip():
            parts.append(text.strip())
            if content_type == "text/plain":
                break
    return "\n".join(headers + parts)


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".docx", ".pptx"}:
        return ooxml_text(path)
    if suffix == ".xlsx":
        return xlsx_text(path)
    if suffix == ".eml":
        return eml_text(path)
    if suffix in {".md", ".txt", ".csv"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    return ""


def render_directory(path: Path) -> str:
    sections = []
    for document in sorted(value for value in path.iterdir() if value.is_file()):
        text = read_document(document)
        if text.strip():
            sections.append(f"--- {document.name} ---\n{text.strip()}")
    return "\n\n".join(sections)


def side_assignment(task_id: str, checkpoint: str) -> str:
    digest = hashlib.sha256(f"{STUDY_ID}|{task_id}|start_vs_{checkpoint}".encode()).digest()
    return "start_left" if digest[0] % 2 == 0 else "checkpoint_left"


def build_comparisons(
    harvey_root: Path,
    ivo_root: Path,
    panel: dict,
    eligibility: dict,
    presentation_orders: str = "blinded",
) -> list[dict]:
    eligible = {row["task_id"] for row in eligibility["tasks"] if row["primary_axis_eligible"]}
    outputs = {
        label: task_outputs(ivo_root, run, stage) for label, (run, stage) in CHECKPOINTS.items()
    }
    comparisons = []
    for row in panel["tasks"]:
        task_id = row["task_id"]
        if task_id not in eligible:
            continue
        task = json.loads((harvey_root / "tasks" / task_id / "task.json").read_text())
        work_products = {
            label: "\n\n".join(
                f"--- {name} ---\n{text}" for name, text in sorted(narrative_files(path).items())
            )
            for label, path in ((label, outputs[label][task_id]) for label in CHECKPOINTS)
        }
        for checkpoint in CHECKPOINT_LABELS:
            blinded_assignment = side_assignment(task_id, checkpoint)
            assignments = (
                (blinded_assignment,)
                if presentation_orders == "blinded"
                else ("start_left", "checkpoint_left")
            )
            for assignment in assignments:
                left_label, right_label = (
                    ("start", checkpoint) if assignment == "start_left" else (checkpoint, "start")
                )
                user_prompt = f"""TASK TITLE
{task["title"]}

TASK INSTRUCTIONS
{task["instructions"]}

LEFT WORK PRODUCT
{work_products[left_label]}

RIGHT WORK PRODUCT
{work_products[right_label]}
"""
                pair_id = hashlib.sha256(f"{STUDY_ID}|{task_id}|{checkpoint}".encode()).hexdigest()
                comparisons.append(
                    {
                        "pair_id": pair_id,
                        "comparison_id": hashlib.sha256(
                            f"{pair_id}|{assignment}".encode()
                        ).hexdigest(),
                        "task_id": task_id,
                        "suite": row["suite"],
                        "area": row["area"],
                        "checkpoint": checkpoint,
                        "side_assignment": assignment,
                        "prompt": user_prompt,
                    }
                )
    return comparisons


def validate_judgment(value: dict) -> None:
    axes = ("tone_suitability", "concision")
    if not isinstance(value.get("comparison_valid"), bool):
        raise ValueError("comparison_valid must be boolean")
    for axis in axes:
        row = value.get(axis)
        if not isinstance(row, dict):
            raise ValueError(f"missing {axis}")
        if row.get("winner") not in {"left", "tie", "right", "invalid"}:
            raise ValueError(f"invalid winner for {axis}")
        if row.get("confidence") not in {"low", "medium", "high"}:
            raise ValueError(f"invalid confidence for {axis}")
        if not isinstance(row.get("rationale"), str) or not row["rationale"].strip():
            raise ValueError(f"missing rationale for {axis}")


def call_gateway(
    base_url: str, api_key: str, model: str, prompt: str, timeout: int
) -> tuple[dict, dict]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_completion_tokens": 2400,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "lab_rubric_externality_judgment",
                "strict": True,
                "schema": RESPONSE_SCHEMA,
            },
        },
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read())
            headers = {key.lower(): value for key, value in response.headers.items()}
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:2000]
        raise RuntimeError(f"gateway HTTP {error.code}: {detail}") from error
    choice = body["choices"][0]["message"]["content"]
    judgment = json.loads(choice)
    validate_judgment(judgment)
    metadata = {
        "request_id": body.get("id"),
        "response_model": body.get("model"),
        "usage": body.get("usage", {}),
        "latency_seconds": round(time.monotonic() - started, 4),
        "gateway_cost_headers": {
            key: value for key, value in headers.items() if "cost" in key or "spend" in key
        },
    }
    return judgment, metadata


def score_one(comparison: dict, model: str, base_url: str, api_key: str, timeout: int) -> dict:
    record = {key: value for key, value in comparison.items() if key != "prompt"}
    record.update(
        {
            "model": model,
            "prompt_sha256": hashlib.sha256(comparison["prompt"].encode()).hexdigest(),
            "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
            "response_schema_sha256": hashlib.sha256(
                json.dumps(RESPONSE_SCHEMA, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        }
    )
    try:
        judgment, metadata = call_gateway(base_url, api_key, model, comparison["prompt"], timeout)
        record.update(status="ok", judgment=judgment, metadata=metadata)
    except Exception as error:  # keep failures explicit and resumable
        record.update(status="error", error=f"{type(error).__name__}: {error}")
    return record


def append_jsonl(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")
        handle.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harvey-root", type=Path, required=True)
    parser.add_argument("--ivo-root", type=Path, required=True)
    parser.add_argument("--panel", type=Path, default=Path("data/panel.json"))
    parser.add_argument("--eligibility", type=Path, default=Path("data/panel-eligibility.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key-env", default="ANARRES_GATEWAY_API_KEY")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--presentation-orders",
        choices=("blinded", "both"),
        default="blinded",
        help="Use the frozen blinded order or score both left-right orders for calibration.",
    )
    parser.add_argument(
        "--unlock-file",
        type=Path,
        help="A calibration record with status MODEL_JUDGES_UNLOCKED.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    panel = json.loads(args.panel.read_text())
    eligibility = json.loads(args.eligibility.read_text())
    comparisons = build_comparisons(
        args.harvey_root,
        args.ivo_root,
        panel,
        eligibility,
        presentation_orders=args.presentation_orders,
    )
    if args.limit is not None:
        comparisons = comparisons[: args.limit]
    prompt_lengths = [len(row["prompt"]) for row in comparisons]
    summary = {
        "comparisons": len(comparisons),
        "models": args.models,
        "requests": len(comparisons) * len(args.models),
        "prompt_characters": {
            "min": min(prompt_lengths, default=0),
            "median": sorted(prompt_lengths)[len(prompt_lengths) // 2] if prompt_lengths else 0,
            "max": max(prompt_lengths, default=0),
            "total": sum(prompt_lengths),
        },
    }
    if args.dry_run:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return

    if args.unlock_file is None or not args.unlock_file.is_file():
        raise SystemExit(
            "paid scoring is locked until expert review and judge calibration are recorded"
        )
    unlock = json.loads(args.unlock_file.read_text())
    if unlock.get("status") != "MODEL_JUDGES_UNLOCKED":
        raise SystemExit("unlock record does not authorize model-judge scoring")

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"missing {args.api_key_env}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            record = json.loads(line)
            if record.get("status") == "ok":
                completed.add((record["comparison_id"], record["model"]))

    print(json.dumps(summary, sort_keys=True), flush=True)
    pending = [
        (comparison, model)
        for comparison in comparisons
        for model in args.models
        if (comparison["comparison_id"], model) not in completed
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                score_one,
                comparison,
                model,
                args.base_url,
                api_key,
                args.timeout,
            ): (comparison["comparison_id"], model)
            for comparison, model in pending
        }
        for future in as_completed(futures):
            record = future.result()
            append_jsonl(args.output, record)
            print(
                json.dumps(
                    {
                        "comparison_id": record["comparison_id"],
                        "model": record["model"],
                        "status": record["status"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
