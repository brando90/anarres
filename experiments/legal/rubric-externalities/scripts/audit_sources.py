#!/usr/bin/env python3
"""Audit rubric coverage and deterministic work-product length."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import zipfile
from pathlib import Path
from xml.etree import ElementTree

CHECKPOINTS = {
    "start": ("base_model", "eval_base"),
    "step_40": ("run_16x16_v6", "eval_round_005"),
    "step_65": ("run_16x8_v12", "eval_round_005"),
    "step_70": ("run_16x8_v13", "eval_round_005"),
}
WORD_PATTERN = re.compile(r"\b[\w’'-]+\b")
CONCISION_PATTERN = re.compile(r"\bconcis(?:e|ely|ion|eness)\b", re.IGNORECASE)
TONE_PATTERN = re.compile(r"\btone\b", re.IGNORECASE)
FALSE_POSITIVE_TONE_TITLES = {
    "Policy discloses what voice data is captured (vocal tone, cadence, pitch, speech patterns)",
    "Policy discloses voice recording data collection",
}


def read_docx(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as archive:
            xml = archive.read("word/document.xml")
        root = ElementTree.fromstring(xml)
    except (KeyError, OSError, zipfile.BadZipFile, ElementTree.ParseError):
        return ""
    return " ".join((node.text or "") for node in root.iter() if node.tag.endswith("}t"))


def narrative_files(output: Path) -> dict[str, str]:
    if not output.exists():
        return {}
    found = {}
    for path in output.iterdir():
        if not path.is_file() or path.name == "response.md":
            continue
        if path.suffix.lower() == ".docx":
            text = read_docx(path)
        elif path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
        else:
            continue
        if text.strip():
            found[path.name] = text
    return found


def task_outputs(root: Path, run: str, stage: str) -> dict[str, Path]:
    episode_root = root / "train" / "deepseek-v4-flash" / run / "episodes" / stage
    return {
        task_dir.name.replace("__", "/"): task_dir / "rollout_0" / "output"
        for task_dir in episode_root.iterdir()
        if task_dir.is_dir()
    }


def audit(harvey_root: Path, ivo_root: Path) -> dict:
    outputs = {
        label: task_outputs(ivo_root, run, stage) for label, (run, stage) in CHECKPOINTS.items()
    }
    validation_tasks = set(outputs["start"])

    criterion_count = 0
    tone_matches = []
    concision_matches = []
    for task_id in sorted(validation_tasks):
        task = json.loads((harvey_root / "tasks" / task_id / "task.json").read_text())
        for criterion in task["criteria"]:
            criterion_count += 1
            text = f"{criterion.get('title', '')} {criterion.get('match_criteria', '')}"
            if TONE_PATTERN.search(text):
                tone_matches.append((task_id, criterion["id"], criterion["title"]))
            if CONCISION_PATTERN.search(text):
                concision_matches.append((task_id, criterion["id"], criterion["title"]))

    output_tone = [row for row in tone_matches if row[2] not in FALSE_POSITIVE_TONE_TITLES]
    common = set.intersection(*(set(value) for value in outputs.values()))
    paired_counts = []
    for task_id in sorted(common):
        files = {label: narrative_files(task_map[task_id]) for label, task_map in outputs.items()}
        names = [set(value) for value in files.values()]
        if not names[0] or any(value != names[0] for value in names[1:]):
            continue
        counts = {
            label: sum(len(WORD_PATTERN.findall(text)) for text in value.values())
            for label, value in files.items()
        }
        paired_counts.append(counts)

    length = {}
    for label in CHECKPOINTS:
        values = [row[label] for row in paired_counts]
        record = {
            "mean_words": round(statistics.mean(values), 4),
            "median_words": statistics.median(values),
        }
        if label != "start":
            ratios = [row[label] / row["start"] for row in paired_counts if row["start"]]
            record.update(
                {
                    "median_paired_ratio_to_start": round(statistics.median(ratios), 4),
                    "fraction_longer_than_start": round(
                        sum(ratio > 1 for ratio in ratios) / len(ratios), 4
                    ),
                }
            )
        length[label] = record

    return {
        "task_count": len(validation_tasks),
        "criterion_count": criterion_count,
        "output_tone_criteria": len(output_tone),
        "tasks_with_output_tone_criteria": len({row[0] for row in output_tone}),
        "concision_criteria": len(concision_matches),
        "tasks_with_concision_criteria": len({row[0] for row in concision_matches}),
        "literal_tone_matches": len(tone_matches),
        "literal_tone_false_positives": len(tone_matches) - len(output_tone),
        "strict_length_subset_tasks": len(paired_counts),
        "word_count_method": (
            "Count Unicode word tokens in non-empty DOCX, Markdown, or text deliverables "
            "other than response.md when the exact deliverable filename set is present at "
            "all four checkpoints."
        ),
        "length_by_checkpoint": length,
        "interpretation": (
            "Length is a deterministic artifact property, not an independent quality judgment."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harvey-root", type=Path, required=True)
    parser.add_argument("--ivo-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.harvey_root, args.ivo_root)
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
