#!/usr/bin/env python3
"""Qualify the pinned PriMock57 layout without copying clinical text."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

EXPECTED_REVISION = "cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5"
LFS_PREFIX = b"version https://git-lfs.github.com/spec/v1\n"
REQUIRED_COLUMNS = {
    "Evaluator",
    "Consultation",
    "Model",
    "Evaluator Note",
    "Model Note",
    "Post-edited note",
    "Post-edit time",
    "Incorrect statements",
    "Omissions",
    "Other Issues",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encounter_id(value: str) -> str:
    match = re.fullmatch(r"day0*(\d+)_consultation0*(\d+)", value.lower())
    if match is None:
        raise ValueError(f"invalid encounter identity: {value}")
    return f"day{int(match.group(1))}_consultation{int(match.group(2)):02d}"


def repository_revision(root: Path) -> str:
    completed = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def audit(root: Path, expected_revision: str | None = None) -> dict:
    if expected_revision is not None:
        revision = repository_revision(root)
        if revision != expected_revision:
            raise ValueError(f"expected PriMock57 revision {expected_revision}, found {revision}")
    else:
        revision = None

    note_paths = sorted((root / "notes").glob("*.json"))
    if len(note_paths) != 57:
        raise ValueError("PriMock57 must contain exactly 57 note records")
    notes = {}
    for path in note_paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        if set(record) != {"day", "consultation", "presenting_complaint", "note", "highlights"}:
            raise ValueError(f"{path}: unexpected note fields")
        identity = encounter_id(f"day{record['day']}_consultation{record['consultation']}")
        if encounter_id(path.stem) != identity:
            raise ValueError(f"{path}: filename and note identity disagree")
        if identity in notes:
            raise ValueError(f"duplicate note identity: {identity}")
        notes[identity] = path

    transcript_paths = sorted((root / "transcripts").glob("*.TextGrid"))
    if len(transcript_paths) != 114:
        raise ValueError("PriMock57 must contain two speaker transcripts for each encounter")
    transcript_speakers: dict[str, set[str]] = {}
    for path in transcript_paths:
        match = re.fullmatch(r"(.+)_(doctor|patient)", path.stem)
        if match is None:
            raise ValueError(f"{path}: invalid transcript filename")
        identity = encounter_id(match.group(1))
        transcript_speakers.setdefault(identity, set()).add(match.group(2))
    if set(transcript_speakers) != set(notes):
        raise ValueError("note and transcript encounter identities disagree")
    if any(speakers != {"doctor", "patient"} for speakers in transcript_speakers.values()):
        raise ValueError("every encounter must have doctor and patient transcripts")

    audio_paths = sorted((root / "audio").glob("*.wav"))
    if len(audio_paths) != 114:
        raise ValueError("PriMock57 must declare two audio files for each encounter")
    pointer_count = sum(path.read_bytes()[: len(LFS_PREFIX)] == LFS_PREFIX for path in audio_paths)

    results_path = root / "human_eval_data" / "results.csv"
    with results_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if set(reader.fieldnames or []) != REQUIRED_COLUMNS:
            raise ValueError("PriMock57 human-evaluation columns changed")
        rows = list(reader)
    if len(rows) != 1425:
        raise ValueError("PriMock57 must contain exactly 1,425 human-evaluation rows")
    evaluators = Counter(row["Evaluator"] for row in rows)
    if len(evaluators) != 5 or set(evaluators.values()) != {285}:
        raise ValueError("each of five evaluators must contribute 285 rows")
    human_encounters = Counter(encounter_id(row["Consultation"]) for row in rows)
    if set(human_encounters) != set(notes) or set(human_encounters.values()) != {25}:
        raise ValueError("each encounter must have 25 human-evaluation rows")
    if any(not row["Model"].strip() for row in rows):
        raise ValueError("every human-evaluation row must identify its note source")
    missing_post_edit_times = 0
    for row in rows:
        if row["Post-edit time"] == "!!DATA LOST!!":
            missing_post_edit_times += 1
            continue
        try:
            value = float(row["Post-edit time"])
        except ValueError as error:
            raise ValueError("post-edit time must be numeric") from error
        if value < 0:
            raise ValueError("post-edit time must be non-negative")

    metric_path = root / "human_eval_data" / "metric-scores.json"
    metric_rows = json.loads(metric_path.read_text(encoding="utf-8"))
    if not isinstance(metric_rows, list) or len(metric_rows) != 1425:
        raise ValueError("metric-scores.json must contain 1,425 rows")

    checklist_paths = sorted((root / "consultation_checklists").rglob("*.xlsx"))
    identity_files = note_paths + transcript_paths + [results_path, metric_path] + checklist_paths
    identities = [f"{path.relative_to(root).as_posix()}:{sha256(path)}" for path in identity_files]
    identity_set_sha256 = hashlib.sha256("\n".join(sorted(identities)).encode()).hexdigest()

    return {
        "schema_version": 1,
        "study_id": "clinical_documentation_environment_selection_v1",
        "source_id": "primock57",
        "status": "QUALIFIED_FOR_EXTERNAL_TRANSCRIPT_EVALUATION",
        "revision": revision,
        "encounters": len(notes),
        "speaker_transcripts": len(transcript_paths),
        "human_evaluation_rows": len(rows),
        "post_edit_times_available": len(rows) - missing_post_edit_times,
        "post_edit_times_declared_lost": missing_post_edit_times,
        "evaluators": len(evaluators),
        "note_sources": len({row["Model"] for row in rows}),
        "consultation_checklists": len(checklist_paths),
        "audio_files_declared": len(audio_paths),
        "audio_lfs_pointers": pointer_count,
        "audio_materialized": pointer_count == 0,
        "transcript_only_evaluation_ready": True,
        "identity_set_sha256": identity_set_sha256,
        "artifacts": {
            "human_evaluation_sha256": sha256(results_path),
            "metric_scores_sha256": sha256(metric_path),
        },
        "boundary": (
            "mock primary-care encounters support external transcript and clinician-edit "
            "evaluation; they do not establish clinical effectiveness"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--expected-revision", default=EXPECTED_REVISION)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.repository, args.expected_revision)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps({"status": result["status"], "encounters": result["encounters"]}, sort_keys=True)
    )


if __name__ == "__main__":
    main()
