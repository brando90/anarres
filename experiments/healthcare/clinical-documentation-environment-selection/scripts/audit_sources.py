#!/usr/bin/env python3
"""Audit pinned clinical-documentation sources without copying source text."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MTS_FILES = {
    "train": "Main-Dataset/MTS-Dialog-TrainingSet.csv",
    "validation": "Main-Dataset/MTS-Dialog-ValidationSet.csv",
    "test_1": "Main-Dataset/MTS-Dialog-TestSet-1-MEDIQA-Chat-2023.csv",
    "test_2": "Main-Dataset/MTS-Dialog-TestSet-2-MEDIQA-Sum-2023.csv",
}
ACI_FILES = {
    "train": "data/challenge_data/train.csv",
    "validation": "data/challenge_data/valid.csv",
    "test_1": "data/challenge_data/clinicalnlp_taskB_test1.csv",
    "test_2": "data/challenge_data/clinicalnlp_taskC_test2.csv",
    "test_3": "data/challenge_data/clef_taskC_test3.csv",
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def revision(path: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def read_csv(path: Path, required: set[str]) -> tuple[list[dict[str, str]], list[str]]:
    if not path.is_file():
        raise ValueError(f"missing source file: {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        missing = required - set(fields)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: source split is empty")
    return rows, fields


def content_digest(dialogue: str, note: str) -> str:
    normalized = " ".join(dialogue.split()) + "\n" + " ".join(note.split())
    return sha256_bytes(normalized.encode("utf-8"))


def split_record(
    path: Path,
    rows: list[dict[str, str]],
    id_field: str,
    dialogue_field: str,
    note_field: str,
) -> dict:
    identifiers = [str(row[id_field]).strip() for row in rows]
    if any(not value for value in identifiers):
        raise ValueError(f"{path}: blank task identity")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(f"{path}: duplicate task identity")
    digest_to_ids: dict[str, list[str]] = {}
    for identifier, row in zip(identifiers, rows, strict=True):
        digest = content_digest(row[dialogue_field], row[note_field])
        digest_to_ids.setdefault(digest, []).append(identifier)
    digests = list(digest_to_ids)
    return {
        "count": len(rows),
        "unique_content_count": len(digests),
        "duplicate_content_rows": len(rows) - len(digests),
        "file_sha256": sha256_bytes(path.read_bytes()),
        "identity_set_sha256": sha256_bytes("\n".join(sorted(identifiers)).encode()),
        "content_digests": sorted(digests),
        "digest_to_ids": digest_to_ids,
    }


def overlap_matrix(splits: dict[str, dict]) -> list[dict]:
    result = []
    names = sorted(splits)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            overlap = set(splits[left]["content_digests"]) & set(splits[right]["content_digests"])
            result.append(
                {
                    "left": left,
                    "right": right,
                    "exact_content_overlap": len(overlap),
                    "overlap_content_sha256": sorted(overlap),
                }
            )
    return result


def audit_mts(
    path: Path,
    expected_revision: str,
    expected_counts: dict[str, int],
    required_exclusions: list[dict],
) -> dict:
    observed_revision = revision(path)
    if observed_revision != expected_revision:
        raise ValueError("MTS-Dialog revision differs from SOURCES.json")
    license_text = (path / "LICENSE.txt").read_text(encoding="utf-8")
    if "Creative Commons Attribution 4.0" not in license_text:
        raise ValueError("MTS-Dialog license text does not identify CC BY 4.0")
    splits = {}
    for name, relative in MTS_FILES.items():
        source_path = path / relative
        rows, _ = read_csv(source_path, {"ID", "section_header", "section_text", "dialogue"})
        record = split_record(source_path, rows, "ID", "dialogue", "section_text")
        if record["count"] != expected_counts[name]:
            raise ValueError(f"MTS-Dialog {name} count differs from SOURCES.json")
        record["section_count"] = len({row["section_header"].strip().upper() for row in rows})
        splits[name] = record
    overlaps = overlap_matrix(splits)
    allowed = {item["content_sha256"] for item in required_exclusions}
    observed_train_target = {
        digest
        for item in overlaps
        if "train" in (item["left"], item["right"])
        for digest in item["overlap_content_sha256"]
    }
    unexpected = [
        item
        for item in overlaps
        if item["exact_content_overlap"]
        and (
            "train" not in (item["left"], item["right"])
            or not set(item["overlap_content_sha256"]).issubset(allowed)
        )
    ]
    exclusions_verified = observed_train_target == allowed and not unexpected
    return {
        "source_id": "mts_dialog",
        "revision": observed_revision,
        "license": "CC-BY-4.0",
        "splits": {
            name: {k: v for k, v in record.items() if k not in ("content_digests", "digest_to_ids")}
            for name, record in splits.items()
        },
        "cross_split_overlap": overlaps,
        "required_training_exclusions": required_exclusions,
        "training_exclusions_verified": exclusions_verified,
        "cross_split_integrity_passed": exclusions_verified,
    }


def audit_aci(path: Path, expected_revision: str, expected_counts: dict[str, int]) -> dict:
    observed_revision = revision(path)
    if observed_revision != expected_revision:
        raise ValueError("ACI-Bench revision differs from SOURCES.json")
    readme = (path / "README.md").read_text(encoding="utf-8")
    if "Creative Commons Attribution 4.0" not in readme:
        raise ValueError("ACI-Bench README does not identify CC BY 4.0")
    splits = {}
    for name, relative in ACI_FILES.items():
        source_path = path / relative
        rows, _ = read_csv(source_path, {"dataset", "encounter_id", "dialogue", "note"})
        record = split_record(source_path, rows, "encounter_id", "dialogue", "note")
        if record["count"] != expected_counts[name]:
            raise ValueError(f"ACI-Bench {name} count differs from SOURCES.json")
        record["workflow_count"] = len({row["dataset"].strip() for row in rows})
        splits[name] = record
    overlaps = overlap_matrix(splits)
    return {
        "source_id": "aci_bench",
        "revision": observed_revision,
        "license": "CC-BY-4.0",
        "splits": {
            name: {k: v for k, v in record.items() if k not in ("content_digests", "digest_to_ids")}
            for name, record in splits.items()
        },
        "cross_split_overlap": overlaps,
        "cross_split_integrity_passed": all(
            item["exact_content_overlap"] == 0 for item in overlaps
        ),
    }


def load_contract(path: Path = ROOT / "SOURCES.json") -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def audit_sources(mts_dialog: Path, aci_bench: Path) -> dict:
    contract = load_contract()
    by_id = {item["source_id"]: item for item in contract["sources"]}
    mts = audit_mts(
        mts_dialog.resolve(),
        by_id["mts_dialog"]["revision"],
        by_id["mts_dialog"]["expected_splits"],
        by_id["mts_dialog"]["required_training_exclusions"],
    )
    aci = audit_aci(
        aci_bench.resolve(), by_id["aci_bench"]["revision"], by_id["aci_bench"]["expected_splits"]
    )
    return {
        "schema_version": 1,
        "study_id": contract["study_id"],
        "status": (
            "QUALIFIED_WITH_DECLARED_TRAINING_EXCLUSIONS"
            if mts["cross_split_integrity_passed"] and aci["cross_split_integrity_passed"]
            else "BLOCKED_BY_SPLIT_OVERLAP"
        ),
        "sources": [mts, aci],
        "primock57": "PINNED__LOCAL_LAYOUT_AUDIT_PENDING",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mts-dialog", type=Path, required=True)
    parser.add_argument("--aci-bench", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_sources(args.mts_dialog, args.aci_bench)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
