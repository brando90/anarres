#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize Marin's pinned public Mochi SFT store manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

MARIN_REVISION = "719175800443d6ef07057f8ad0ae746103694142"
MANIFEST_SHA256 = "718db335da9f4c4abaeb2b0b6cc6cc47be63c518a30600bd9288ce76df5f3316"
MANIFEST_BYTES = 68325
MANIFEST_URI = (
    "https://raw.githubusercontent.com/marin-community/marin/"
    f"{MARIN_REVISION}/experiments/grug/moe_hero_ep/hero_sft_stores_2026_09_29.json"
)


def audit(path: Path) -> dict[str, Any]:
    encoded = path.read_bytes()
    digest = hashlib.sha256(encoded).hexdigest()
    if digest != MANIFEST_SHA256 or len(encoded) != MANIFEST_BYTES:
        raise ValueError("the Mochi SFT store manifest does not match the pinned public artifact")
    document = json.loads(encoded)
    stores = document.get("stores")
    if not isinstance(stores, dict):
        raise ValueError("the Mochi SFT store manifest must contain a stores object")

    family_stores: dict[str, int] = defaultdict(int)
    family_sequences: dict[str, int] = defaultdict(int)
    total_sequences = 0
    cache_paths: set[str] = set()
    tokenizer_paths: set[str] = set()
    storage_buckets: dict[str, int] = defaultdict(int)
    declared_content_digests = 0
    credential_free_urls = 0
    for name, record in stores.items():
        if not isinstance(record, dict) or not isinstance(record.get("packed_sequences"), int):
            raise ValueError(f"{name}: packed_sequences must be an integer")
        if record.get("max_length") != 262144:
            raise ValueError(f"{name}: unexpected max_length")
        cache_path = record.get("cache_path")
        tokenizer = record.get("tokenizer")
        if not isinstance(cache_path, str) or not cache_path.startswith("s3://"):
            raise ValueError(f"{name}: cache_path must be an S3 URI")
        if not isinstance(tokenizer, str) or not tokenizer.startswith("s3://"):
            raise ValueError(f"{name}: tokenizer must be an S3 URI")
        if cache_path in cache_paths:
            raise ValueError(f"{name}: duplicate cache_path")
        cache_paths.add(cache_path)
        tokenizer_paths.add(tokenizer)
        storage_buckets[cache_path.removeprefix("s3://").split("/", 1)[0]] += 1
        declared_content_digests += int(isinstance(record.get("sha256"), str))
        credential_free_urls += int(
            isinstance(record.get("public_uri"), str)
            and record["public_uri"].startswith(("https://", "hf://"))
        )
        family = name.split("/", 1)[0]
        family_stores[family] += 1
        family_sequences[family] += record["packed_sequences"]
        total_sequences += record["packed_sequences"]

    agenttrove_sequences = stores["agenttrove"]["packed_sequences"]
    related_sequences = (
        agenttrove_sequences + stores["agenttrove-glm53-compactions"]["packed_sequences"]
    )
    return {
        "artifact": "anarres_public_mochi_sft_manifest_audit_v1",
        "source": {
            "uri": MANIFEST_URI,
            "revision": MARIN_REVISION,
            "sha256": MANIFEST_SHA256,
            "bytes": MANIFEST_BYTES,
            "media_type": "application/json",
            "license": "Apache-2.0",
            "producing_run": document.get("source_manifest"),
        },
        "totals": {
            "stores": len(stores),
            "packed_sequences": total_sequences,
            "max_length": 262144,
        },
        "families": {
            family: {
                "stores": family_stores[family],
                "packed_sequences": family_sequences[family],
            }
            for family in sorted(family_stores)
        },
        "agenttrove_scope": {
            "base_store_packed_sequences": agenttrove_sequences,
            "base_store_fraction": agenttrove_sequences / total_sequences,
            "base_and_compaction_packed_sequences": related_sequences,
            "base_and_compaction_fraction": related_sequences / total_sequences,
        },
        "storage_access": {
            "cache_paths": len(cache_paths),
            "unique_cache_paths": len(cache_paths),
            "tokenizer_paths": len(tokenizer_paths),
            "buckets": dict(sorted(storage_buckets.items())),
            "declared_sha256_fields": declared_content_digests,
            "credential_free_retrieval_urls": credential_free_urls,
            "interpretation": (
                "The public manifest identifies every packed store and its size, but it does not "
                "provide record memberships, declared content digests, or credential-free store "
                "URLs. The cache-path suffixes are implementation identifiers, not declared "
                "cryptographic digests."
            ),
        },
        "boundary": {
            "manifest_is_public": True,
            "store_contents_are_content_addressed_here": False,
            "candidate_memberships_can_be_frozen_from_manifest_alone": False,
            "reason": (
                "the manifest fixes store identities and packed-sequence counts but does not "
                "release per-record memberships, declared content digests, or credential-free "
                "store URLs for constructing the filtered and wait-demonstration candidates"
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.manifest)
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.write_text(encoded, encoding="utf-8")
    print(
        json.dumps(
            {"output": str(args.output), "sha256": hashlib.sha256(encoded.encode()).hexdigest()}
        )
    )


if __name__ == "__main__":
    main()
