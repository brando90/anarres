#!/usr/bin/env python3
"""Checks the pinned public Mochi SFT manifest audit."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class PublicMochiSftManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = json.loads(
            (HERE / "MOCHI_PUBLIC_SFT_MANIFEST_AUDIT.json").read_text(encoding="utf-8")
        )
        spec = importlib.util.spec_from_file_location(
            "audit_public_mochi_sft_manifest", HERE / "audit_public_mochi_sft_manifest.py"
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("could not load the public Mochi manifest auditor")
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_manifest_identity_and_totals_are_fixed(self) -> None:
        source = self.audit["source"]
        self.assertEqual(source["sha256"], self.module.MANIFEST_SHA256)
        self.assertEqual(source["bytes"], self.module.MANIFEST_BYTES)
        self.assertEqual(self.audit["totals"]["stores"], 216)
        self.assertEqual(self.audit["totals"]["packed_sequences"], 968596)

    def test_agenttrove_sample_is_not_the_complete_mixture(self) -> None:
        scope = self.audit["agenttrove_scope"]
        self.assertEqual(scope["base_store_packed_sequences"], 19988)
        self.assertAlmostEqual(scope["base_store_fraction"], 19988 / 968596)
        self.assertLess(scope["base_store_fraction"], 0.03)

    def test_manifest_does_not_freeze_candidate_memberships(self) -> None:
        boundary = self.audit["boundary"]
        self.assertTrue(boundary["manifest_is_public"])
        self.assertFalse(boundary["store_contents_are_content_addressed_here"])
        self.assertFalse(boundary["candidate_memberships_can_be_frozen_from_manifest_alone"])

    def test_manifest_does_not_claim_public_store_access(self) -> None:
        access = self.audit["storage_access"]
        self.assertEqual(access["cache_paths"], 216)
        self.assertEqual(access["unique_cache_paths"], 216)
        self.assertEqual(access["tokenizer_paths"], 1)
        self.assertEqual(access["buckets"], {"marin-us-east-02a": 216})
        self.assertEqual(access["declared_sha256_fields"], 0)
        self.assertEqual(access["credential_free_retrieval_urls"], 0)


if __name__ == "__main__":
    unittest.main()
