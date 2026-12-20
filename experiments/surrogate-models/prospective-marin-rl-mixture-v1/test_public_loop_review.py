#!/usr/bin/env python3
"""Tests the blinded public-loop review scorer."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_scorer():
    spec = importlib.util.spec_from_file_location(
        "score_public_loop_review", HERE / "score_public_loop_review.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load loop review scorer")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PublicLoopReviewTest(unittest.TestCase):
    def setUp(self) -> None:
        self.scorer = load_scorer()
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.review = self.root / "review.json"
        self.review.write_text(
            json.dumps({"records": [{"record_id": "a"}, {"record_id": "b"}]}) + "\n",
            encoding="utf-8",
        )
        self.digest = hashlib.sha256(self.review.read_bytes()).hexdigest()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def labels(self, reviewer: str, values: tuple[str, str]) -> Path:
        path = self.root / f"{reviewer}.json"
        path.write_text(
            json.dumps(
                {
                    "review_sha256": self.digest,
                    "reviewer_id": reviewer,
                    "records": [
                        {"record_id": "a", "label": values[0]},
                        {"record_id": "b", "label": values[1]},
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return path

    def test_scores_complete_independent_reviews(self) -> None:
        left = self.labels("reviewer-a", ("genuine_stall", "legitimate_poll"))
        right = self.labels("reviewer-b", ("genuine_stall", "unclear"))
        result = self.scorer.score(self.review, left, right)
        self.assertEqual(result["records"], 2)
        self.assertEqual(result["exact_agreement"], 0.5)
        self.assertEqual(result["disagreements"], ["b"])
        self.assertFalse(result["candidate_gate_passed"])

    def test_rejects_incomplete_or_stale_reviews(self) -> None:
        left = self.labels("reviewer-a", ("genuine_stall", "legitimate_poll"))
        right = self.labels("reviewer-b", ("genuine_stall", "legitimate_poll"))
        document = json.loads(right.read_text(encoding="utf-8"))
        document["records"].pop()
        right.write_text(json.dumps(document) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "coverage differs"):
            self.scorer.score(self.review, left, right)

        right = self.labels("reviewer-b", ("genuine_stall", "legitimate_poll"))
        document = json.loads(right.read_text(encoding="utf-8"))
        document["review_sha256"] = "0" * 64
        right.write_text(json.dumps(document) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.scorer.score(self.review, left, right)


if __name__ == "__main__":
    unittest.main()
