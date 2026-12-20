from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_sources.py"
SPEC = importlib.util.spec_from_file_location("audit_sources", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class SourceAuditTest(unittest.TestCase):
    def test_split_record_reports_duplicate_content(self) -> None:
        rows = [
            {"id": "1", "dialogue": "same", "note": "same"},
            {"id": "2", "dialogue": "same", "note": "same"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.csv"
            path.write_text("fixture\n", encoding="utf-8")
            record = MODULE.split_record(path, rows, "id", "dialogue", "note")
            self.assertEqual(record["duplicate_content_rows"], 1)
            self.assertEqual(record["unique_content_count"], 1)

    def test_overlap_matrix_reports_shared_content(self) -> None:
        shared = MODULE.content_digest("dialogue", "note")
        matrix = MODULE.overlap_matrix(
            {
                "train": {"content_digests": [shared], "digest_to_ids": {shared: ["1"]}},
                "test": {"content_digests": [shared], "digest_to_ids": {shared: ["2"]}},
            }
        )
        self.assertEqual(matrix[0]["exact_content_overlap"], 1)


if __name__ == "__main__":
    unittest.main()
