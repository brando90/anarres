from __future__ import annotations

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "audit_primock57.py"
SPEC = importlib.util.spec_from_file_location("audit_primock57", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class AuditPriMock57Test(unittest.TestCase):
    def fixture(self, root: Path) -> None:
        for name in ["notes", "transcripts", "audio", "human_eval_data"]:
            (root / name).mkdir(parents=True, exist_ok=True)
        encounters = []
        for index in range(57):
            day = index // 12 + 1
            consultation = index % 12 + 1
            identity = f"day{day}_consultation{consultation:02d}"
            encounters.append(identity)
            note = {
                "day": day,
                "consultation": consultation,
                "presenting_complaint": "fixture",
                "note": "fixture",
                "highlights": [],
            }
            (root / "notes" / f"{identity}.json").write_text(json.dumps(note), encoding="utf-8")
            for speaker in ["doctor", "patient"]:
                (root / "transcripts" / f"{identity}_{speaker}.TextGrid").write_text(
                    "fixture", encoding="utf-8"
                )
                (root / "audio" / f"{identity}_{speaker}.wav").write_bytes(
                    MODULE.LFS_PREFIX + b"oid sha256:fixture\nsize 1\n"
                )
        columns = sorted(MODULE.REQUIRED_COLUMNS)
        with (root / "human_eval_data" / "results.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            rows = []
            for identity in encounters:
                for evaluator in range(5):
                    for model in range(5):
                        row = {column: "fixture" for column in columns}
                        row.update(
                            {
                                "Evaluator": f"evaluator_{evaluator}",
                                "Consultation": identity,
                                "Model": f"model_{model}",
                                "Post-edit time": "1.0",
                            }
                        )
                        writer.writerow(row)
                        rows.append({"consultation_id": identity})
        (root / "human_eval_data" / "metric-scores.json").write_text(
            json.dumps(rows), encoding="utf-8"
        )

    def test_complete_layout_qualifies_without_materialized_audio(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            result = MODULE.audit(root)
        self.assertEqual(result["status"], "QUALIFIED_FOR_EXTERNAL_TRANSCRIPT_EVALUATION")
        self.assertEqual(result["human_evaluation_rows"], 1425)
        self.assertEqual(result["post_edit_times_available"], 1425)
        self.assertEqual(result["audio_lfs_pointers"], 114)
        self.assertFalse(result["audio_materialized"])

    def test_missing_speaker_transcript_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            next((root / "transcripts").glob("*.TextGrid")).unlink()
            with self.assertRaisesRegex(ValueError, "two speaker transcripts"):
                MODULE.audit(root)


if __name__ == "__main__":
    unittest.main()
