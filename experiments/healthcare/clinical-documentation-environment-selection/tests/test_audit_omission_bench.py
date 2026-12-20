import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "audit_omission_bench.py"
SPEC = importlib.util.spec_from_file_location("audit_omission_bench", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class AuditOmissionBenchTest(unittest.TestCase):
    def fixture(self, path: Path) -> None:
        rows = []
        kinds = ["omit"] * 293 + ["add"] * 95 + ["change"] * 107
        kinds += ["omit"] * 5
        for index, kind in enumerate(kinds):
            rows.append(
                {
                    "pair_id": f"pair:{index}",
                    "key": f"consultation:{index % 112}",
                    "eval_set": index < 495,
                    "split": "eval" if index < 495 else "gepa_dev",
                    "type": kind,
                    "class": "omit-complete" if kind == "omit" else kind,
                    "severity": "critical",
                    "clean": f"clean note {index}",
                    "errored": f"errored note {index}",
                    "fact": f"fact {index}",
                    "verified": True,
                    "dataset_version": "factorial-v1",
                }
            )
        path.write_text(json.dumps({"pairs": rows}), encoding="utf-8")

    def test_exact_release_shape_qualifies(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset_v2.json"
            self.fixture(path)
            result = MODULE.audit(path)
        self.assertEqual(result["status"], "QUALIFIED_FOR_EVALUATOR_TESTING")
        self.assertEqual(result["evaluation_omissions"], 293)
        self.assertEqual(result["evaluation_commissions"], 202)
        self.assertFalse(result["candidate_training_source"])

    def test_prompt_optimization_leak_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset_v2.json"
            self.fixture(path)
            value = json.loads(path.read_text(encoding="utf-8"))
            value["pairs"][0]["split"] = "gepa_dev"
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "prompt-optimization"):
                MODULE.audit(path)
