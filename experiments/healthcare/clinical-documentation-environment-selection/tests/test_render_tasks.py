import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "render_tasks.py"
SPEC = importlib.util.spec_from_file_location("render_tasks", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class RenderTasksTest(unittest.TestCase):
    def test_render_record_is_deterministic_and_source_grounded(self):
        first = MODULE.render_record(
            "mts_dialog:train:1",
            "mts_dialog",
            "candidate",
            "Doctor: hello",
            "Normal exam.",
            "EXAM",
        )
        second = MODULE.render_record(
            "mts_dialog:train:1",
            "mts_dialog",
            "candidate",
            "Doctor: hello",
            "Normal exam.",
            "EXAM",
        )
        self.assertEqual(first, second)
        self.assertTrue(first["messages"][1]["content"].endswith("Doctor: hello"))
        self.assertEqual(first["reference"], "Normal exam.")

    def test_source_change_changes_render_identity(self):
        first = MODULE.render_record("x", "aci_bench", "candidate", "one", "note", "FULL_NOTE")
        second = MODULE.render_record("x", "aci_bench", "candidate", "two", "note", "FULL_NOTE")
        self.assertNotEqual(first["render_sha256"], second["render_sha256"])
        self.assertNotEqual(first["source_sha256"], second["source_sha256"])

    def test_pair_digest_ignores_spacing_only_changes(self):
        first = MODULE.pair_digest("Doctor:  hello", "Normal\nexam.")
        second = MODULE.pair_digest("Doctor: hello", "Normal exam.")
        self.assertEqual(first, second)
