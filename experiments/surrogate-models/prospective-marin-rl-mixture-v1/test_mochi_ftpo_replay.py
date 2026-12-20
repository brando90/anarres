from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "build_mochi_ftpo_replay", ROOT / "build_mochi_ftpo_replay.py"
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class MochiFtpoReplayTest(unittest.TestCase):
    def test_replay_preserves_abstention_boundary(self) -> None:
        replay = MODULE.build()
        self.assertEqual(replay["evidence_class"], "retrospective_policy_replay")
        self.assertEqual(replay["policy_output"]["decision"], "abstain")
        self.assertIsNone(replay["policy_output"]["numeric_prediction"])
        self.assertEqual(replay["policy_output"]["fallback"], "retain_starting_policy")

    def test_observed_intervention_regressed(self) -> None:
        replay = MODULE.build()
        observed = replay["observed_result"]
        self.assertEqual(observed["trained_candidate_full_credit_change_pp"], -7.03125)
        self.assertEqual(observed["trained_candidate_exact_loop_change"], 5)
        self.assertTrue(observed["trained_candidate_regressed"])
        self.assertFalse(observed["objective_improved"])


if __name__ == "__main__":
    unittest.main()
