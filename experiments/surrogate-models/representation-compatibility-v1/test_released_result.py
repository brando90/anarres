import hashlib
import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRANSFER = HERE.parent / "prospective-marin-rl-mixture-v1" / "GRUG_SCALE_TRANSFER_RESULTS.json"
TRANSFER_SOURCE = (
    HERE.parent / "prospective-marin-rl-mixture-v1" / "GRUG_SCALE_TRANSFER_SOURCE.json"
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ReleasedResultTest(unittest.TestCase):
    def test_released_inputs_and_gate(self) -> None:
        features = json.loads((HERE / "COMPATIBILITY_FEATURES.json").read_text())
        result = json.loads((HERE / "UTILITY_ABLATION_RESULT.json").read_text())
        source = json.loads(TRANSFER_SOURCE.read_text())
        self.assertEqual(
            result["inputs"]["compatibility_features_sha256"],
            digest(HERE / "COMPATIBILITY_FEATURES.json"),
        )
        self.assertEqual(result["inputs"]["scale_transfer_sha256"], digest(TRANSFER))
        self.assertEqual(
            result["inputs"]["point_results_sha256"],
            source["source"]["point_results_sha256"],
        )
        self.assertEqual(set(features["recipients"]), {"d768", "d1024", "d1536"})
        for recipient in features["recipients"].values():
            self.assertEqual(len(recipient["score_sources"]), 16)
        self.assertFalse(result["advanced"])
        self.assertFalse(
            result["advancement_gate"]["higher_direction_accuracy_than_existing_baseline"]
        )
        self.assertGreater(
            result["scores"]["candidate"]["mean_bpb_allocation_regret"],
            result["scores"]["existing_baseline"]["mean_bpb_allocation_regret"],
        )


if __name__ == "__main__":
    unittest.main()
