import importlib.util
import sys
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).with_name("score_utility_ablation.py")
SPEC = importlib.util.spec_from_file_location("score_utility_ablation", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_ridge_predictions_learn_direction() -> None:
    train = [
        {"x": -2.0, "improved": False},
        {"x": -1.0, "improved": False},
        {"x": 1.0, "improved": True},
        {"x": 2.0, "improved": True},
    ]
    test = [{"x": -3.0}, {"x": 3.0}]
    assert MODULE._ridge_predictions(train, test, ("x",)).tolist() == [False, True]


def test_score_includes_unchanged_action_regret() -> None:
    rows = []
    for scale in MODULE.SCALES:
        rows.extend(
            [
                {
                    "scale": scale,
                    "improved": True,
                    "baseline_loss": 2.0,
                    "variant_loss": 1.0,
                },
                {
                    "scale": scale,
                    "improved": False,
                    "baseline_loss": 1.0,
                    "variant_loss": 2.0,
                },
            ]
        )
    result = MODULE._score_predictions(rows, np.zeros(len(rows), dtype=bool))
    assert result["source_macro_direction_accuracy"] == 0.5
    assert result["mean_bpb_allocation_regret"] == 0.5
