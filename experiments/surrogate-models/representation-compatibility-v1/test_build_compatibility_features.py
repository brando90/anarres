import importlib.util
import sys
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).with_name("build_compatibility_features.py")
SPEC = importlib.util.spec_from_file_location("build_compatibility_features", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_normalized_depth_uses_interval_ending_layer() -> None:
    assert [MODULE.layer_index(depth, 8) for depth in MODULE.DEPTHS] == [1, 3, 5, 7]
    assert [MODULE.layer_index(depth, 6) for depth in MODULE.DEPTHS] == [1, 2, 4, 5]


def test_paired_order_restores_donor_order() -> None:
    donor = {
        "partition": np.asarray(["fit", "score"]),
        "source_id": np.asarray(["a", "b"]),
        "example_id": np.asarray(["1", "2"]),
    }
    recipient = {
        "partition": np.asarray(["score", "fit"]),
        "source_id": np.asarray(["b", "a"]),
        "example_id": np.asarray(["2", "1"]),
    }
    assert MODULE.paired_order(donor, recipient).tolist() == [1, 0]
