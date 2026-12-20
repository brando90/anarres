import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "wild_behavior_features.py"
SPEC = importlib.util.spec_from_file_location("wild_behavior_features", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_functional_features_are_prefix_local_and_bounded():
    features = MODULE.functional_features(
        [
            ["Planning", "Reasoning"],
            ["Executing"],
            ["Evaluate", "Reasoning"],
            [],
        ]
    )

    assert features["abd_group_rate:Reasoning"] == 0.4
    assert features["abd_span_density"] == 1.25
    assert 0.0 <= features["abd_group_entropy"] <= 1.0
    assert features["abd_transition:Planning>Executing"] == 1.0
    assert features["abd_transition:Executing>Evaluate"] == 1.0


def test_empty_annotations_produce_defined_features():
    features = MODULE.functional_features([[], [], []])

    assert features["abd_span_density"] == 0.0
    assert features["abd_group_entropy"] == 0.0
    assert features["abd_self_loop_rate"] == 0.0
    assert features["abd_transition:Planning>Executing"] == 0.0
