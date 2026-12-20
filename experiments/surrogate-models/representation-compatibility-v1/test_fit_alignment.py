import importlib.util
import sys
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).with_name("fit_alignment.py")
SPEC = importlib.util.spec_from_file_location("fit_alignment", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_procrustes_recovers_heldout_rotation() -> None:
    rng = np.random.default_rng(17)
    donor = rng.normal(size=(256, 12))
    q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    recipient = 1.7 * donor @ q + rng.normal(scale=1e-5, size=(256, 12))
    fit = MODULE.fit_map(donor[:160], recipient[:160], rank=12)
    score = MODULE.score_map(fit, donor[160:], recipient[160:])
    assert score["retrieval_accuracy"] == 1.0
    assert score["median_cosine_similarity"] > 0.999
    assert score["median_normalized_reconstruction_error"] < 1e-3


def test_map_rejects_unpaired_shapes() -> None:
    donor = np.ones((4, 3))
    recipient = np.ones((5, 3))
    try:
        MODULE.fit_map(donor, recipient, rank=2)
    except ValueError as error:
        assert "paired" in str(error)
    else:
        raise AssertionError("unpaired matrices should be rejected")
