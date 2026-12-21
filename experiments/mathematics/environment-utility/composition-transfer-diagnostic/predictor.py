"""Frozen (rho, H) law and mixture aggregation rules fixed before this diagnostic run."""

from __future__ import annotations

import math
import statistics
from typing import Iterable, Mapping, Sequence

CELLS = ("HH", "HL", "LH", "LL")
BUDGETS = (8_000_000, 16_000_000, 24_000_000)


def saturating_budget(tokens: int, reference_tokens: float) -> float:
    return tokens / (tokens + reference_tokens)


def standardize(value: float, mean: float, sd: float) -> float:
    if sd <= 0:
        raise ValueError("standardizer sd must be positive")
    return (value - mean) / sd


def predict_utility_pp(
    law: Mapping[str, object],
    rho: float,
    coverage: float,
    tokens: int,
    *,
    x_scale: float | None = None,
) -> float:
    """Return frozen-law utility in percentage points."""
    if rho <= 0:
        raise ValueError("rho must be positive")
    coefficients = list(law["coefficients"])  # type: ignore[arg-type]
    if len(coefficients) != 5:
        raise ValueError("expected five frozen coefficients")
    b0, bn, bc, br, bh = (float(value) for value in coefficients)
    scale = float(law["x_scale_14b"] if x_scale is None else x_scale)
    standardizers = law["standardizers"]  # type: ignore[assignment]
    z_rho = standardize(
        math.log(rho),
        float(standardizers["log_joint_signal_density"]["mean"]),
        float(standardizers["log_joint_signal_density"]["sd"]),
    )
    z_h = standardize(
        coverage,
        float(standardizers["signal_coverage"]["mean"]),
        float(standardizers["signal_coverage"]["sd"]),
    )
    budget = saturating_budget(tokens, float(law["budget_reference_tokens"]))
    fraction = b0 + bn * scale + bc * budget + br * budget * z_rho + bh * budget * z_h
    return 100.0 * fraction


def predict_curve(law: Mapping[str, object], rho: float, coverage: float) -> list[float]:
    return [predict_utility_pp(law, rho, coverage, tokens) for tokens in BUDGETS]


def mean_curves(curves: Sequence[Sequence[float]]) -> list[float]:
    if not curves:
        raise ValueError("need at least one curve")
    width = len(curves[0])
    if any(len(curve) != width for curve in curves):
        raise ValueError("curves must share a budget grid")
    return [sum(curve[index] for curve in curves) / len(curves) for index in range(width)]


def arithmetic_mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def geometric_mean(values: Sequence[float]) -> float:
    if any(value <= 0 for value in values):
        raise ValueError("geometric mean requires positive values")
    return math.exp(sum(math.log(value) for value in values) / len(values))


def harmonic_mean(values: Sequence[float]) -> float:
    if any(value <= 0 for value in values):
        raise ValueError("harmonic mean requires positive values")
    return len(values) / sum(1.0 / value for value in values)


def coefficient_of_variation(values: Sequence[float]) -> float:
    mean = arithmetic_mean(values)
    if mean == 0:
        raise ValueError("coefficient of variation requires a nonzero mean")
    return statistics.pstdev(values) / mean


def rmse_pp(observed: Sequence[float], predicted: Sequence[float]) -> float:
    if len(observed) != len(predicted) or not observed:
        raise ValueError("observed and predicted curves must be aligned and nonempty")
    return math.sqrt(sum((o - p) ** 2 for o, p in zip(observed, predicted)) / len(observed))


def signed_bias_pp(observed: Sequence[float], predicted: Sequence[float]) -> float:
    """Mean predicted minus observed. Negative values are under-prediction."""
    if len(observed) != len(predicted) or not observed:
        raise ValueError("observed and predicted curves must be aligned and nonempty")
    return sum(p - o for o, p in zip(observed, predicted)) / len(observed)


def per_budget_errors_pp(observed: Sequence[float], predicted: Sequence[float]) -> list[float]:
    return [o - p for o, p in zip(observed, predicted)]


def shape_rmse_pp(observed: Sequence[float], predicted: Sequence[float]) -> float:
    """RMSE after removing signed bias, isolating budget-shape error."""
    bias = signed_bias_pp(observed, predicted)
    shifted = [value - bias for value in predicted]
    return rmse_pp(observed, shifted)


def budget_delta_pp(curve: Sequence[float]) -> float:
    return curve[-1] - curve[0]


def score_curve(observed: Sequence[float], predicted: Sequence[float]) -> dict[str, object]:
    errors = per_budget_errors_pp(observed, predicted)
    return {
        "predicted_utility_pp": list(predicted),
        "observed_utility_pp": list(observed),
        "per_budget_error_observed_minus_predicted_pp": errors,
        "rmse_pp": rmse_pp(observed, predicted),
        "signed_bias_pp": signed_bias_pp(observed, predicted),
        "mae_pp": sum(abs(error) for error in errors) / len(errors),
        "shape_rmse_pp": shape_rmse_pp(observed, predicted),
        "budget_delta_24m_minus_8m_pp": budget_delta_pp(predicted),
    }


def population_standardizer(values: Iterable[float]) -> dict[str, float]:
    series = list(values)
    return {"mean": statistics.mean(series), "sd": statistics.pstdev(series)}
