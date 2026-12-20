"""Deterministic CPU fitters for one-term, two-term, and joint power laws."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import nnls

N_REF = 1.0e9
D_REF = 1.0e6
ALPHA_GRID = np.linspace(0.05, 2.0, 40)
DELTA_GRID = np.linspace(0.05, 2.5, 26)
BETA_GRID = np.linspace(0.05, 1.5, 30)
GAMMA_GAP = 0.15


@dataclass(frozen=True)
class FitResult:
    family: str
    E: float
    rss: float
    n_points: int
    params: dict

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["params"] = dict(self.params)
        return payload


def _as_arrays(*values: np.ndarray) -> tuple[np.ndarray, ...]:
    arrays = tuple(np.asarray(value, dtype=float) for value in values)
    length = arrays[-1].shape[0]
    for array in arrays:
        if array.shape != (length,):
            raise ValueError("all inputs must be one-dimensional and aligned")
        if not np.all(np.isfinite(array)):
            raise ValueError("inputs must be finite")
    if length < 2:
        raise ValueError("need at least two points to fit a power law")
    return arrays


def _nnls_rss(design: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    coef, _ = nnls(design, y)
    residual = y - design @ coef
    rss = float(np.dot(residual, residual))
    return coef, rss


def predict_one_term(x: np.ndarray, E: float, A: float, alpha: float, xref: float) -> np.ndarray:
    scaled = np.asarray(x, dtype=float) / xref
    return E + A * np.power(scaled, -alpha)


def predict_two_term(
    x: np.ndarray, E: float, A: float, alpha: float, B: float, beta: float, xref: float
) -> np.ndarray:
    scaled = np.asarray(x, dtype=float) / xref
    return E + A * np.power(scaled, -alpha) + B * np.power(scaled, -beta)


def predict_joint(
    n_params: np.ndarray,
    tokens: np.ndarray,
    E: float,
    A: float,
    alpha: float,
    B: float,
    beta: float,
) -> np.ndarray:
    n = np.asarray(n_params, dtype=float) / N_REF
    d = np.asarray(tokens, dtype=float) / D_REF
    return E + A * np.power(n, -alpha) + B * np.power(d, -beta)


def predict_nested_joint(
    n_params: np.ndarray,
    tokens: np.ndarray,
    E: float,
    A: float,
    alpha: float,
    B: float,
    beta: float,
    C: float,
    gamma: float,
) -> np.ndarray:
    n = np.asarray(n_params, dtype=float) / N_REF
    d = np.asarray(tokens, dtype=float) / D_REF
    return E + A * np.power(n, -alpha) + B * np.power(d, -beta) + C * np.power(n, -gamma)


def fit_one_term(x: np.ndarray, y: np.ndarray, *, xref: float, family: str) -> FitResult:
    x, y = _as_arrays(x, y)
    if y.size < 3:
        # Two-scale LOSO folds still need a one-term N fit. Use the observed
        # floor and a fixed exponent rather than inventing a third scale.
        E = float(max(np.min(y) - 0.01, 0.0))
        scaled = x / xref
        alpha = 0.3
        design = np.power(scaled, -alpha)
        A = float(max(np.dot(design, y - E) / np.dot(design, design), 0.0))
        yhat = E + A * design
        rss = float(np.dot(y - yhat, y - yhat))
        return FitResult(
            family=family,
            E=E,
            rss=rss,
            n_points=int(y.size),
            params={"A": A, "alpha": alpha, "xref": float(xref), "reduced_design": True},
        )
    best: FitResult | None = None
    scaled = x / xref
    ones = np.ones_like(y)
    for alpha in ALPHA_GRID:
        design = np.column_stack([ones, np.power(scaled, -alpha)])
        coef, rss = _nnls_rss(design, y)
        candidate = FitResult(
            family=family,
            E=float(coef[0]),
            rss=rss,
            n_points=int(y.size),
            params={"A": float(coef[1]), "alpha": float(alpha), "xref": float(xref)},
        )
        if best is None or candidate.rss < best.rss:
            best = candidate
    assert best is not None
    return best


def fit_two_term(x: np.ndarray, y: np.ndarray, *, xref: float, family: str) -> FitResult:
    """Fit L = E + A x^(-alpha) + B x^(-beta) with alpha fast and beta < alpha."""
    x, y = _as_arrays(x, y)
    if np.unique(x).size < 5:
        raise ValueError("two-term fit needs at least five distinct abscissa values")
    best: FitResult | None = None
    scaled = x / xref
    ones = np.ones_like(y)
    for beta in ALPHA_GRID:
        for delta in DELTA_GRID:
            alpha = float(beta + delta)
            if alpha > 4.0:
                continue
            design = np.column_stack(
                [ones, np.power(scaled, -alpha), np.power(scaled, -beta)]
            )
            coef, rss = _nnls_rss(design, y)
            candidate = FitResult(
                family=family,
                E=float(coef[0]),
                rss=rss,
                n_points=int(y.size),
                params={
                    "A": float(coef[1]),
                    "alpha": alpha,
                    "B": float(coef[2]),
                    "beta": float(beta),
                    "xref": float(xref),
                },
            )
            if best is None or candidate.rss < best.rss:
                best = candidate
    if best is None:
        raise RuntimeError("two-term grid search produced no candidate")
    return best


def fit_joint(n_params: np.ndarray, tokens: np.ndarray, y: np.ndarray) -> FitResult:
    n_params, tokens, y = _as_arrays(n_params, tokens, y)
    best: FitResult | None = None
    n = n_params / N_REF
    d = tokens / D_REF
    ones = np.ones_like(y)
    for alpha in ALPHA_GRID:
        n_col = np.power(n, -alpha)
        for beta in BETA_GRID:
            design = np.column_stack([ones, n_col, np.power(d, -beta)])
            coef, rss = _nnls_rss(design, y)
            candidate = FitResult(
                family="joint_N_D",
                E=float(coef[0]),
                rss=rss,
                n_points=int(y.size),
                params={
                    "A": float(coef[1]),
                    "alpha": float(alpha),
                    "B": float(coef[2]),
                    "beta": float(beta),
                },
            )
            if best is None or candidate.rss < best.rss:
                best = candidate
    assert best is not None
    return best


def fit_nested_joint(n_params: np.ndarray, tokens: np.ndarray, y: np.ndarray) -> FitResult:
    n_params, tokens, y = _as_arrays(n_params, tokens, y)
    best: FitResult | None = None
    n = n_params / N_REF
    d = tokens / D_REF
    ones = np.ones_like(y)
    for alpha in ALPHA_GRID:
        n_slow = np.power(n, -alpha)
        for beta in BETA_GRID:
            d_col = np.power(d, -beta)
            for gap in DELTA_GRID:
                gamma = float(alpha + max(gap, GAMMA_GAP))
                if gamma > 4.0:
                    continue
                design = np.column_stack([ones, n_slow, d_col, np.power(n, -gamma)])
                coef, rss = _nnls_rss(design, y)
                candidate = FitResult(
                    family="nested_joint_fast_N",
                    E=float(coef[0]),
                    rss=rss,
                    n_points=int(y.size),
                    params={
                        "A": float(coef[1]),
                        "alpha": float(alpha),
                        "B": float(coef[2]),
                        "beta": float(beta),
                        "C": float(coef[3]),
                        "gamma": gamma,
                    },
                )
                if best is None or candidate.rss < best.rss:
                    best = candidate
    if best is None:
        raise RuntimeError("nested joint grid search produced no candidate")
    return best


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))
