"""Calibrated bootstrap likelihood-ratio tests and null-ladder controls."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from models import (
    D_REF,
    N_REF,
    fit_joint,
    fit_nested_joint,
    fit_one_term,
    fit_two_term,
    predict_joint,
    predict_one_term,
    predict_two_term,
)


@dataclass(frozen=True)
class LRTResult:
    family: str
    T: float
    p_value: float
    k_exceed: int
    B: int
    level: float
    detect: bool
    n_points: int
    sigma_hat: float
    one_term: dict
    two_term: dict
    testable: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def _sigma(rss: float, n_points: int, n_params: int) -> float:
    dof = max(n_points - n_params, 1)
    return float(np.sqrt(max(rss, 0.0) / dof))


def _pvalue(k_exceed: int, B: int) -> float:
    return (1.0 + k_exceed) / (B + 1.0)


def bootstrap_two_term_lrt(
    x: np.ndarray,
    y: np.ndarray,
    *,
    xref: float,
    family: str,
    B: int,
    rng: np.random.Generator,
    level: float = 0.05,
    noise: str = "additive",
    ar1_rho: float = 0.5,
) -> LRTResult:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n_points = int(y.size)
    distinct = int(np.unique(x).size)
    if n_points < 7 or distinct < 5:
        return LRTResult(
            family=family,
            T=float("nan"),
            p_value=float("nan"),
            k_exceed=0,
            B=B,
            level=level,
            detect=False,
            n_points=n_points,
            sigma_hat=float("nan"),
            one_term={},
            two_term={},
            testable=False,
            reason=(
                f"ladder is not testable: n_points={n_points}, distinct_x={distinct}; "
                "need at least 7 points and 5 distinct abscissa values"
            ),
        )
    one = fit_one_term(x, y, xref=xref, family=f"one_term_{family}")
    two = fit_two_term(x, y, xref=xref, family=f"two_term_{family}")
    rss1 = max(one.rss, 1e-18)
    rss2 = min(max(two.rss, 1e-18), rss1)
    T = float(n_points * np.log(rss1 / rss2))
    sigma = _sigma(one.rss, n_points, 3)
    mu = predict_one_term(x, one.E, one.params["A"], one.params["alpha"], xref)
    k_exceed = 0
    if T > 0:
        draws = _noise_draws(rng, B, n_points, noise=noise, ar1_rho=ar1_rho)
        for draw in draws:
            y_star = mu + sigma * draw
            try:
                one_star = fit_one_term(x, y_star, xref=xref, family="boot_one")
                two_star = fit_two_term(x, y_star, xref=xref, family="boot_two")
            except ValueError:
                k_exceed += 1
                continue
            rss1_star = max(one_star.rss, 1e-18)
            rss2_star = min(max(two_star.rss, 1e-18), rss1_star)
            T_star = float(n_points * np.log(rss1_star / rss2_star))
            if (not np.isfinite(T_star)) or T_star >= T - 1e-12:
                k_exceed += 1
    else:
        k_exceed = B
    p_value = _pvalue(k_exceed, B)
    return LRTResult(
        family=family,
        T=T,
        p_value=p_value,
        k_exceed=k_exceed,
        B=B,
        level=level,
        detect=bool(p_value <= level),
        n_points=n_points,
        sigma_hat=sigma,
        one_term=one.to_dict(),
        two_term=two.to_dict(),
        testable=True,
        reason="ok",
    )


def bootstrap_nested_joint_lrt(
    n_params: np.ndarray,
    tokens: np.ndarray,
    y: np.ndarray,
    *,
    B: int,
    rng: np.random.Generator,
    level: float = 0.05,
    noise: str = "additive",
    ar1_rho: float = 0.5,
) -> LRTResult:
    n_params = np.asarray(n_params, dtype=float)
    tokens = np.asarray(tokens, dtype=float)
    y = np.asarray(y, dtype=float)
    n_points = int(y.size)
    if n_points < 8 or np.unique(n_params).size < 3:
        return LRTResult(
            family="nested_joint_fast_N",
            T=float("nan"),
            p_value=float("nan"),
            k_exceed=0,
            B=B,
            level=level,
            detect=False,
            n_points=n_points,
            sigma_hat=float("nan"),
            one_term={},
            two_term={},
            testable=False,
            reason="nested joint ladder is not testable on this design",
        )
    one = fit_joint(n_params, tokens, y)
    two = fit_nested_joint(n_params, tokens, y)
    rss1 = max(one.rss, 1e-18)
    rss2 = min(max(two.rss, 1e-18), rss1)
    T = float(n_points * np.log(rss1 / rss2))
    sigma = _sigma(one.rss, n_points, 5)
    mu = predict_joint(
        n_params,
        tokens,
        one.E,
        one.params["A"],
        one.params["alpha"],
        one.params["B"],
        one.params["beta"],
    )
    k_exceed = 0
    if T > 0:
        draws = _noise_draws(rng, B, n_points, noise=noise, ar1_rho=ar1_rho)
        for draw in draws:
            y_star = mu + sigma * draw
            one_star = fit_joint(n_params, tokens, y_star)
            two_star = fit_nested_joint(n_params, tokens, y_star)
            rss1_star = max(one_star.rss, 1e-18)
            rss2_star = min(max(two_star.rss, 1e-18), rss1_star)
            T_star = float(n_points * np.log(rss1_star / rss2_star))
            if (not np.isfinite(T_star)) or T_star >= T - 1e-12:
                k_exceed += 1
    else:
        k_exceed = B
    p_value = _pvalue(k_exceed, B)
    return LRTResult(
        family="nested_joint_fast_N",
        T=T,
        p_value=p_value,
        k_exceed=k_exceed,
        B=B,
        level=level,
        detect=bool(p_value <= level),
        n_points=n_points,
        sigma_hat=sigma,
        one_term=one.to_dict(),
        two_term=two.to_dict(),
        testable=True,
        reason="ok",
    )


def _noise_draws(
    rng: np.random.Generator,
    B: int,
    n_points: int,
    *,
    noise: str,
    ar1_rho: float,
) -> np.ndarray:
    if noise == "additive":
        return rng.normal(0.0, 1.0, size=(B, n_points))
    if noise == "ar1":
        draws = np.empty((B, n_points), dtype=float)
        innov_sd = np.sqrt(max(1.0 - ar1_rho**2, 1e-12))
        for b in range(B):
            draws[b, 0] = rng.normal(0.0, 1.0)
            for i in range(1, n_points):
                draws[b, i] = ar1_rho * draws[b, i - 1] + innov_sd * rng.normal(0.0, 1.0)
        return draws
    raise ValueError(f"unknown noise model: {noise}")


def simulate_one_term_ladder(
    x: np.ndarray,
    *,
    xref: float,
    E: float,
    A: float,
    alpha: float,
    sigma: float,
    rng: np.random.Generator,
    noise: str = "additive",
    ar1_rho: float = 0.5,
) -> np.ndarray:
    mu = predict_one_term(x, E, A, alpha, xref)
    draw = _noise_draws(rng, 1, x.size, noise=noise, ar1_rho=ar1_rho)[0]
    return mu + sigma * draw


def simulate_two_term_ladder(
    x: np.ndarray,
    *,
    xref: float,
    E: float,
    A: float,
    alpha: float,
    B: float,
    beta: float,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    mu = predict_two_term(x, E, A, alpha, B, beta, xref)
    return mu + sigma * rng.normal(0.0, 1.0, size=x.size)


def simulate_joint_design(
    n_params: np.ndarray,
    tokens: np.ndarray,
    *,
    E: float,
    A: float,
    alpha: float,
    B: float,
    beta: float,
    sigma: float,
    rng: np.random.Generator,
    extra_C: float = 0.0,
    extra_gamma: float = 1.4,
    noise: str = "additive",
    ar1_rho: float = 0.5,
) -> np.ndarray:
    mu = predict_joint(n_params, tokens, E, A, alpha, B, beta)
    if extra_C:
        mu = mu + extra_C * np.power(n_params / N_REF, -extra_gamma)
    draw = _noise_draws(rng, 1, n_params.size, noise=noise, ar1_rho=ar1_rho)[0]
    return mu + sigma * draw


def calibrate_token_lrt(
    x: np.ndarray,
    *,
    n_null: int,
    n_power: int,
    B: int,
    seed: int,
    sigma: float,
    E: float = 0.55,
    A: float = 0.08,
    alpha: float = 0.35,
    planted_B: float = 0.06,
    planted_beta: float = 0.08,
    planted_alpha: float = 0.9,
) -> dict:
    rng_null = np.random.default_rng(seed)
    additive_hits = 0
    ar1_hits = 0
    additive_p = []
    ar1_p = []
    for i in range(n_null):
        y_add = simulate_one_term_ladder(
            x, xref=D_REF, E=E, A=A, alpha=alpha, sigma=sigma, rng=rng_null, noise="additive"
        )
        y_ar1 = simulate_one_term_ladder(
            x,
            xref=D_REF,
            E=E,
            A=A,
            alpha=alpha,
            sigma=sigma,
            rng=rng_null,
            noise="ar1",
        )
        add = bootstrap_two_term_lrt(
            x, y_add, xref=D_REF, family="D", B=B, rng=np.random.default_rng(seed + 1000 + i)
        )
        ar1 = bootstrap_two_term_lrt(
            x,
            y_ar1,
            xref=D_REF,
            family="D",
            B=B,
            rng=np.random.default_rng(seed + 2000 + i),
            noise="ar1",
        )
        additive_hits += int(add.detect)
        ar1_hits += int(ar1.detect)
        additive_p.append(add.p_value)
        ar1_p.append(ar1.p_value)
    rng_power = np.random.default_rng(seed + 17)
    power_hits = 0
    power_p = []
    for i in range(n_power):
        y_pow = simulate_two_term_ladder(
            x,
            xref=D_REF,
            E=E,
            A=planted_B,
            alpha=planted_alpha,
            B=A,
            beta=alpha,
            sigma=sigma,
            rng=rng_power,
        )
        result = bootstrap_two_term_lrt(
            x, y_pow, xref=D_REF, family="D", B=B, rng=np.random.default_rng(seed + 3000 + i)
        )
        power_hits += int(result.detect)
        power_p.append(result.p_value)
    return {
        "design_n_points": int(x.size),
        "design_distinct_x": int(np.unique(x).size),
        "n_null": n_null,
        "n_power": n_power,
        "B": B,
        "additive_null_rejection_rate": additive_hits / n_null,
        "ar1_null_rejection_rate": ar1_hits / n_null,
        "power_detection_rate": power_hits / n_power,
        "additive_null_p_values": additive_p,
        "ar1_null_p_values": ar1_p,
        "power_p_values": power_p,
        "sigma": sigma,
    }
