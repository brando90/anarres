"""Permutation floors, clustered Monte Carlo power, MDE, and distinguishability."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from prospective_panel_predictors import (
    CURVE_PREDICTOR_IDS,
    RANKING_PREDICTOR_IDS,
    panel_rmse,
    top1_choice,
)

PANEL_SIZES = (4, 6, 8, 12)
SEED_COUNTS = (2, 3, 4)
ALPHA = 0.05
TARGET_POWER = 0.80
N_MONTE_CARLO = 4000
POWER_SEED = 20261222
MDE_GRID_PP = tuple(round(0.25 * step, 2) for step in range(0, 41))
CHECKPOINT_CORRELATIONS = (0.0, 0.5)
TYPE_I_DELTA_PP = 1.0


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    raise RuntimeError("incomplete beta continued fraction failed to converge")


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t_stat: float, df: float) -> float:
    if df <= 0:
        raise ValueError("degrees of freedom must be positive")
    x = df / (df + t_stat * t_stat)
    ib = regularized_incomplete_beta(0.5 * df, 0.5, x)
    if t_stat >= 0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def student_t_ppf(probability: float, df: float) -> float:
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must lie in (0, 1)")
    if probability == 0.5:
        return 0.0
    low, high = -1.0e3, 1.0e3
    for _ in range(200):
        mid = 0.5 * (low + high)
        if student_t_cdf(mid, df) < probability:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def student_t_critical_two_sided(alpha: float, df: float) -> float:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    return student_t_ppf(1.0 - alpha / 2.0, df)


def permutation_floors(panel_size: int) -> dict[str, float | int | bool | str]:
    n_labelings = math.factorial(panel_size)
    rmse_floor = 1.0 / n_labelings
    regret_floor = math.factorial(panel_size - 1) / n_labelings
    if abs(regret_floor - (1.0 / panel_size)) > 1e-15:
        raise ValueError("top-1 regret floor identity failed")
    return {
        "panel_size": panel_size,
        "n_labelings": n_labelings,
        "rmse_permutation_floor": rmse_floor,
        "top1_regret_permutation_floor": regret_floor,
        "rmse_floor_formula": "1/K!",
        "regret_floor_formula": "(K-1)!/K! = 1/K",
        "rmse_floor_reaches_alpha_0p05": bool(rmse_floor <= ALPHA),
        "regret_floor_reaches_alpha_0p05": bool(regret_floor <= ALPHA),
    }


def _as_array(curves: Sequence[Sequence[float]]) -> np.ndarray:
    return np.asarray(curves, dtype=float)


def _noisy_panels(
    truth: np.ndarray,
    n_seeds: int,
    sigma_seed: float,
    rng: np.random.Generator,
    rho_checkpoint: float,
    n_draws: int,
) -> np.ndarray:
    n_mixtures, n_budgets = truth.shape
    if rho_checkpoint <= 0.0:
        noise = rng.normal(0.0, sigma_seed, size=(n_draws, n_seeds, n_mixtures, n_budgets))
    else:
        shared = rng.normal(0.0, 1.0, size=(n_draws, n_seeds, n_mixtures, 1))
        independent = rng.normal(0.0, 1.0, size=(n_draws, n_seeds, n_mixtures, n_budgets))
        noise = sigma_seed * (
            math.sqrt(rho_checkpoint) * shared + math.sqrt(1.0 - rho_checkpoint) * independent
        )
    return truth + noise.mean(axis=1)


def _noisy_panel(
    truth: np.ndarray,
    n_seeds: int,
    sigma_seed: float,
    rng: np.random.Generator,
    rho_checkpoint: float,
) -> np.ndarray:
    return _noisy_panels(truth, n_seeds, sigma_seed, rng, rho_checkpoint, 1)[0]


def _rmse(observed: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((observed - predicted) ** 2)))


def clustered_loss_differentials(
    observed: np.ndarray,
    predicted_a: np.ndarray,
    predicted_b: np.ndarray,
) -> np.ndarray:
    """Return one mean squared-error difference per mixture."""
    loss_a = (observed - predicted_a) ** 2
    loss_b = (observed - predicted_b) ** 2
    return np.mean(loss_b - loss_a, axis=1)


def clustered_dm_report(
    observed: np.ndarray,
    predicted_a: np.ndarray,
    predicted_b: np.ndarray,
    *,
    alpha: float = ALPHA,
) -> dict[str, float | int | bool]:
    """Clustered DM statistic and two-sided Student-t p-value for one panel."""
    clustered = clustered_loss_differentials(
        np.asarray(observed, dtype=float),
        np.asarray(predicted_a, dtype=float),
        np.asarray(predicted_b, dtype=float),
    )
    n_mixtures = int(clustered.size)
    df = n_mixtures - 1
    mean = float(np.mean(clustered))
    sd = float(np.std(clustered, ddof=1))
    if sd <= 0:
        statistic = 0.0 if mean == 0 else math.copysign(math.inf, mean)
        p_value = 1.0 if mean == 0 else 0.0
    else:
        statistic = mean / (sd / math.sqrt(n_mixtures))
        p_value = 2.0 * (1.0 - student_t_cdf(abs(statistic), df))
    critical = student_t_critical_two_sided(alpha, df)
    return {
        "n_mixtures": n_mixtures,
        "df": df,
        "mean_clustered_loss_diff": mean,
        "sd_clustered_loss_diff": sd,
        "t_statistic": statistic,
        "t_critical": critical,
        "p_value_two_sided": p_value,
        "rejects_at_alpha": bool(p_value < alpha),
        "alpha": alpha,
    }


def diebold_mariano_rejects(
    observed: np.ndarray,
    predicted_a: np.ndarray,
    predicted_b: np.ndarray,
    *,
    alpha: float = ALPHA,
) -> bool:
    """Two-sided clustered Diebold-Mariano test with Student-t critical values."""
    return bool(diebold_mariano_reject_mask(observed, predicted_a, predicted_b, alpha=alpha))


def diebold_mariano_reject_mask(
    observed: np.ndarray,
    predicted_a: np.ndarray,
    predicted_b: np.ndarray,
    *,
    alpha: float = ALPHA,
) -> np.ndarray | bool:
    """Reject mask for one panel or a stack of panels with shape (n_draws, K, 3)."""
    observed_arr = np.asarray(observed, dtype=float)
    predicted_a_arr = np.asarray(predicted_a, dtype=float)
    predicted_b_arr = np.asarray(predicted_b, dtype=float)
    if observed_arr.ndim == 2:
        clustered = clustered_loss_differentials(observed_arr, predicted_a_arr, predicted_b_arr)
        n_mixtures = int(clustered.size)
        if n_mixtures < 2:
            raise ValueError("clustered DM needs at least two mixtures")
        mean = float(np.mean(clustered))
        sd = float(np.std(clustered, ddof=1))
        if sd <= 0:
            return False
        statistic = mean / (sd / math.sqrt(n_mixtures))
        critical = student_t_critical_two_sided(alpha, n_mixtures - 1)
        return abs(statistic) > critical
    if observed_arr.ndim != 3:
        raise ValueError("observed panels must have shape (K, 3) or (n_draws, K, 3)")
    loss_a = (observed_arr - predicted_a_arr) ** 2
    loss_b = (observed_arr - predicted_b_arr) ** 2
    clustered = np.mean(loss_b - loss_a, axis=2)
    n_mixtures = clustered.shape[1]
    if n_mixtures < 2:
        raise ValueError("clustered DM needs at least two mixtures")
    mean = clustered.mean(axis=1)
    sd = clustered.std(axis=1, ddof=1)
    statistic = np.divide(
        mean,
        sd / math.sqrt(n_mixtures),
        out=np.zeros_like(mean),
        where=sd > 0,
    )
    critical = student_t_critical_two_sided(alpha, n_mixtures - 1)
    return np.abs(statistic) > critical


def rmse_mde_pp(
    truth: np.ndarray,
    n_seeds: int,
    sigma_seed: float,
    rng: np.random.Generator,
    *,
    rho_checkpoint: float,
    n_draws: int = N_MONTE_CARLO,
    alpha: float = ALPHA,
) -> dict[str, float | list]:
    """Minimum constant-bias RMSE gap detected at 80 percent power."""
    chosen = None
    chosen_power = 0.0
    chosen_se = 0.0
    curve = []
    predictor_a = truth
    observed = _noisy_panels(truth, n_seeds, sigma_seed, rng, rho_checkpoint, n_draws)
    for delta in MDE_GRID_PP:
        predictor_b = truth + delta
        rejects = diebold_mariano_reject_mask(observed, predictor_a, predictor_b, alpha=alpha)
        wins = int(np.sum(rejects))
        gaps = np.sqrt(np.mean((observed - predictor_b) ** 2, axis=(1, 2))) - np.sqrt(
            np.mean((observed - predictor_a) ** 2, axis=(1, 2))
        )
        power = wins / n_draws
        se = math.sqrt(power * (1.0 - power) / n_draws)
        curve.append(
            {
                "delta_pp": delta,
                "power": power,
                "mc_se": se,
                "mean_rmse_gap_pp": float(np.mean(gaps)),
            }
        )
        if chosen is None and power >= TARGET_POWER:
            chosen = delta
            chosen_power = power
            chosen_se = se
    if chosen is None:
        chosen = float(MDE_GRID_PP[-1])
        chosen_power = float(curve[-1]["power"])
        chosen_se = float(curve[-1]["mc_se"])
    return {
        "rmse_mde_pp": float(chosen),
        "power_at_mde": float(chosen_power),
        "power_mc_se": float(chosen_se),
        "power_curve": curve,
        "t_critical": student_t_critical_two_sided(alpha, truth.shape[0] - 1),
        "df": truth.shape[0] - 1,
    }


def type_i_error_equal_mse(
    truth: np.ndarray,
    n_seeds: int,
    sigma_seed: float,
    rng: np.random.Generator,
    *,
    rho_checkpoint: float,
    n_draws: int = N_MONTE_CARLO,
    alpha: float = ALPHA,
    delta_pp: float = TYPE_I_DELTA_PP,
) -> dict[str, float]:
    """Empirical Type I error when two distinct predictors have equal true RMSE."""
    predictor_a = truth + delta_pp
    predictor_b = truth - delta_pp
    observed = _noisy_panels(truth, n_seeds, sigma_seed, rng, rho_checkpoint, n_draws)
    wins = int(np.sum(diebold_mariano_reject_mask(observed, predictor_a, predictor_b, alpha=alpha)))
    rate = wins / n_draws
    se = math.sqrt(rate * (1.0 - rate) / n_draws)
    return {
        "type_i_error": rate,
        "type_i_mc_se": se,
        "null_delta_pp": delta_pp,
        "predictor_a_true_rmse_pp": float(delta_pp),
        "predictor_b_true_rmse_pp": float(delta_pp),
    }


def primary_pair_power(
    truth: np.ndarray,
    alternative: np.ndarray,
    n_seeds: int,
    sigma_seed: float,
    rng: np.random.Generator,
    *,
    rho_checkpoint: float,
    n_draws: int = N_MONTE_CARLO,
    alpha: float = ALPHA,
) -> dict[str, float]:
    observed = _noisy_panels(truth, n_seeds, sigma_seed, rng, rho_checkpoint, n_draws)
    wins = int(np.sum(diebold_mariano_reject_mask(observed, truth, alternative, alpha=alpha)))
    power = wins / n_draws
    se = math.sqrt(power * (1.0 - power) / n_draws)
    return {"power": power, "mc_se": se, "pair_rmse_pp": _rmse(truth, alternative)}


def top1_regret_mde_pp(
    panel_size: int,
    n_seeds: int,
    sigma_seed: float,
    rng: np.random.Generator,
    n_draws: int = N_MONTE_CARLO,
) -> dict[str, float | list]:
    """Minimum top-1 utility gap recovered at 80 percent power on a K-mixture panel."""
    chosen = None
    chosen_power = 0.0
    chosen_se = 0.0
    curve = []
    for delta in MDE_GRID_PP:
        utilities = np.zeros(panel_size)
        utilities[0] = delta
        noisy = utilities + rng.normal(
            0.0, sigma_seed / math.sqrt(n_seeds), size=(n_draws, panel_size)
        )
        picked = np.argmax(noisy, axis=1)
        wins = int(np.sum(picked == 0))
        regrets = utilities[0] - utilities[picked]
        power = wins / n_draws
        se = math.sqrt(power * (1.0 - power) / n_draws)
        curve.append(
            {
                "delta_pp": delta,
                "power": power,
                "mc_se": se,
                "mean_regret_pp": float(np.mean(regrets)),
            }
        )
        if chosen is None and power >= TARGET_POWER:
            chosen = delta
            chosen_power = power
            chosen_se = se
    if chosen is None:
        chosen = float(MDE_GRID_PP[-1])
        chosen_power = float(curve[-1]["power"])
        chosen_se = float(curve[-1]["mc_se"])
    return {
        "top1_regret_mde_pp": float(chosen),
        "power_at_mde": float(chosen_power),
        "power_mc_se": float(chosen_se),
        "power_curve": curve,
    }


def pairwise_distinguishability(
    forecasts: Mapping[str, Sequence[Sequence[float]]],
    ranking_scores: Mapping[str, Mapping[str, float]],
    sigma_seed: float,
) -> list[dict[str, object]]:
    rows = []
    predictor_ids = list(CURVE_PREDICTOR_IDS)
    for left_index, left in enumerate(predictor_ids):
        for right in predictor_ids[left_index + 1 :]:
            curve_rmse = panel_rmse(forecasts[left], forecasts[right])
            left_top = None
            right_top = None
            disagreement = None
            if left in RANKING_PREDICTOR_IDS and right in RANKING_PREDICTOR_IDS:
                left_top = top1_choice(ranking_scores[left])
                right_top = top1_choice(ranking_scores[right])
                disagreement = left_top != right_top
            row: dict[str, object] = {
                "predictor_a": left,
                "predictor_b": right,
                "predicted_curve_rmse_pp": curve_rmse,
                "top1_choice_a": left_top if left_top is not None else "",
                "top1_choice_b": right_top if right_top is not None else "",
                "top1_choice_disagreement": disagreement if disagreement is not None else "",
            }
            for n_seeds in SEED_COUNTS:
                se = sigma_seed / math.sqrt(n_seeds)
                row[f"curve_rmse_over_s{n_seeds}_se"] = curve_rmse / se
                row[f"exceeds_s{n_seeds}_noise_floor"] = bool(curve_rmse > se)
            rows.append(row)
    return rows


def ranking_score_maps(
    mixture_ids: Sequence[str],
    forecasts: Mapping[str, Sequence[Sequence[float]]],
    mixtures: Sequence[Mapping[str, object]],
) -> dict[str, dict[str, float]]:
    by_id = {str(row["mixture_id"]): row for row in mixtures}
    scores: dict[str, dict[str, float]] = {predictor: {} for predictor in RANKING_PREDICTOR_IDS}
    for index, mixture_id in enumerate(mixture_ids):
        scores["plugin_rho_h"][mixture_id] = float(forecasts["plugin_rho_h"][index][-1])
        scores["component_weighted_outcome"][mixture_id] = float(
            forecasts["component_weighted_outcome"][index][-1]
        )
        scores["component_weighted_coordinates"][mixture_id] = float(
            forecasts["component_weighted_coordinates"][index][-1]
        )
        scores["h_only_ranking"][mixture_id] = float(by_id[mixture_id]["H_mix"])
        scores["best_single_quadrant"][mixture_id] = float(
            by_id[mixture_id]["best_single_quadrant_rank_score"]
        )
    return scores


def nested_panel_ids(library_ids: Sequence[str], panel_size: int) -> list[str]:
    if panel_size > len(library_ids):
        raise ValueError("panel size exceeds the frozen mixture library")
    return list(library_ids[:panel_size])


def run_power_analysis(
    library_forecasts: Mapping[str, Sequence[Sequence[float]]],
    library_ids: Sequence[str],
    sigma_seed: float,
    *,
    empirical_checkpoint_correlation: float,
    n_draws: int = N_MONTE_CARLO,
    seed: int = POWER_SEED,
) -> dict:
    rng = np.random.default_rng(seed)
    floors = [permutation_floors(panel_size) for panel_size in PANEL_SIZES]
    correlations = list(CHECKPOINT_CORRELATIONS)
    if empirical_checkpoint_correlation not in correlations:
        correlations.append(float(empirical_checkpoint_correlation))
    mde_rows = []
    pair_rows = []
    plugin = _as_array(library_forecasts["plugin_rho_h"])
    outcome = _as_array(library_forecasts["component_weighted_outcome"])
    for rho_checkpoint in correlations:
        for panel_size in PANEL_SIZES:
            truth = plugin[:panel_size]
            outcome_panel = outcome[:panel_size]
            for n_seeds in SEED_COUNTS:
                rmse_stats = rmse_mde_pp(
                    truth,
                    n_seeds,
                    sigma_seed,
                    rng,
                    rho_checkpoint=rho_checkpoint,
                    n_draws=n_draws,
                )
                type_i = type_i_error_equal_mse(
                    truth,
                    n_seeds,
                    sigma_seed,
                    rng,
                    rho_checkpoint=rho_checkpoint,
                    n_draws=n_draws,
                )
                regret_stats = top1_regret_mde_pp(
                    panel_size, n_seeds, sigma_seed, rng, n_draws=n_draws
                )
                pair_stats = primary_pair_power(
                    outcome_panel,
                    truth,
                    n_seeds,
                    sigma_seed,
                    rng,
                    rho_checkpoint=rho_checkpoint,
                    n_draws=n_draws,
                )
                mde_rows.append(
                    {
                        "panel_size": panel_size,
                        "n_seeds": n_seeds,
                        "rho_checkpoint": rho_checkpoint,
                        "sigma_seed_pp": sigma_seed,
                        "s_seed_mean_se_pp": sigma_seed / math.sqrt(n_seeds),
                        "rmse_mde_pp": rmse_stats["rmse_mde_pp"],
                        "rmse_power_at_mde": rmse_stats["power_at_mde"],
                        "rmse_power_mc_se": rmse_stats["power_mc_se"],
                        "rmse_type_i_error": type_i["type_i_error"],
                        "rmse_type_i_mc_se": type_i["type_i_mc_se"],
                        "t_critical": rmse_stats["t_critical"],
                        "t_df": rmse_stats["df"],
                        "top1_regret_mde_pp": regret_stats["top1_regret_mde_pp"],
                        "top1_power_at_mde": regret_stats["power_at_mde"],
                        "top1_power_mc_se": regret_stats["power_mc_se"],
                        "rmse_permutation_floor": 1.0 / math.factorial(panel_size),
                        "top1_regret_permutation_floor": 1.0 / panel_size,
                        "n_monte_carlo": n_draws,
                        "alpha": ALPHA,
                        "target_power": TARGET_POWER,
                    }
                )
                pair_rows.append(
                    {
                        "panel_size": panel_size,
                        "n_seeds": n_seeds,
                        "rho_checkpoint": rho_checkpoint,
                        "pair": "component_weighted_outcome vs plugin_rho_h",
                        "pair_rmse_pp": pair_stats["pair_rmse_pp"],
                        "power": pair_stats["power"],
                        "mc_se": pair_stats["mc_se"],
                        "reaches_target_power": bool(pair_stats["power"] >= TARGET_POWER),
                    }
                )
    return {
        "schema": "mathematics-prospective-panel-power-v2",
        "seed": seed,
        "n_monte_carlo": n_draws,
        "alpha": ALPHA,
        "target_power": TARGET_POWER,
        "sigma_seed_pp": sigma_seed,
        "empirical_checkpoint_correlation": empirical_checkpoint_correlation,
        "checkpoint_correlations": correlations,
        "library_ids": list(library_ids),
        "permutation_floors": floors,
        "mde_rows": mde_rows,
        "primary_pair_power_rows": pair_rows,
        "rmse_test": (
            "Two-sided clustered Diebold-Mariano test. Each mixture contributes one "
            "observation: the mean squared-error difference across the three budgets. "
            "The critical value is the Student-t quantile with df = K - 1 at alpha = 0.05."
        ),
        "type_i_null": (
            "Two distinct predictors sit on opposite sides of the planted truth by "
            f"{TYPE_I_DELTA_PP} percentage point, so both have the same true RMSE and "
            "the clustered loss differential has nonzero variance."
        ),
        "top1_rule": (
            "A draw succeeds when the noisy S-seed mean selects the planted best mixture. "
            "This recovery rate is a power calculation, separate from the exact "
            "top-1 permutation floor 1/K."
        ),
        "noise_model": (
            "Gaussian seed noise with standard deviation sigma_seed, estimated from the "
            "released 14B two-seed single-cell utility differences. Checkpoint correlation "
            "is 0.0, 0.5, and an uninformative 4-cell residual-correlation average."
        ),
    }
