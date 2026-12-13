#!/usr/bin/env python3
"""Statistical functions for the acute brain injury cohort."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import norm, t as student_t
from statsmodels.miscmodels.ordinal_model import OrderedModel

CATEGORY_LEVELS: dict[str, list[str]] = {
    "sex_cat": ["F", "M", "missing"],
    "disease_type_cat": ["spontaneous", "traumatic", "both", "missing"],
    "gcs_motor_cat": ["6", "4-5", "1-3", "missing"],
    "gcs_intubated_cat": ["no", "yes"],
    "midline_shift_cat": ["explicit_negative", "positive", "not_mentioned", "no_first_ct"],
    "intraventricular_hemorrhage_cat": [
        "explicit_negative",
        "positive",
        "not_mentioned",
        "no_first_ct",
    ],
    "herniation_cat": ["explicit_negative", "positive", "not_mentioned", "no_first_ct"],
    "diabetes_cat": ["no", "yes", "missing"],
    "chronic_anticoagulation_cat": ["no", "yes", "missing"],
    "year_group_cat": ["2014 - 2016", "2017 - 2019", "missing"],
}


def json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)!r} to JSON")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False, default=json_default)
        handle.write("\n")


def _binary_category(series: pd.Series, name: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    invalid = series.notna() & ~numeric.isin([0, 1])
    if invalid.any():
        values = sorted(series.loc[invalid].astype(str).unique().tolist())
        raise ValueError(f"Expected binary values in {name}, found {values[:10]}")
    out = pd.Series("missing", index=series.index, dtype="object")
    out.loc[numeric.eq(0)] = "no"
    out.loc[numeric.eq(1)] = "yes"
    return out


def _binary_category_missing_as_no(series: pd.Series, name: str) -> pd.Series:
    """Code missing intubation status at first GCS as no because the GCS missingness indicator already captures it."""
    numeric = pd.to_numeric(series, errors="coerce")
    invalid = series.notna() & ~numeric.isin([0, 1])
    if invalid.any():
        values = sorted(series.loc[invalid].astype(str).unique().tolist())
        raise ValueError(f"Expected binary values in {name}, found {values[:10]}")
    out = pd.Series("no", index=series.index, dtype="object")
    out.loc[numeric.eq(1)] = "yes"
    return out


def prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive model variables from individual records according to the prespecified protocol."""
    data = frame.copy()
    numeric_cols = [
        "age",
        "admission_glucose_mgdl",
        "inr_first",
        "platelets_first",
        "creatinine_first",
        "functional_outcome",
        "in_hospital_mortality",
        "discharge_home",
        "discharge_confusion",
        "has_functional_outcome",
    ]
    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    if data["age"].isna().any():
        raise ValueError("Age is missing and the protocol does not specify age imputation")

    data["sex_cat"] = data["sex"].astype("string").fillna("missing").str.upper().astype(str)
    data["sex_cat"] = data["sex_cat"].where(data["sex_cat"].isin(["F", "M"]), "missing")
    data["disease_type_cat"] = data["disease_type"].astype("string").fillna("missing").astype(str)
    data["gcs_motor_cat"] = data["gcs_motor_category"].astype("string").fillna("missing").astype(str)
    data["gcs_intubated_cat"] = _binary_category_missing_as_no(
        data["gcs_intubated"], "gcs_intubated"
    )
    for source, target in [
        ("midline_shift", "midline_shift_cat"),
        ("intraventricular_hemorrhage", "intraventricular_hemorrhage_cat"),
        ("herniation", "herniation_cat"),
    ]:
        data[target] = data[source].astype("string").fillna("no_first_ct").astype(str)
    data["diabetes_cat"] = _binary_category(data["diabetes_code"], "diabetes_code")
    data["chronic_anticoagulation_cat"] = _binary_category(
        data["chronic_anticoagulation_history"], "chronic_anticoagulation_history"
    )
    data["year_group_cat"] = data["year_group"].astype("string").fillna("missing").astype(str)

    inr = pd.to_numeric(data["inr_first"], errors="coerce")
    creat = pd.to_numeric(data["creatinine_first"], errors="coerce")
    platelet = pd.to_numeric(data["platelets_first"], errors="coerce")
    if (inr.dropna() <= 0).any():
        raise ValueError("Cannot log-transform nonpositive values of inr_first")
    if (platelet.dropna() < 0).any():
        raise ValueError("Negative values in platelets_first")
    creat_invalid = creat.notna() & creat.le(0)
    data["creatinine_nonpositive_treated_missing"] = creat_invalid.astype(int)
    creat = creat.mask(creat_invalid)
    data["log_inr_first"] = np.log(inr)
    data["platelets_first"] = platelet
    data["log_creatinine_first"] = np.log(creat)

    for col, levels in CATEGORY_LEVELS.items():
        invalid = ~data[col].isin(levels)
        if invalid.any():
            values = sorted(data.loc[invalid, col].astype(str).unique().tolist())
            raise ValueError(f"Unexpected levels in {col} include {values[:10]}")
    return data


def rcs_knots(values: pd.Series | np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(values, dtype=float)
    knots = tuple(float(v) for v in np.quantile(x, [0.10, 0.50, 0.90]))
    if not (knots[0] < knots[1] < knots[2]):
        raise ValueError(f"Restricted cubic spline knots must increase strictly, got {knots}")
    return knots


def rcs_nonlinear(values: pd.Series | np.ndarray, knots: tuple[float, float, float]) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    k1, k2, k3 = knots

    def tp(z: np.ndarray, knot: float) -> np.ndarray:
        return np.maximum(z - knot, 0.0) ** 3

    basis = tp(x, k1) - ((k3 - k1) / (k3 - k2)) * tp(x, k2) + (
        (k2 - k1) / (k3 - k2)
    ) * tp(x, k3)
    return basis / ((k3 - k1) ** 2)


def _safe_name(value: str) -> str:
    out = value
    for old, new in [(" ", "_"), ("-", "_"), ("/", "_"), (".", "_")]:
        out = out.replace(old, new)
    return out


def _standardize(values: np.ndarray, name: str) -> np.ndarray | None:
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Missing or infinite values remain in continuous design column {name}")
    sd = float(np.std(values, ddof=0))
    if sd <= 1e-12:
        return None
    return (values - float(np.mean(values))) / sd


def _rank_filter_with_intercept(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop logistic model terms that are exactly collinear with the intercept or previously retained columns."""
    kept: list[str] = []
    intercept = np.ones((len(frame), 1), dtype=float)
    rank = 1
    for name in frame.columns:
        values = frame[name].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite values in design column {name}")
        candidate = np.column_stack(
            [intercept, frame[[*kept, name]].to_numpy(dtype=float)]
        )
        candidate_rank = int(np.linalg.matrix_rank(candidate))
        if candidate_rank > rank:
            kept.append(name)
            rank = candidate_rank
    if not kept:
        raise ValueError("All logistic design columns except the intercept are redundant")
    return frame[kept]


def fit_ordered(frame: pd.DataFrame, outcome_col: str, design: pd.DataFrame) -> dict[str, Any]:
    """Fit an unweighted proportional odds model and return the HC0 covariance matrix."""
    y = pd.to_numeric(frame[outcome_col], errors="raise").astype(int)
    levels = sorted(y.unique().tolist())
    if levels != [0, 1, 2, 3, 4]:
        raise RuntimeError(f"Expected all outcome levels from 0 to 4 in the ordinal model, found {levels}")
    model = OrderedModel(y, design, distr="logit")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = model.fit(method="bfgs", maxiter=1000, disp=False, cov_type="HC0")
    if not bool(getattr(fit, "mle_retvals", {}).get("converged", True)):
        raise RuntimeError(f"Proportional odds model failed to converge with diagnostics {getattr(fit, 'mle_retvals', {})}")
    k = design.shape[1]
    params_all = np.asarray(fit.params, dtype=float)
    cov_all = np.asarray(fit.cov_params(), dtype=float)
    params = params_all[:k]
    cov = cov_all[:k, :k]
    if not np.isfinite(params).all() or not np.isfinite(cov).all():
        raise RuntimeError("Nonfinite parameter or covariance estimate in the proportional odds model")
    return {"names": list(design.columns), "params": params, "cov": cov, "llf": float(fit.llf)}


def fit_logistic(
    outcome: pd.Series | np.ndarray,
    design: pd.DataFrame,
    *,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit logistic regression and compute the HC0 sandwich covariance and individual score contributions."""
    y = np.asarray(outcome, dtype=float)
    design = _rank_filter_with_intercept(design)
    x0 = design.to_numpy(dtype=float)
    x = np.column_stack([np.ones(len(y), dtype=float), x0])
    names = ["intercept", *design.columns.tolist()]
    w = np.ones(len(y), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if len(y) != len(w) or x.shape[0] != len(y):
        raise ValueError("Logistic model inputs have different lengths")
    if not np.isfinite(x).all() or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("Invalid values in the logistic design matrix or weights")
    model = sm.GLM(y, x, family=sm.families.Binomial(), freq_weights=w)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = model.fit(maxiter=300, tol=1e-10, disp=0)
    if not bool(getattr(fit, "converged", True)):
        raise RuntimeError("Logistic regression did not converge")
    beta = np.asarray(fit.params, dtype=float)
    if not np.isfinite(beta).all():
        raise RuntimeError("Nonfinite logistic regression parameters")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        linear_predictor = x @ beta
    if not np.isfinite(linear_predictor).all():
        raise RuntimeError("Diverging logistic estimates suggest complete or quasi-complete separation")
    probability = expit(linear_predictor)
    v = w * probability * (1.0 - probability)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        bread = x.T @ (v[:, None] * x)
    if not np.isfinite(bread).all():
        raise RuntimeError("Nonfinite Fisher information suggests numerical instability or separation")
    if np.linalg.matrix_rank(bread) < bread.shape[0]:
        raise RuntimeError("Rank-deficient information matrix in logistic regression")
    bread_inv = np.linalg.inv(bread)
    scores = (w * (y - probability))[:, None] * x
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        robust_cov = bread_inv @ (scores.T @ scores) @ bread_inv
    if not np.isfinite(beta).all() or not np.isfinite(robust_cov).all():
        raise RuntimeError("Nonfinite logistic regression estimates")
    return {
        "names": names,
        "params": beta,
        "cov": robust_cov,
        "probability": probability,
        "bread_inv": bread_inv,
        "scores": scores,
    }


def rubin_pool(estimates: list[float], variances: list[float]) -> dict[str, Any]:
    q = np.asarray(estimates, dtype=float)
    u = np.asarray(variances, dtype=float)
    m = len(q)
    if m < 2 or len(u) != m:
        raise ValueError("Rubin's rules require at least two imputation estimates")
    qbar = float(q.mean())
    ubar = float(u.mean())
    between = float(np.var(q, ddof=1))
    total = ubar + (1.0 + 1.0 / m) * between
    if total <= 0 or not np.isfinite(total):
        raise RuntimeError("Invalid total variance after pooling")
    se = math.sqrt(total)
    if between <= 1e-16:
        df = math.inf
        critical = float(norm.ppf(0.975))
        p = float(2.0 * norm.sf(abs(qbar / se)))
    else:
        relative = ((1.0 + 1.0 / m) * between) / ubar if ubar > 0 else math.inf
        df = float((m - 1) * (1.0 + 1.0 / relative) ** 2) if math.isfinite(relative) else float(m - 1)
        critical = float(student_t.ppf(0.975, df))
        p = float(2.0 * student_t.sf(abs(qbar / se), df))
    low = qbar - critical * se
    high = qbar + critical * se
    return {
        "log_or": qbar,
        "or": float(np.exp(qbar)),
        "ci95": [float(np.exp(low)), float(np.exp(high))],
        "p": p,
        "se_log_or": se,
        "rubin_within_variance": ubar,
        "rubin_between_variance": between,
        "rubin_total_variance": total,
        "rubin_df": None if not math.isfinite(df) else df,
        "m": m,
    }


def rubin_matrix(
    estimates: list[np.ndarray], covariances: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    q = np.stack(estimates)
    ubar = np.mean(np.stack(covariances), axis=0)
    between = np.array([[float(np.var(q[:, 0], ddof=1))]]) if q.shape[1] == 1 else np.cov(q, rowvar=False, ddof=1)
    total = ubar + (1.0 + 1.0 / len(q)) * between
    return q.mean(axis=0), np.asarray(total, dtype=float)


def pool_parameter(fits: list[dict[str, Any]], name: str) -> dict[str, Any]:
    estimates: list[float] = []
    variances: list[float] = []
    for fit in fits:
        idx = fit["names"].index(name)
        estimates.append(float(fit["params"][idx]))
        variances.append(float(fit["cov"][idx, idx]))
    return rubin_pool(estimates, variances)


def pool_linear_combination(
    fits: list[dict[str, Any]], coefficients: dict[str, float]
) -> dict[str, Any]:
    estimates: list[float] = []
    variances: list[float] = []
    for fit in fits:
        indices = [fit["names"].index(name) for name in coefficients]
        weights = np.asarray([coefficients[name] for name in coefficients], dtype=float)
        beta = fit["params"][indices]
        cov = fit["cov"][np.ix_(indices, indices)]
        estimates.append(float(weights @ beta))
        variances.append(float(weights @ cov @ weights))
    return rubin_pool(estimates, variances)


def _ordered_cuts(theta: np.ndarray) -> np.ndarray:
    first = float(theta[0])
    increments = np.exp(np.clip(theta[1:4], -30.0, 30.0))
    return np.r_[first, first + np.cumsum(increments)]


def _common_ordered_score_matrix(
    theta: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    theta = np.asarray(theta, dtype=float)
    # BFGS may try extreme parameter values. Exclude them from likelihood and covariance calculations.
    if not np.isfinite(theta).all() or np.max(np.abs(theta)) > 1e6:
        raise FloatingPointError("Nonfinite or extreme trial parameters in the weighted ordinal model")
    cuts = _ordered_cuts(theta)
    beta = theta[4:]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        eta = x @ beta
    if not np.isfinite(eta).all():
        raise FloatingPointError("Nonfinite linear predictions in the weighted ordinal model")
    cumulative = expit(cuts[None, :] - eta[:, None])
    density = cumulative * (1.0 - cumulative)
    probs = np.column_stack(
        [
            cumulative[:, 0],
            cumulative[:, 1] - cumulative[:, 0],
            cumulative[:, 2] - cumulative[:, 1],
            cumulative[:, 3] - cumulative[:, 2],
            1.0 - cumulative[:, 3],
        ]
    )
    selected = probs[np.arange(len(y)), y]
    if (selected <= 1e-12).any() or not np.isfinite(selected).all():
        raise FloatingPointError("Nonpositive category probability in the ordinal model")

    cut_score = np.zeros((len(y), 4), dtype=float)
    eta_ratio = np.zeros(len(y), dtype=float)
    mask = y == 0
    cut_score[mask, 0] = density[mask, 0] / selected[mask]
    eta_ratio[mask] = -density[mask, 0] / selected[mask]
    for level in [1, 2, 3]:
        mask = y == level
        cut_score[mask, level] = density[mask, level] / selected[mask]
        cut_score[mask, level - 1] = -density[mask, level - 1] / selected[mask]
        eta_ratio[mask] = (density[mask, level - 1] - density[mask, level]) / selected[mask]
    mask = y == 4
    cut_score[mask, 3] = -density[mask, 3] / selected[mask]
    eta_ratio[mask] = density[mask, 3] / selected[mask]

    increments = np.exp(np.clip(theta[1:4], -30.0, 30.0))
    threshold_score = np.column_stack(
        [
            cut_score.sum(axis=1),
            increments[0] * cut_score[:, 1:].sum(axis=1),
            increments[1] * cut_score[:, 2:].sum(axis=1),
            increments[2] * cut_score[:, 3],
        ]
    )
    beta_score = eta_ratio[:, None] * x
    score = np.column_stack([threshold_score, beta_score]) * weights[:, None]
    if not np.isfinite(score).all():
        raise FloatingPointError("Nonfinite score in the weighted ordinal model")
    return weights * np.log(selected), score


def _numeric_hessian_from_gradient(function, theta: np.ndarray) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    p = len(theta)
    steps = 1e-5 * (1.0 + np.abs(theta))
    hessian = np.zeros((p, p), dtype=float)
    for index in range(p):
        delta = np.zeros(p, dtype=float)
        delta[index] = steps[index]
        plus = np.asarray(function(theta + delta), dtype=float)
        minus = np.asarray(function(theta - delta), dtype=float)
        hessian[:, index] = (plus - minus) / (2.0 * steps[index])
    return (hessian + hessian.T) / 2.0


def fit_weighted_ordered(
    frame: pd.DataFrame,
    outcome_col: str,
    design: pd.DataFrame,
    weights: np.ndarray,
    *,
    start_fit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate the full weighted proportional odds likelihood and use individual scores for the sandwich variance."""
    y = pd.to_numeric(frame[outcome_col], errors="raise").astype(int).to_numpy()
    if sorted(np.unique(y).tolist()) != [0, 1, 2, 3, 4]:
        raise RuntimeError("The weighted ordinal sample lacks one or more outcome levels from 0 to 4")
    x = design.to_numpy(dtype=float)
    w = np.asarray(weights, dtype=float)
    if (w <= 0).any() or not np.isfinite(w).all():
        raise ValueError("Inverse probability weights must be finite and positive")

    total = float(w.sum())
    cumulative = [float(np.clip(w[y <= cut].sum() / total, 1e-4, 1 - 1e-4)) for cut in range(4)]
    cuts0 = np.asarray([logit(value) for value in cumulative], dtype=float)
    cuts0 = np.maximum.accumulate(cuts0 + np.arange(4) * 1e-4)
    diffs = np.maximum(np.diff(cuts0), 1e-3)
    beta0 = np.zeros(x.shape[1], dtype=float)
    if start_fit is not None:
        beta0 = np.asarray(
            [start_fit["params"][start_fit["names"].index(name)] for name in design.columns],
            dtype=float,
        )
    initial = np.r_[cuts0[0], np.log(diffs), beta0]

    def nll(theta: np.ndarray) -> float:
        try:
            loglike, _ = _common_ordered_score_matrix(theta, y, x, w)
        except FloatingPointError:
            return 1e100
        return -float(loglike.sum())

    def gradient(theta: np.ndarray) -> np.ndarray:
        try:
            _, score = _common_ordered_score_matrix(theta, y, x, w)
        except FloatingPointError:
            return np.ones_like(theta) * 1e50
        return -score.sum(axis=0)

    opt = minimize(nll, initial, jac=gradient, method="BFGS", options={"maxiter": 1000, "gtol": 1e-7})
    if not opt.success:
        grad_norm = float(np.linalg.norm(gradient(np.asarray(opt.x, dtype=float)), ord=np.inf))
        if grad_norm > 2e-5:
            raise RuntimeError(f"Weighted proportional odds model failed to converge ({opt.message}, |grad|={grad_norm:.3g})")
    theta = np.asarray(opt.x, dtype=float)
    _, scores = _common_ordered_score_matrix(theta, y, x, w)
    hessian = _numeric_hessian_from_gradient(gradient, theta)
    if np.linalg.matrix_rank(hessian) < hessian.shape[0]:
        raise RuntimeError("Rank-deficient Hessian in the weighted proportional odds model")
    bread_inv = np.linalg.inv(hessian)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        meat = scores.T @ scores
        robust_cov = bread_inv @ meat @ bread_inv
    if not np.isfinite(meat).all() or not np.isfinite(robust_cov).all():
        raise RuntimeError("Nonfinite sandwich variance in the weighted proportional odds model")
    beta = theta[4:]
    beta_cov = robust_cov[4:, 4:]
    if not np.isfinite(beta).all() or not np.isfinite(beta_cov).all():
        raise RuntimeError("Nonfinite estimates in the weighted proportional odds model")
    return {"names": list(design.columns), "params": beta, "cov": beta_cov, "llf_weighted": -nll(theta)}


def e_value_from_or(estimate: dict[str, Any]) -> dict[str, Any]:
    """Approximate the risk ratio with the square root of the common odds ratio before calculating the E-value."""
    odds_ratio = float(estimate["or"])
    low, high = [float(v) for v in estimate["ci95"]]
    rr = math.sqrt(odds_ratio)
    rr_low = math.sqrt(low)
    rr_high = math.sqrt(high)

    def ev(value: float) -> float:
        if value <= 0:
            raise ValueError("The risk ratio for the E-value must be positive")
        rr_strength = value if value >= 1.0 else 1.0 / value
        return float(rr_strength + math.sqrt(rr_strength * (rr_strength - 1.0)))

    if low <= 1.0 <= high:
        ci_value = 1.0
    elif odds_ratio >= 1.0:
        ci_value = rr_low
    else:
        ci_value = rr_high
    return {
        "cor": odds_ratio,
        "approx_rr_sqrt_cor": rr,
        "approx_rr_ci95": [rr_low, rr_high],
        "e_value_point": ev(rr),
        "e_value_ci_limit_closest_to_null": ev(ci_value),
    }
