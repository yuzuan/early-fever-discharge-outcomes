#!/usr/bin/env python3
"""Helper functions for external analyses in eICU-CRD v2.0."""

from __future__ import annotations

import warnings
from typing import Any
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit

def motor_category(value: Any) -> str:
    if pd.isna(value) or float(value) == -1.0:
        return "missing"
    numeric = float(value)
    if numeric == 6.0:
        return "6"
    if numeric in (4.0, 5.0):
        return "4-5"
    if numeric in (1.0, 2.0, 3.0):
        return "1-3"
    return "missing"


def rank_filter_with_intercept(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop design columns that are exactly collinear with the intercept or preceding columns."""
    kept: list[str] = []
    intercept = np.ones((len(frame), 1), dtype=float)
    rank = 1
    for name in frame.columns:
        values = frame[name].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite values in eICU design column {name}")
        candidate = np.column_stack([intercept, frame[[*kept, name]].to_numpy(dtype=float)])
        candidate_rank = int(np.linalg.matrix_rank(candidate))
        if candidate_rank > rank:
            kept.append(name)
            rank = candidate_rank
    return frame[kept]


def fit_cluster_logistic(
    outcome: pd.Series,
    design: pd.DataFrame,
    hospital_id: pd.Series,
) -> dict[str, Any]:
    """Fit logistic regression and sum the row scores by hospitalid for the cluster-robust covariance."""
    design = rank_filter_with_intercept(design)
    y = outcome.to_numpy(dtype=float)
    x0 = design.to_numpy(dtype=float)
    x = np.column_stack([np.ones(len(y), dtype=float), x0])
    names = ["intercept", *design.columns.tolist()]
    model = sm.GLM(y, x, family=sm.families.Binomial())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = model.fit(maxiter=300, tol=1e-10, disp=0)
    if not bool(getattr(fit, "converged", True)):
        raise RuntimeError("The eICU logistic model did not converge")
    beta = np.asarray(fit.params, dtype=float)
    if not np.isfinite(beta).all():
        raise RuntimeError("Nonfinite coefficients in the eICU logistic model")
    linear_predictor = np.einsum("ij,j->i", x, beta, optimize=False)
    if not np.isfinite(linear_predictor).all():
        raise RuntimeError("Nonfinite linear predictions in the eICU logistic model")
    probability = expit(linear_predictor)
    weights = probability * (1.0 - probability)
    bread = np.einsum("ni,n,nj->ij", x, weights, x, optimize=False)
    if not np.isfinite(bread).all():
        raise RuntimeError("Nonfinite Fisher information in the eICU logistic model")
    if np.linalg.matrix_rank(bread) < bread.shape[0]:
        raise RuntimeError("Rank-deficient Fisher information in the eICU logistic model")
    bread_inv = np.linalg.inv(bread)
    scores = (y - probability)[:, None] * x

    groups = hospital_id.astype("string").fillna("missing_hospital").to_numpy()
    unique_groups, inverse = np.unique(groups, return_inverse=True)
    if len(unique_groups) < 2:
        raise RuntimeError("Cluster-robust inference for eICU requires at least two hospitals")
    cluster_scores = np.zeros((len(unique_groups), x.shape[1]), dtype=float)
    np.add.at(cluster_scores, inverse, scores)
    meat = np.einsum("gi,gj->ij", cluster_scores, cluster_scores, optimize=False)
    covariance = np.einsum("ij,jk,kl->il", bread_inv, meat, bread_inv, optimize=False)
    n = len(y)
    p = x.shape[1]
    g = len(unique_groups)
    if n > p and g > 1:
        covariance *= (g / (g - 1.0)) * ((n - 1.0) / (n - p))
    if not np.isfinite(covariance).all():
        raise RuntimeError("Nonfinite estimates in the eICU model with hospital clustering")
    return {
        "names": names,
        "params": beta,
        "cov": covariance,
        "clusters": int(g),
        "variance_method": "hospitalid cluster-robust sandwich with finite-cluster correction",
    }
