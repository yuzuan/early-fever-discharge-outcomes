#!/usr/bin/env python3
"""Post hoc analysis of the four-level mobility outcome among survivors discharged without hospice."""

from __future__ import annotations

import importlib.util
import hashlib
import json
import math
import platform
import time
import warnings
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from statsmodels.miscmodels.ordinal_model import OrderedModel


P = Path(__file__).resolve().parents[1]
MODEL_PATH = P / "scripts/02_models.py"

spec = importlib.util.spec_from_file_location("ich_early_fever_models", MODEL_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot load {MODEL_PATH}")
M02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M02)

prep = M02.prep
impute = M02.impute
design = M02.design
po = M02.po
M = M02.M
SEED = M02.SEED
IMP = M02.IMP
U = M02.U


def fit_ordered_levels(
    frame: pd.DataFrame,
    outcome_col: str,
    design: pd.DataFrame,
    levels: list[int],
) -> dict:
    """Follow U.fit_ordered but check the observed outcome categories against the supplied levels."""
    y = pd.to_numeric(frame[outcome_col], errors="raise").astype(int)
    observed_levels = sorted(y.unique().tolist())
    if observed_levels != levels:
        raise RuntimeError(f"Expected outcome levels {levels} in the ordinal model, found {observed_levels}")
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


def count_by_fever(frame: pd.DataFrame, levels: list[int]) -> dict:
    out = {}
    for fever_value in [1, 0]:
        z = frame.loc[frame.fever.eq(fever_value), "functional_outcome"]
        out[str(fever_value)] = [int(z.eq(level).sum()) for level in levels]
    return out


def assert_counts(
    frame: pd.DataFrame,
    *,
    expected_n: int,
    expected_fever: int,
    levels: list[int],
    fever_counts: list[int],
    no_fever_counts: list[int],
    label: str,
) -> dict:
    observed = count_by_fever(frame, levels)
    if len(frame) != expected_n:
        raise AssertionError(f"{label} sample size mismatch ({len(frame)} != {expected_n})")
    if int(frame.fever.sum()) != expected_fever:
        raise AssertionError(f"{label} fever count mismatch ({int(frame.fever.sum())} != {expected_fever})")
    if observed["1"] != fever_counts:
        raise AssertionError(f"{label} outcome counts in the fever group differ ({observed['1']} != {fever_counts})")
    if observed["0"] != no_fever_counts:
        raise AssertionError(f"{label} outcome counts in the no-fever group differ ({observed['0']} != {no_fever_counts})")
    return {
        "n": int(len(frame)),
        "fever": int(frame.fever.sum()),
        "outcome_levels": levels,
        "fever_counts": observed["1"],
        "no_fever_counts": observed["0"],
        "assertion": "passed",
    }


def single_parameter(fit: dict, name: str) -> dict:
    idx = fit["names"].index(name)
    beta = float(fit["params"][idx])
    variance = float(fit["cov"][idx, idx])
    if variance <= 0 or not math.isfinite(variance):
        raise RuntimeError(f"Invalid variance for {name} ({variance})")
    se = math.sqrt(variance)
    low = beta - float(norm.ppf(0.975)) * se
    high = beta + float(norm.ppf(0.975)) * se
    return {
        "log_or": beta,
        "or": float(np.exp(beta)),
        "ci95": [float(np.exp(low)), float(np.exp(high))],
        "p": float(2.0 * norm.sf(abs(beta / se))),
        "se_log_or": se,
    }


def brant_three(imps: list[pd.DataFrame], knots: tuple[float, float, float]) -> tuple[dict, dict]:
    joint_estimates = []
    joint_covariances = []
    cut_fits = {cut: [] for cut in [1, 2, 3]}
    for z in imps:
        x = design(z, knots, ["fever"])
        y = z.functional_outcome.astype(int).to_numpy()
        betas = []
        influences = []
        for cut in [1, 2, 3]:
            fit = U.fit_logistic((y >= cut).astype(float), x)
            idx = fit["names"].index("fever")
            beta = float(fit["params"][idx])
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                influence = fit["scores"] @ fit["bread_inv"][:, idx]
            if not np.isfinite(influence).all():
                raise RuntimeError(f"Nonfinite influence function at Brant cutpoint {cut}")
            betas.append(beta)
            influences.append(np.asarray(influence, dtype=float))
            cut_fits[cut].append(fit)
        joint_cov = np.array(
            [[float(np.sum(influences[i] * influences[j])) for j in range(3)] for i in range(3)],
            dtype=float,
        )
        joint_estimates.append(np.asarray(betas, dtype=float))
        joint_covariances.append(joint_cov)

    mean, total_cov = U.rubin_matrix(joint_estimates, joint_covariances)
    contrast = np.array([[1.0, -1.0, 0.0], [1.0, 0.0, -1.0]], dtype=float)
    diff = contrast @ mean
    covariance = contrast @ total_cov @ contrast.T
    if np.linalg.matrix_rank(covariance) < 2:
        raise RuntimeError("Rank-deficient covariance matrix for the Brant-type joint Wald test")
    statistic = float(diff @ np.linalg.inv(covariance) @ diff)
    brant = {"chi2": statistic, "df": 2, "p": float(chi2.sf(statistic, 2))}
    cutpoints = {f"y>={cut}": U.pool_parameter(cut_fits[cut], "fever") for cut in [1, 2, 3]}
    return brant, cutpoints


def fmt_estimate(result: dict) -> str:
    return f"{result['or']:.4f} ({result['ci95'][0]:.4f}–{result['ci95'][1]:.4f}), P={result['p']:.4g}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_report(out: dict) -> None:
    rows = [
        ("Primary estimate for the four-level ordinal outcome (cOR)", out["primary"]),
        ("Cutpoint y >= 1", out["cutpoints"]["y>=1"]),
        ("Cutpoint y >= 2", out["cutpoints"]["y>=2"]),
        ("Cutpoint y >= 3", out["cutpoints"]["y>=3"]),
        ("Unadjusted cOR", out["unadjusted"]),
        (f"Complete-case cOR (n={out['complete_case']['n']})", out["complete_case"]),
    ]
    lines = [
        "# Ordinal model excluding deaths and hospice discharges (post hoc analysis)",
        "",
        "| Analysis | OR or cOR (95% CI) | P |",
        "|---|---:|---:|",
    ]
    for label, result in rows:
        lines.append(
            f"| {label} | {result['or']:.4f} ({result['ci95'][0]:.4f}–{result['ci95'][1]:.4f}) | {result['p']:.4g} |"
        )
    lines.extend(
        [
            f"| Approximate Brant-type joint Wald test (matrices pooled across imputations without a finite degrees-of-freedom correction) | χ²={out['brant']['chi2']:.4f}, df=2 | {out['brant']['p']:.4g} |",
            "",
            "Excluding deaths and hospice discharges conditions on events after exposure. The direction and magnitude of any selection bias are unknown. This descriptive analysis supplements the primary model and cannot establish that the association is independent of mortality.",
            "",
        ]
    )
    (P / "results/06_posthoc_survivors_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.time()

    full = prep(pd.read_parquet(P / "cache/analysis.parquet"))
    d = full[full.has_functional_outcome.astype(bool)].reset_index(drop=True)
    d["functional_outcome"] = d.functional_outcome.astype(int)

    main_counts = assert_counts(
        d,
        expected_n=1928,
        expected_fever=313,
        levels=[0, 1, 2, 3, 4],
        fever_counts=[61, 44, 78, 24, 106],
        no_fever_counts=[505, 460, 300, 70, 280],
        label="Primary cohort",
    )

    imps_main = impute(d, "functional_outcome")
    main_knots = U.rcs_knots(d.age)
    pipeline_primary, _ = po(imps_main, main_knots, ["fever"], "fever")
    expected_or = 1.4902
    expected_ci = [1.1261, 1.9721]
    log_or_difference = abs(float(pipeline_primary["log_or"]) - math.log(expected_or))
    if log_or_difference > 1e-4:
        raise AssertionError(f"Primary model check failed. The difference in log odds ratios was {log_or_difference:.8g} > 1e-4")
    if round(float(pipeline_primary["or"]), 4) != expected_or:
        raise AssertionError(f"Unexpected primary cOR of {pipeline_primary['or']}")
    observed_ci_rounded = [round(float(x), 4) for x in pipeline_primary["ci95"]]
    if observed_ci_rounded != expected_ci:
        raise AssertionError(f"Primary 95% CI mismatch ({observed_ci_rounded} != {expected_ci})")
    pipeline_check = {
        "expected": {"or": expected_or, "ci95": expected_ci},
        "observed": pipeline_primary,
        "absolute_log_or_difference": log_or_difference,
        "tolerance": 1e-4,
        "assertion": "passed",
    }

    s = d[d.functional_outcome <= 3].reset_index(drop=True)
    survivor_counts = assert_counts(
        s,
        expected_n=1542,
        expected_fever=207,
        levels=[0, 1, 2, 3],
        fever_counts=[61, 44, 78, 24],
        no_fever_counts=[505, 460, 300, 70],
        label="Survivor subset",
    )

    if M != 20 or SEED != 20260925:
        raise AssertionError(f"Unexpected imputation settings (m={M}, seed={SEED})")
    imps_s = impute(s, "functional_outcome")
    if len(imps_s) != 20:
        raise AssertionError(f"Unexpected number of imputations for survivors ({len(imps_s)} != 20)")
    knots_s = U.rcs_knots(s.age)

    primary_fits = [
        fit_ordered_levels(z, "functional_outcome", design(z, knots_s, ["fever"]), [0, 1, 2, 3])
        for z in imps_s
    ]
    primary = U.pool_parameter(primary_fits, "fever")

    brant, cutpoints = brant_three(imps_s, knots_s)

    unadjusted_fit = fit_ordered_levels(
        s,
        "functional_outcome",
        pd.DataFrame({"fever": s.fever.astype(float)}, index=s.index),
        [0, 1, 2, 3],
    )
    unadjusted = single_parameter(unadjusted_fit, "fever")

    cc = s[s[IMP].notna().all(axis=1)].reset_index(drop=True)
    cc_fit = fit_ordered_levels(
        cc,
        "functional_outcome",
        design(cc, knots_s, ["fever"]),
        [0, 1, 2, 3],
    )
    complete_case = single_parameter(cc_fit, "fever") | {
        "n": int(len(cc)),
        "fever": int(cc.fever.sum()),
    }

    out = {
        "settings": {"m": M, "seed": SEED},
        "post_hoc": "Post hoc analysis of survivors discharged without hospice, designed after the primary and cutpoint results were known.",
        "provenance": {
            "files": {
                "scripts/06_posthoc_survivors.py": sha256_file(P / "scripts/06_posthoc_survivors.py"),
                "scripts/02_models.py": sha256_file(P / "scripts/02_models.py"),
                "../shared_utils/scripts/_model_utils.py": sha256_file(
                    P.parent / "shared_utils/scripts/_model_utils.py"
                ),
                "cache/analysis.parquet": sha256_file(P / "cache/analysis.parquet"),
            },
            "software": {
                "python": platform.python_version(),
                "numpy": version("numpy"),
                "pandas": version("pandas"),
                "scipy": version("scipy"),
                "statsmodels": version("statsmodels"),
                "scikit-learn": version("scikit-learn"),
            },
            "run_timestamp": datetime.now(timezone.utc).isoformat(),
        },
        "main_cohort_counts": main_counts,
        "pipeline_check": pipeline_check,
        "survivor_subset_counts": survivor_counts,
        "primary": primary,
        "cutpoints": cutpoints,
        "brant": brant,
        "unadjusted": unadjusted,
        "complete_case": complete_case,
        "runtime_s": float(time.time() - t0),
    }

    U.write_json(P / "results/06_posthoc_survivors.json", out)
    write_report(out)

    print(json.dumps({
        "assertions": {
            "a_main_counts": "passed",
            "b_pipeline_check": "passed",
            "c_survivor_counts": "passed",
            "d_imputation_settings": "passed",
            "e_primary": "passed",
            "f_cutpoints_brant": "passed",
            "g_unadjusted": "passed",
            "h_complete_case": "passed",
        },
        "primary": primary,
        "cutpoints": cutpoints,
        "brant": brant,
        "complete_case": complete_case,
        "runtime_s": out["runtime_s"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
