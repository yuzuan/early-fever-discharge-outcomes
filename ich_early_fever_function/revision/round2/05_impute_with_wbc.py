"""Extract the first admission white blood cell count and repeat imputation with WBC and the original four laboratory variables.

Use analysis.parquet, MIMIC-IV labevents.parquet and the variable definitions in 02_models.py.
Write 05_first_wbc.csv and 05_imputations_with_wbc.csv under cache/revision/round2/.
From ich_early_fever_function, run python revision/round2/05_impute_with_wbc.py.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import C, M, db, get_main, load  # noqa: E402


# Follow the platelet rule. Take the first nonmissing result within 24 hours of arrival, ordered by time and labevent_id.
# Match by patient and time because emergency department results often lack hadm_id.
# Items 51300 and 51301 in d_labitems are blood WBC counts in K/uL. Exclude urine measurements.
_, cohort_table = get_main()
connection = db()
connection.register("cohort", cohort_table[["subject_id", "hadm_id", "t0"]])
first_wbc_query = connection.sql(
    f"WITH ranked AS (SELECT c.hadm_id, l.valuenum AS wbc_first, "
    "row_number() OVER (PARTITION BY c.hadm_id ORDER BY l.charttime, l.labevent_id) AS position "
    f"FROM cohort c JOIN '{M}/hosp/labevents.parquet' l "
    "ON l.subject_id = c.subject_id "
    "WHERE l.itemid IN (51300, 51301) AND l.charttime >= c.t0 "
    "AND l.charttime < c.t0 + INTERVAL '24 hours' AND l.valuenum IS NOT NULL) "
    "SELECT hadm_id, wbc_first FROM ranked WHERE position = 1"
)
first_wbc_table = first_wbc_query.df()
cohort_table = cohort_table.merge(first_wbc_table, on="hadm_id", how="left", validate="one_to_one", sort=False)
if not cohort_table["wbc_first"].dropna().gt(0).all():
    raise ValueError("Cannot log-transform a nonpositive first WBC count")


# Log-transform right-skewed WBC counts as for INR, creatinine and glucose.
cohort_table["log_wbc_first"] = np.log(cohort_table["wbc_first"])
model_module = load("02_models.py")
analysis_table = model_module.prep(cohort_table)
analysis_table["functional_outcome"] = analysis_table["functional_outcome"].astype(int)
if len(analysis_table) != len(cohort_table):
    raise ValueError("Variable preparation changed the size of the primary cohort")


# The original chained equations use four laboratory variables, age, fever, five-level outcome, monitoring count and all categorical indicators.
# Add only log WBC. Retain BayesianRidge, posterior sampling, 20 iterations and the original imputation seeds.
impute_columns = [*model_module.IMP, "log_wbc_first"]
predictor_table = pd.DataFrame(
    {
        "age": analysis_table["age"].astype(float),
        "exposure": analysis_table["fever"].astype(float),
        "outcome": analysis_table["functional_outcome"].astype(float),
        "log_n_temp": analysis_table["log_n_temp"].astype(float),
        **model_module.cat_dummies(analysis_table),
    },
    index=analysis_table.index,
)
imputation_input_table_total = pd.concat([analysis_table[impute_columns].astype(float), predictor_table], axis=1)
input_values = imputation_input_table_total.to_numpy(float)
column_center = np.nanmean(input_values, axis=0)
column_scale = np.nanstd(input_values, axis=0)
column_scale[~np.isfinite(column_scale) | (column_scale < 1e-12)] = 1.0
minimum_values = np.full(imputation_input_table_total.shape[1], -np.inf)
platelet_position = imputation_input_table_total.columns.get_loc("platelets_first")
minimum_values[platelet_position] = (0 - column_center[platelet_position]) / column_scale[platelet_position]


# Use independent seeds of 20260925 + i as in 02_models.py. Keep individual imputed data in the restricted cache.
completed_tables = []
output_columns = [
    "fever", "functional_outcome", "age", "log_n_temp",
    *impute_columns, *model_module.U.CATEGORY_LEVELS,
]
for i in range(20):
    imputer = IterativeImputer(
        estimator=BayesianRidge(),
        max_iter=20,
        tol=1e-3,
        sample_posterior=True,
        random_state=20260925 + i,
        initial_strategy="median",
        skip_complete=True,
        min_value=minimum_values,
    )
    completed_values = imputer.fit_transform((input_values - column_center) / column_scale)
    completed_values = completed_values * column_scale + column_center
    completed_lab_table = pd.DataFrame(
        completed_values, columns=imputation_input_table_total.columns, index=analysis_table.index
    )
    completed_table = analysis_table[output_columns].copy()
    completed_table[impute_columns] = completed_lab_table[impute_columns]
    completed_table["mi"] = i + 1
    if completed_table[impute_columns].isna().any().any():
        raise ValueError("Laboratory values remain missing after imputation")
    completed_tables.append(completed_table)

imputation_table_total = pd.concat(completed_tables, ignore_index=True)
raw_wbc_table = cohort_table[["hadm_id", "wbc_first"]].copy()
cache_dir = C / "round2"
cache_dir.mkdir(parents=True, exist_ok=True)
raw_wbc_table.to_csv(cache_dir / "05_first_wbc.csv", index=False)
imputation_table_total.to_csv(cache_dir / "05_imputations_with_wbc.csv", index=False)
saved_raw_table = pd.read_csv(cache_dir / "05_first_wbc.csv")
saved_imputation_table = pd.read_csv(cache_dir / "05_imputations_with_wbc.csv")
if saved_raw_table.shape != raw_wbc_table.shape:
    raise ValueError("Unexpected dimensions in the first WBC cache")
if saved_imputation_table.shape != imputation_table_total.shape:
    raise ValueError("Unexpected dimensions in the imputation cache")
if sorted(saved_imputation_table["mi"].unique()) != list(range(1, 21)):
    raise ValueError("Incomplete set of imputation indices")

print(f"Primary cohort {len(cohort_table)}, WBC available {int(cohort_table['wbc_first'].notna().sum())}")
print(f"Imputations {saved_imputation_table['mi'].nunique()}. Both cache checks passed")
