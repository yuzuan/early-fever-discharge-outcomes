#!/usr/bin/env python3
"""Export the primary cohort before imputation using the original Python chained-equations specification.

Read cache/analysis.parquet and cache/revision/same.csv.
Keep individual records in cache/revision/round2/10_preimputation_data.csv on the secure local system.
From ich_early_fever_function, run python revision/round2/10_export_preimputation_data.py.
"""

import runpy
from pathlib import Path

import pandas as pd


# Repeat the primary model preparation and cohort selection, then verify every value against the original complete cases.
model_namespace = runpy.run_path("scripts/02_models.py")
analysis_table = pd.read_parquet("cache/analysis.parquet")
prepared_table = model_namespace["prep"](analysis_table)
main_table = prepared_table.loc[prepared_table["has_functional_outcome"].astype(bool)].reset_index(drop=True)
main_table["functional_outcome"] = main_table["functional_outcome"].astype(int)

fields = [
    "fever", "functional_outcome", "age", "log_n_temp", "log_inr_first", "platelets_first",
    "log_creatinine_first", "log_glucose", *model_namespace["U"].CATEGORY_LEVELS,
]
dummy_table = pd.DataFrame(model_namespace["cat_dummies"](main_table), index=main_table.index)
export_table_total = pd.concat([main_table.loc[:, fields], dummy_table], axis=1)
complete_table = export_table_total.dropna(subset=model_namespace["IMP"]).reset_index(drop=True)
comparison_table = pd.read_csv("cache/revision/same.csv")
comparison_table = comparison_table.loc[comparison_table["mi"].eq(0), fields].reset_index(drop=True)

assert len(export_table_total) == 1928
assert len(complete_table) == 1810
pd.testing.assert_frame_equal(
    complete_table.loc[:, fields], comparison_table, check_dtype=False, rtol=1e-12, atol=1e-12
)

# Export only model and imputation variables. Read them back to check column types and missing values.
cache_dir = Path("cache/revision/round2")
cache_dir.mkdir(parents=True, exist_ok=True)
export_table_total.to_csv(cache_dir / "10_preimputation_data.csv", index=False)
saved_table = pd.read_csv(cache_dir / "10_preimputation_data.csv")
pd.testing.assert_frame_equal(export_table_total, saved_table, check_dtype=False, rtol=1e-12, atol=1e-12)

print(
    f"Primary sample {len(export_table_total)}, complete cases {len(complete_table)}, "
    f"admissions with missing values {len(export_table_total) - len(complete_table)}"
)
