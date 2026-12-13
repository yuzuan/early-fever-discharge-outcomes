"""Recover admission IDs for the original model tables and measure CT availability in admissions with missing outcomes.

Use the original analysis table, same.csv, extra.csv, WBC imputations and MIMIC-IV admission sources.
Keep the keyed records in cache/revision/round2/ and the aggregate CT results in round2/out/.
From ich_early_fever_function, run python revision/round2/15_link_admissions_and_check_ct.py.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import M, load  # noqa: E402


# Rebuild the original model variables for admissions with valid temperatures within 48 hours. Preserve imputed values.
os.umask(0o077)
project_dir = Path(__file__).resolve().parents[2]
main_table = pd.read_parquet(project_dir / "cache/analysis.parquet")
if len(main_table) != 2224 or not main_table.hadm_id.is_unique:
    raise ValueError("Invalid count or IDs for temperature-eligible admissions")

outcome_available = main_table.has_functional_outcome.eq(1)
ct_available = main_table.first_ct_note_id.notna()
ct_rows = []
for group_name, group_index in [
    ("five_level_outcome_available", outcome_available),
    ("five_level_outcome_missing", ~outcome_available),
]:
    group_n = int(group_index.sum())
    no_ct_n = int((group_index & ~ct_available).sum())
    ct_rows.append({
        "group": group_name,
        "n": group_n,
        "no_qualifying_ct_n": no_ct_n,
        "no_qualifying_ct_pct": 100 * no_ct_n / group_n,
    })

ct_table = pd.DataFrame(ct_rows)
if ct_table.n.tolist() != [1928, 296]:
    raise ValueError("Unexpected group sizes by availability of the five-level outcome")
counts_table = pd.read_csv(project_dir / "revision/out/counts.csv")
if int(counts_table.ctavail.sum()) != int((outcome_available & ct_available).sum()):
    raise ValueError("The CT availability definition differs from the original analysis")


# Match imputed records on fixed, nonimputed fields. Resolve ties using only observed laboratory values.
source_table = main_table.loc[outcome_available].copy()
model_module = load("02_models.py")
prepared_table = model_module.prep(source_table)
prepared_table["log_n_temp_key"] = prepared_table.log_n_temp.round(10)
base_columns = [
    "fever", "functional_outcome", "age", "log_n_temp_key", "in_hospital_mortality",
    "discharge_home", "sex_cat", "disease_type_cat", "gcs_motor_cat", "gcs_intubated_cat",
    "midline_shift_cat", "intraventricular_hemorrhage_cat", "herniation_cat",
    "diabetes_cat", "chronic_anticoagulation_cat", "year_group_cat",
]
lab_columns = ["log_inr_first", "platelets_first", "log_creatinine_first", "log_glucose"]
raw_lab_names = {column: "raw_" + column for column in lab_columns}
candidate_table = prepared_table[["hadm_id", *base_columns, *lab_columns]].rename(columns=raw_lab_names)
if not candidate_table.hadm_id.is_unique:
    raise ValueError("Duplicate admission IDs in the original model variables")


def attach_ids(completed_table_total, original_text_table_total):
    """Identify one admission per record independently in each imputation using fixed variables and observed laboratory values."""
    keyed_tables = []
    if len(completed_table_total) != len(original_text_table_total):
        raise ValueError("Numeric and text versions of the imputed table have different row counts")
    matching_columns = [
        column for column in base_columns
        if column in completed_table_total.columns or column == "log_n_temp_key"
    ]
    if sorted(completed_table_total.mi.unique().tolist()) != list(range(1, 21)):
        raise ValueError("Expected all 20 imputation indices")

    for mi in range(1, 21):
        completed_table = completed_table_total.loc[completed_table_total.mi.eq(mi)].copy()
        completed_table["source_row"] = np.arange(len(completed_table))
        completed_table["log_n_temp_key"] = completed_table.log_n_temp.round(10)
        matched_table = completed_table.merge(
            candidate_table,
            on=matching_columns,
            how="left",
            validate="many_to_many",
        )
        valid_match = matched_table.hadm_id.notna().to_numpy()
        match_counts = [int(valid_match.sum())]

        for column in lab_columns:
            raw_values = matched_table[raw_lab_names[column]]
            completed_values = matched_table[column]
            same_observed_value = np.isclose(raw_values, completed_values, rtol=1e-10, atol=1e-8)
            valid_match &= raw_values.isna().to_numpy() | same_observed_value
            match_counts.append(int(valid_match.sum()))

        matched_table = matched_table.loc[valid_match]
        if len(matched_table) != len(source_table):
            raise ValueError(f"Imputation {mi} yielded match counts {match_counts}, expected {len(source_table)}")
        if not matched_table.source_row.is_unique or not matched_table.hadm_id.is_unique:
            raise ValueError("An imputed record matched multiple admissions")
        if set(matched_table.hadm_id) != set(source_table.hadm_id):
            raise ValueError("Admission IDs differ between the imputed data and the original primary cohort")

        original_text_table = original_text_table_total.loc[original_text_table_total.mi.eq(str(mi))].copy()
        original_text_table["source_row"] = np.arange(len(original_text_table))
        id_table = matched_table[["source_row", "hadm_id"]]
        keyed_table = original_text_table.merge(id_table, on="source_row", validate="one_to_one", sort=False)
        keyed_table = keyed_table[["hadm_id", *original_text_table_total.columns]]
        if len(keyed_table) != len(source_table) or keyed_table.hadm_id.isna().any():
            raise ValueError("Could not align the original numeric strings with the uniquely matched admissions")
        keyed_tables.append(keyed_table)

    result_table_total = pd.concat(keyed_tables, ignore_index=True)
    return result_table_total


same_table_total = pd.read_csv(project_dir / "cache/revision/same.csv")
same_table_total = same_table_total.loc[same_table_total.mi.gt(0)]
same_text_table_total = pd.read_csv(
    project_dir / "cache/revision/same.csv", dtype=str, keep_default_na=False,
)
same_text_table_total = same_text_table_total.loc[same_text_table_total.mi.ne("0")]
keyed_same_table_total = attach_ids(same_table_total, same_text_table_total)

wbc_table_total = pd.read_csv(project_dir / "cache/revision/round2/05_imputations_with_wbc.csv")
wbc_text_table_total = pd.read_csv(
    project_dir / "cache/revision/round2/05_imputations_with_wbc.csv", dtype=str, keep_default_na=False,
)
keyed_wbc_table_total = attach_ids(wbc_table_total, wbc_text_table_total)


# Recover IDs for extra.csv using seven fields including maximum temperature, measurement count, outcome and baseline time.
source_table["n48"] = source_table.n_temp
source_table["death"] = source_table.hospital_expire_flag.eq(1)
source_table["hospice"] = source_table.discharge_location.eq("HOSPICE") & ~source_table.death
source_table["motor"] = source_table.gcs_motor_category.astype(str)
source_table["gcs_h"] = (source_table.gcs_charttime - source_table.t0).dt.total_seconds().div(3600).round(6)
source_table["ct_h"] = (source_table.first_ct_time - source_table.t0).dt.total_seconds().div(3600).round(6)
extra_table = pd.read_csv(project_dir / "cache/revision/extra.csv")
extra_table["gcs_h"] = extra_table.gcs_h.round(6)
extra_table["ct_h"] = extra_table.ct_h.round(6)
extra_columns = ["tmax", "n48", "death", "hospice", "motor", "gcs_h", "ct_h"]
keyed_extra_table = extra_table.merge(
    source_table[["hadm_id", *extra_columns]],
    on=extra_columns,
    how="left",
    validate="one_to_one",
)
if keyed_extra_table.hadm_id.isna().any() or set(keyed_extra_table.hadm_id) != set(source_table.hadm_id):
    raise ValueError("Could not uniquely link every supplementary covariate record")
extra_text_table = pd.read_csv(project_dir / "cache/revision/extra.csv", dtype=str, keep_default_na=False)
extra_text_table["source_row"] = np.arange(len(extra_text_table))
extra_id_table = keyed_extra_table[["hadm_id"]].copy()
extra_id_table["source_row"] = np.arange(len(extra_id_table))
keyed_extra_table = extra_text_table.merge(extra_id_table, on="source_row", validate="one_to_one", sort=False)
keyed_extra_table = keyed_extra_table[["hadm_id", *extra_table.columns]]


# Derive facility status again from the admissions table by admission ID, independently of the original row order.
admissions_table = pd.read_parquet(
    M / "hosp/admissions.parquet",
    columns=["subject_id", "hadm_id", "admission_location"],
)
facility_table = source_table[["subject_id", "hadm_id", "fever"]].merge(
    admissions_table,
    on=["subject_id", "hadm_id"],
    how="left",
    validate="one_to_one",
    indicator="_source_match",
)
if facility_table._source_match.ne("both").any():
    raise ValueError("Missing admission source matches after linking by admission ID")
facility_table = facility_table.drop(columns="_source_match")
facility_table["facility_admission"] = facility_table.admission_location.str.contains(
    r"SKILLED NURSING FACILITY|NURSING HOME", case=False, regex=True, na=False,
)
old_facility_table = pd.read_csv(project_dir / "cache/revision/round2/07_facility_flags.csv")
old_counts_table = old_facility_table.groupby("fever").facility_admission.sum()
new_counts_table = facility_table.groupby("fever").facility_admission.sum()
if not old_counts_table.equals(new_counts_table):
    raise ValueError("Facility counts after linkage differ from the original table")


# Keep keyed records in the restricted cache. Save aggregate CT rates in the output folder and verify them on disk.
cache_dir = project_dir / "cache/revision/round2"
output_dir = project_dir / "revision/round2/out"
output_dir.mkdir(parents=True, exist_ok=True)
output_tables = {
    cache_dir / "15_primary_imputations_by_admission.csv": keyed_same_table_total,
    cache_dir / "15_wbc_imputations_by_admission.csv": keyed_wbc_table_total,
    cache_dir / "15_covariates_by_admission.csv": keyed_extra_table,
    cache_dir / "15_facility_flags_by_admission.csv": facility_table,
    output_dir / "missing_outcome_ct.csv": ct_table,
}
for output_path, result_table in output_tables.items():
    result_table.to_csv(output_path, index=False)
    saved_table = pd.read_csv(output_path)
    if output_path.stat().st_size == 0 or saved_table.shape != result_table.shape:
        raise ValueError("Failed to save admission IDs or CT availability estimates")
    if output_path.parent == cache_dir:
        os.chmod(output_path, 0o600)

print("Primary admissions with IDs", len(source_table), ". All 20 imputed datasets matched uniquely")
print("Group sizes by outcome availability", ct_table.n.tolist(), ", no qualifying CT", ct_table.no_qualifying_ct_n.tolist())
