"""Summarize infection codes by fever status, clinical course at motor score 6 and missing severity measures in ICH alone.

Read analysis.parquet, extra.csv, dx.parquet, source procedure records and ICD dictionaries.
Save infection_codes.csv, infection_code_list.csv, motor6_course.csv,
procedure_code_list.csv and ich_dropped.csv under round2/out/.
From ich_early_fever_function, run python revision/round2/04_infection_codes_and_hospital_course.py.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import C, M, db, get_main  # noqa: E402


# Verify fever and diagnosis order before pairing the original extra.csv with the primary cohort row by row.
_, cohort_table = get_main()
extra_table = pd.read_csv(C / "extra.csv")
diagnosis_table = pd.read_parquet(C / "dx.parquet")
if len(cohort_table) != len(extra_table):
    raise ValueError("Primary cohort size differs from the supplementary covariate table")
if not np.array_equal(cohort_table["fever"].astype(bool), extra_table["tmax"].ge(38.3)):
    raise ValueError("Fever indicators do not follow the original row order")
if not np.array_equal(cohort_table["disease_type"].eq("spontaneous"), extra_table["ich"].astype(bool)):
    raise ValueError("Diagnostic groups do not follow the original row order")


# Use diagnoses from the whole admission for descriptive counts only. Exclude these codes from the adjustment models.
# Include ventilator-associated and postoperative aspiration pneumonia. Exclude 5070/J690 because aspiration pneumonitis alone need not indicate infection.
# Urinary tract infections include acute pyelonephritis, acute cystitis and unspecified urinary tract infection.
# Sepsis codes include septicemia and supplementary codes for severe sepsis and septic shock.
infection_rules_table = pd.DataFrame(
    [
        ("pneumonia", 9, r"^(48[0-6]|4870|9973[12])"),
        ("pneumonia", 10, r"^(J1[01]0|J1[2-8]|J95851|A0222|J851)"),
        ("urinary_tract_infection", 9, r"^(5901|5950|5990)"),
        ("urinary_tract_infection", 10, r"^(N10|N300|N390)"),
        ("sepsis", 9, r"^(038|9959[12]|78552)"),
        ("sepsis", 10, r"^(A4[01]|R652[01])"),
    ],
    columns=["category", "icd_version", "pattern"],
)
infection_matches = []
for category, icd_version, pattern in infection_rules_table.itertuples(index=False, name=None):
    matched_table = diagnosis_table.loc[
        diagnosis_table["ver"].eq(icd_version) & diagnosis_table["dx"].str.match(pattern),
        ["hadm_id", "ver", "dx"],
    ].copy()
    matched_table["category"] = category
    infection_matches.append(matched_table)

infection_diagnosis_table_total = pd.concat(infection_matches, ignore_index=True)
infection_diagnosis_table_total = infection_diagnosis_table_total.drop_duplicates()
connection = db()
diagnosis_dictionary_query = connection.sql(
    f"SELECT icd_version, replace(upper(trim(icd_code)), '.', '') AS icd_code, long_title "
    f"FROM '{M}/hosp/d_icd_diagnoses.parquet'"
)
diagnosis_dictionary_table = diagnosis_dictionary_query.df()
infection_code_table = infection_diagnosis_table_total[["category", "ver", "dx"]].drop_duplicates()
infection_code_table = infection_code_table.rename(columns={"ver": "icd_version", "dx": "icd_code"})
infection_code_table = infection_code_table.merge(
    diagnosis_dictionary_table, on=["icd_version", "icd_code"], how="left", validate="many_to_one"
)
infection_code_table = infection_code_table.merge(
    infection_rules_table, on=["category", "icd_version"], how="left", validate="many_to_one"
)
if infection_code_table["long_title"].isna().any():
    raise ValueError("Missing ICD descriptions for infection codes")
infection_code_table["source"] = "MIMIC-IV hosp/d_icd_diagnoses.parquet"
infection_code_table = infection_code_table.sort_values(["category", "icd_version", "icd_code"])


# Count admissions once per infection category and fever group even when several codes apply.
infection_rows = []
for category in infection_rules_table["category"].drop_duplicates():
    diagnosed_admissions = set(infection_diagnosis_table_total.loc[
        infection_diagnosis_table_total["category"].eq(category), "hadm_id"
    ])
    for fever in (0, 1):
        group_table = cohort_table.loc[cohort_table["fever"].eq(fever)]
        count = int(group_table["hadm_id"].isin(diagnosed_admissions).sum())
        infection_rows.append({
            "category": category,
            "fever": fever,
            "group_n": len(group_table),
            "diagnosis_n": count,
            "percent": 100 * count / len(group_table),
        })

infection_codes_table = pd.DataFrame(infection_rows)


# Follow pure_motor_6 by excluding dual diagnoses. Identify the first intubation from ICU procedure item 224385 alone.
motor_index = extra_table["motor"].astype(str).eq("6") & ~extra_table["both"].astype(bool)
motor_table = cohort_table.loc[motor_index, [
    "hadm_id", "t0", "dischtime", "fever", "gcs_intubated", "pos_culture"
]].copy()
motor_table["first_f"] = extra_table.loc[motor_index, "first_f"].to_numpy()
motor_table["first_fever_date"] = (
    motor_table["t0"] + pd.to_timedelta(motor_table["first_f"], unit="h")
).dt.date
connection.register("motor", motor_table[["hadm_id", "t0", "dischtime"]])
intubation_query = connection.sql(
    f"SELECT m.hadm_id, min(p.starttime) AS first_recorded_intubation "
    f"FROM motor m JOIN '{M}/icu/procedureevents.parquet' p USING (hadm_id) "
    "WHERE p.itemid = 224385 AND coalesce(p.statusdescription, '') <> 'Rewritten' "
    "AND p.starttime >= m.t0 AND p.starttime < m.dischtime GROUP BY m.hadm_id"
)
intubation_table = intubation_query.df()
motor_table = motor_table.merge(intubation_table, on="hadm_id", how="left", validate="one_to_one")
motor_table["first_intubation_hours"] = (
    motor_table["first_recorded_intubation"] - motor_table["t0"]
).dt.total_seconds() / 3600


# Retain the original neurosurgical code families except spinal drainage, shunting and lesion excision without craniotomy.
# ICD chartdate gives only the date. Classify the first procedure as before, on or after the date of fever onset.
procedure_query = connection.sql(
    f"SELECT p.hadm_id, p.chartdate, p.icd_version, "
    "replace(upper(trim(p.icd_code)), '.', '') AS icd_code, d.long_title "
    f"FROM motor m JOIN '{M}/hosp/procedures_icd.parquet' p USING (hadm_id) "
    f"LEFT JOIN '{M}/hosp/d_icd_procedures.parquet' d "
    "ON d.icd_code = p.icd_code AND d.icd_version = p.icd_version "
    "WHERE p.chartdate >= cast(m.t0 AS date) AND p.chartdate <= cast(m.dischtime AS date) "
    "AND ((p.icd_version = 9 AND "
    "regexp_matches(replace(upper(trim(p.icd_code)), '.', ''), '^(012[45]|013[19]|0221)')) "
    "OR (p.icd_version = 10 AND "
    "regexp_matches(replace(upper(trim(p.icd_code)), '.', ''), '^(009[023467C]|00C[02345C]|0NB00)')))"
)
procedure_table = procedure_query.df()
if procedure_table["long_title"].isna().any():
    raise ValueError("Missing ICD descriptions for neurosurgical procedures")
procedure_table["category"] = "intracranial_drainage_or_extirpation"
procedure_table.loc[procedure_table["icd_code"].isin(["0131", "0139"]), "category"] = "intracranial_incision"
procedure_table.loc[procedure_table["icd_code"].isin(["0124", "0125", "0NB00ZZ"]), "category"] = "craniotomy"
procedure_table.loc[procedure_table["icd_code"].isin(["0221", "009600Z", "009630Z"]), "category"] = "evd"
procedure_code_table = procedure_table[["icd_version", "icd_code", "long_title", "category"]].drop_duplicates()
procedure_code_table["source"] = "MIMIC-IV hosp/d_icd_procedures.parquet"
procedure_code_table = procedure_code_table.sort_values(["icd_version", "icd_code"])
first_procedure_table = procedure_table.groupby("hadm_id", as_index=False)["chartdate"].min()
first_procedure_table = first_procedure_table.rename(columns={"chartdate": "first_procedure_date"})
motor_table = motor_table.merge(first_procedure_table, on="hadm_id", how="left", validate="one_to_one")
motor_table["first_procedure_date"] = pd.to_datetime(motor_table["first_procedure_date"]).dt.date
motor_table["pneumonia_code"] = motor_table["hadm_id"].isin(
    infection_diagnosis_table_total.loc[
        infection_diagnosis_table_total["category"].eq("pneumonia"), "hadm_id"
    ]
)


# Use each fever group as the denominator. For timing, restrict the denominator to admissions with fever and a coded procedure.
motor_rows = []
for fever in (0, 1):
    group_table = motor_table.loc[motor_table["fever"].eq(fever)].copy()
    late_intubation = group_table["first_intubation_hours"].gt(48)
    not_intubated_at_first_gcs = group_table["gcs_intubated"].eq(0)
    metric_flags = {
        "intubated_at_first_gcs": group_table["gcs_intubated"].eq(1),
        "intubation_recorded": group_table["first_recorded_intubation"].notna(),
        "late_first_recorded_intubation": late_intubation,
        "late_recorded_not_intubated_at_first_gcs": late_intubation & not_intubated_at_first_gcs,
        "intracranial_procedure_code": group_table["first_procedure_date"].notna(),
        "positive_culture_early_window": group_table["pos_culture"].eq(1),
        "pneumonia_diagnosis_whole_admission": group_table["pneumonia_code"],
    }
    for metric, flag in metric_flags.items():
        count = int(flag.sum())
        motor_rows.append({
            "fever": fever,
            "metric": metric,
            "group_n": len(group_table),
            "denominator": len(group_table),
            "n": count,
            "percent": 100 * count / len(group_table),
        })

    if fever == 0:
        continue

    operation_table = group_table.loc[group_table["first_procedure_date"].notna()]
    timing_flags = {
        "first_procedure_before_fever_date": (
            operation_table["first_procedure_date"] < operation_table["first_fever_date"]
        ),
        "first_procedure_same_fever_date": (
            operation_table["first_procedure_date"] == operation_table["first_fever_date"]
        ),
        "first_procedure_after_fever_date": (
            operation_table["first_procedure_date"] > operation_table["first_fever_date"]
        ),
    }
    for metric, flag in timing_flags.items():
        count = int(flag.sum())
        motor_rows.append({
            "fever": fever,
            "metric": metric,
            "group_n": len(group_table),
            "denominator": len(operation_table),
            "n": count,
            "percent": 100 * count / len(operation_table) if len(operation_table) else np.nan,
        })

motor_course_table = pd.DataFrame(motor_rows)


# For ICH alone, require early pupil, blood pressure, oxygenation and motor data. Report each reason for exclusion.
ich_index = extra_table["ich"].astype(bool)
included_index = ich_index & extra_table["sev"].astype(bool) & extra_table["motor"].astype(str).ne("missing")
ich_table = cohort_table.loc[ich_index, [
    "age", "gcs_motor_category", "gcs_intubated", "fever", "functional_outcome"
]].copy()
ich_extra_table = extra_table.loc[ich_index, ["pupil", "bp", "o2", "motor"]].copy()
ich_table["group"] = np.where(included_index.loc[ich_index], "included", "dropped")
ich_table["missing_pupil"] = ich_extra_table["pupil"].isna()
ich_table["missing_bp"] = ich_extra_table["bp"].isna()
ich_table["missing_o2"] = ich_extra_table["o2"].isna()
ich_table["missing_motor"] = ich_extra_table["motor"].astype(str).eq("missing")
ich_rows = []
for group, group_table in ich_table.groupby("group"):
    age_quartiles = group_table["age"].quantile([0.25, 0.5, 0.75])
    ich_rows.append({
        "group": group, "group_n": len(group_table), "metric": "age_years",
        "n": int(group_table["age"].notna().sum()), "denominator": len(group_table),
        "percent": np.nan, "median": age_quartiles.loc[0.5],
        "q1": age_quartiles.loc[0.25], "q3": age_quartiles.loc[0.75],
    })
    metric_flags = {
        "motor_6": group_table["gcs_motor_category"].eq("6"),
        "motor_4_5": group_table["gcs_motor_category"].eq("4-5"),
        "motor_1_3": group_table["gcs_motor_category"].eq("1-3"),
        "motor_missing": group_table["gcs_motor_category"].eq("missing"),
        "intubated_at_first_gcs": group_table["gcs_intubated"].eq(1),
        "fever": group_table["fever"].eq(1),
        "missing_pupil": group_table["missing_pupil"],
        "missing_bp": group_table["missing_bp"],
        "missing_o2": group_table["missing_o2"],
        "missing_motor": group_table["missing_motor"],
    }
    for outcome_level in range(5):
        metric_flags[f"outcome_{outcome_level}"] = group_table["functional_outcome"].eq(outcome_level)

    for metric, flag in metric_flags.items():
        count = int(flag.sum())
        ich_rows.append({
            "group": group, "group_n": len(group_table), "metric": metric,
            "n": count, "denominator": len(group_table), "percent": 100 * count / len(group_table),
            "median": np.nan, "q1": np.nan, "q3": np.nan,
        })


# Reasons can overlap. Also count mutually exclusive combinations and verify their sum against all exclusions.
dropped_table = ich_table.loc[ich_table["group"].eq("dropped")].copy()
reason_columns = ["missing_pupil", "missing_bp", "missing_o2", "missing_motor"]
reason_table = dropped_table.groupby(reason_columns, dropna=False).size().reset_index(name="n")
if reason_table["n"].sum() != len(dropped_table):
    raise ValueError("Missing severity data do not account for all ICH exclusions")
for reason in reason_table.itertuples(index=False):
    reason_name = (
        f"reason_pupil_{int(reason.missing_pupil)}_bp_{int(reason.missing_bp)}_"
        f"o2_{int(reason.missing_o2)}_motor_{int(reason.missing_motor)}"
    )
    ich_rows.append({
        "group": "dropped", "group_n": len(dropped_table), "metric": reason_name,
        "n": int(reason.n), "denominator": len(dropped_table),
        "percent": 100 * reason.n / len(dropped_table), "median": np.nan, "q1": np.nan, "q3": np.nan,
    })

ich_dropped_table = pd.DataFrame(ich_rows)


# Save only aggregate counts and code lists without patient information. Check each file by reading it back.
output_dir = Path("revision/round2/out")
output_dir.mkdir(parents=True, exist_ok=True)
output_tables = {
    "infection_codes.csv": infection_codes_table,
    "infection_code_list.csv": infection_code_table,
    "motor6_course.csv": motor_course_table,
    "procedure_code_list.csv": procedure_code_table,
    "ich_dropped.csv": ich_dropped_table,
}
for filename, result_table in output_tables.items():
    output_path = output_dir / filename
    result_table.to_csv(output_path, index=False)
    saved_table = pd.read_csv(output_path)
    if output_path.stat().st_size == 0 or saved_table.shape != result_table.shape:
        raise ValueError(f"Unexpected dimensions in saved summary {filename}")

print(f"Primary cohort {len(cohort_table)}, motor score 6 {len(motor_table)}, ICH alone {len(ich_table)}")
print(f"Extended ICH analysis {int(included_index.sum())}, excluded {len(dropped_table)}")
print(f"Infection codes {len(infection_code_table)}, neurosurgical procedure codes {len(procedure_code_table)}")
