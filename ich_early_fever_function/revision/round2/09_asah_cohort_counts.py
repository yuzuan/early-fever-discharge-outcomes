"""Count admissions at each step of two code-based definitions of possible aneurysmal subarachnoid hemorrhage (aSAH).

Read MIMIC-IV diagnoses, procedures, admissions, ICU stays, temperatures and discharge summaries.
Save asah_counts.csv and asah_code_list.csv under round2/out/ without individual records or note text.
From ich_early_fever_function, run python revision/round2/09_asah_cohort_counts.py.
"""

import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import M, NOTE, db  # noqa: E402


# The strict definition uses device-specific PCS titles and selected ICD-9 codes. The broader definition also includes PCS codes without a device.
os.umask(0o077)
procedure_codes_table = pd.DataFrame(
    [
        (9, "3951", "clipping", True),
        (9, "3972", "embolization", True),
        (9, "3975", "embolization", True),
        (9, "3976", "embolization", True),
        (10, "03VG0CZ", "clipping", True),
        (10, "03LG0CZ", "clipping", True),
        (10, "03VG3BZ", "embolization", True),
        (10, "03VG3DZ", "embolization", True),
        (10, "03VG3ZZ", "embolization", False),
        (10, "03LG3BZ", "embolization", True),
        (10, "03LG3DZ", "embolization", True),
        (10, "03LG3ZZ", "embolization", False),
    ],
    columns=["icd_version", "icd_code", "method", "strict"],
)
connection = db()
procedure_dictionary_table = connection.sql(
    f"SELECT icd_version, replace(upper(trim(icd_code)), '.', '') AS icd_code, long_title "
    f"FROM '{M}/hosp/d_icd_procedures.parquet'"
).df()
procedure_code_list_table = procedure_codes_table.merge(
    procedure_dictionary_table, on=["icd_version", "icd_code"], how="left", validate="one_to_one",
)
if procedure_code_list_table.long_title.isna().any():
    raise ValueError("Missing ICD dictionary titles for prespecified procedures")
for code_row in procedure_code_list_table.itertuples():
    title = code_row.long_title.lower()
    if code_row.icd_version != 10:
        continue
    has_device = "device" in title
    if has_device != code_row.strict:
        raise ValueError("The PCS device classification differs from the dictionary title")

# Require ICD-9 code 430 or ICD-10 code I60 or its subcodes and a qualifying procedure during the same admission.
diagnosis_code_list_table = connection.sql(
    f"SELECT icd_version, replace(upper(trim(icd_code)), '.', '') AS icd_code, long_title "
    f"FROM '{M}/hosp/d_icd_diagnoses.parquet' "
    "WHERE (icd_version = 9 AND replace(upper(trim(icd_code)), '.', '') = '430') "
    "OR (icd_version = 10 AND starts_with(replace(upper(trim(icd_code)), '.', ''), 'I60'))"
).df()
if diagnosis_code_list_table.empty or diagnosis_code_list_table.icd_version.nunique() != 2:
    raise ValueError("Incomplete dictionary for nontraumatic subarachnoid hemorrhage diagnoses")

diagnosis_code_list_table["role"] = "diagnosis"
diagnosis_code_list_table["method"] = "nontraumatic_sah"
diagnosis_code_list_table["strict"] = True
procedure_code_list_table["role"] = "procedure"
code_list_table_total = pd.concat(
    [diagnosis_code_list_table, procedure_code_list_table], ignore_index=True,
)
code_list_table_total = code_list_table_total[
    ["role", "method", "icd_version", "icd_code", "long_title", "strict"]
].sort_values(["role", "method", "icd_version", "icd_code"])

admissions_table = pd.read_parquet(
    M / "hosp/admissions.parquet",
    columns=[
        "subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "edregtime",
        "hospital_expire_flag", "discharge_location",
    ],
)
icu_table = pd.read_parquet(
    M / "icu/icustays.parquet", columns=["subject_id", "hadm_id", "stay_id", "intime"],
)


def count_version(version_name, allowed_codes_table):
    """Apply one procedure definition to the original selection steps and return aggregate counts only."""
    procedure_name = "selected_procedure_" + version_name
    connection.register(procedure_name, allowed_codes_table[["icd_version", "icd_code"]])
    coded_table = connection.sql(
        f"WITH diagnosis AS ("
        f"SELECT DISTINCT subject_id, hadm_id FROM '{M}/hosp/diagnoses_icd.parquet' "
        "WHERE (icd_version = 9 AND replace(upper(trim(icd_code)), '.', '') = '430') "
        "OR (icd_version = 10 AND starts_with(replace(upper(trim(icd_code)), '.', ''), 'I60'))), "
        "procedure AS ("
        f"SELECT DISTINCT p.subject_id, p.hadm_id FROM '{M}/hosp/procedures_icd.parquet' p "
        f"JOIN {procedure_name} c ON c.icd_version = p.icd_version "
        "AND c.icd_code = replace(upper(trim(p.icd_code)), '.', '')) "
        "SELECT d.subject_id, d.hadm_id FROM diagnosis d "
        "JOIN procedure p ON p.subject_id = d.subject_id AND p.hadm_id = d.hadm_id"
    ).df()
    if coded_table.empty or not coded_table.hadm_id.is_unique:
        raise ValueError("The aSAH code linkage returned no admissions or duplicate admissions")

    coded_icu_table = icu_table.loc[icu_table.hadm_id.isin(coded_table.hadm_id)]
    cohort_table = coded_table.merge(
        admissions_table, on=["subject_id", "hadm_id"], how="inner", validate="one_to_one",
    )
    cohort_table = cohort_table.merge(
        coded_icu_table, on=["subject_id", "hadm_id"], how="inner", validate="one_to_many",
    )
    cohort_table = cohort_table.sort_values(["subject_id", "admittime", "hadm_id", "intime", "stay_id"])
    cohort_table = cohort_table.drop_duplicates("subject_id", keep="first").copy()
    if cohort_table.empty or not cohort_table.subject_id.is_unique:
        raise ValueError("Could not identify the first eligible ICU stay")

    cohort_table["t0"] = cohort_table[["edregtime", "admittime"]].min(axis=1)
    landmark_time = cohort_table.t0 + pd.Timedelta(hours=48)
    landmark_index = (
        (cohort_table.deathtime.isna() | cohort_table.deathtime.gt(landmark_time))
        & cohort_table.dischtime.gt(landmark_time)
    )
    landmark_table = cohort_table.loc[landmark_index].copy()

    # Use readings 0-48 hours after arrival. Convert item 223761 from Fahrenheit, keep 223762 in Celsius and retain 32-43 degrees Celsius.
    landmark_name = "landmark_" + version_name
    connection.register(landmark_name, landmark_table[["hadm_id", "t0"]])
    temperature_table = connection.sql(
        f"WITH readings AS ("
        f"SELECT l.hadm_id, CASE WHEN c.itemid = 223761 THEN (c.valuenum - 32) * 5 / 9 "
        f"ELSE c.valuenum END AS temperature_c "
        f"FROM {landmark_name} l JOIN '{M}/icu/chartevents.parquet' c USING (hadm_id) "
        "WHERE c.itemid IN (223761, 223762) "
        "AND c.charttime BETWEEN l.t0 AND l.t0 + INTERVAL 48 HOUR) "
        "SELECT hadm_id, max(temperature_c) AS tmax FROM readings "
        "WHERE temperature_c BETWEEN 32 AND 43 GROUP BY hadm_id"
    ).df()
    temperature_cohort_table = landmark_table.merge(
        temperature_table, on="hadm_id", how="inner", validate="one_to_one",
    )
    temperature_cohort_table["fever"] = temperature_cohort_table.tmax.ge(38.3)

    # Derive mobility in SQL. Return only admission IDs and categories without displaying or saving note text.
    temperature_name = "temperature_cohort_" + version_name
    connection.register(temperature_name, temperature_cohort_table[["subject_id", "hadm_id"]])
    activity_table = connection.sql(
        "WITH notes AS ("
        "SELECT c.subject_id, c.hadm_id, "
        "string_agg(coalesce(cast(n.text AS VARCHAR), ''), '\n' "
        "ORDER BY n.charttime, n.note_seq, n.note_id) AS raw_text "
        f"FROM {temperature_name} c LEFT JOIN read_csv_auto('{NOTE}/discharge.csv.gz') n "
        "ON n.subject_id = c.subject_id AND n.hadm_id = c.hadm_id "
        "GROUP BY c.subject_id, c.hadm_id), "
        "flat AS (SELECT subject_id, hadm_id, "
        "regexp_replace(coalesce(raw_text, ''), '\\s+', ' ', 'g') AS flat_text FROM notes) "
        "SELECT subject_id, hadm_id, CASE "
        "WHEN regexp_matches(flat_text, '(?i)Activity Status:\\s*Ambulatory - Independent') THEN 0 "
        "WHEN regexp_matches(flat_text, '(?i)Activity Status:\\s*Ambulatory - requires assistance') THEN 1 "
        "WHEN regexp_matches(flat_text, '(?i)Activity Status:\\s*Out of Bed with assistance') THEN 2 "
        "WHEN regexp_matches(flat_text, '(?i)Activity Status:\\s*Bedbound') THEN 3 "
        "ELSE NULL END AS activity_grade FROM flat"
    ).df()
    if len(activity_table) != len(temperature_cohort_table):
        raise ValueError("Mobility extraction missed temperature-eligible admissions")

    outcome_table = temperature_cohort_table.merge(
        activity_table, on=["subject_id", "hadm_id"], how="left", validate="one_to_one",
    )
    outcome_table["functional_outcome"] = outcome_table.activity_grade
    death_or_hospice = outcome_table.hospital_expire_flag.eq(1) | outcome_table.discharge_location.eq("HOSPICE")
    outcome_table.loc[death_or_hospice, "functional_outcome"] = 4
    final_table = outcome_table.loc[outcome_table.functional_outcome.notna()]

    counts_table = pd.DataFrame(
        [
            ("diagnosis_and_procedure_same_admission", len(coded_table), coded_table.subject_id.nunique(), pd.NA),
            ("first_qualifying_icu_admission", pd.NA, len(cohort_table), pd.NA),
            ("alive_in_hospital_at_48h", pd.NA, len(landmark_table), pd.NA),
            ("valid_temperature_within_48h", pd.NA, len(temperature_cohort_table), pd.NA),
            ("five_level_outcome_available", pd.NA, len(final_table), int(final_table.fever.sum())),
        ],
        columns=["stage", "admissions_n", "patients_n", "fever_n"],
    )
    counts_table.insert(0, "definition", version_name)
    if not counts_table.patients_n.is_monotonic_decreasing:
        raise ValueError("Counts increased between successive aSAH selection steps")

    return counts_table


strict_table = count_version("strict", procedure_codes_table.loc[procedure_codes_table.strict])
loose_table = count_version("loose", procedure_codes_table)
asah_counts_table_total = pd.concat([strict_table, loose_table], ignore_index=True)
output_dir = Path("revision/round2/out")
output_dir.mkdir(parents=True, exist_ok=True)
output_tables = {"asah_counts.csv": asah_counts_table_total, "asah_code_list.csv": code_list_table_total}
for filename, result_table in output_tables.items():
    output_path = output_dir / filename
    result_table.to_csv(output_path, index=False)
    saved_table = pd.read_csv(output_path)
    if output_path.stat().st_size == 0 or saved_table.shape != result_table.shape:
        raise ValueError("Failed to save the aSAH summary or code list")

print("Initial admissions under the strict definition", strict_table.admissions_n.iloc[0], ", patients", strict_table.patients_n.iloc[0])
print("Patients with outcomes under the strict definition", strict_table.patients_n.iloc[-1], ", with fever", strict_table.fever_n.iloc[-1])
print("Initial admissions under the broader definition", loose_table.admissions_n.iloc[0], ", patients", loose_table.patients_n.iloc[0])
print("Patients with outcomes under the broader definition", loose_table.patients_n.iloc[-1], ", with fever", loose_table.fever_n.iloc[-1])
