"""Summarize admission from nursing facilities, discharge destination and one-year mortality across four mobility levels.

Use the original primary cohort and the prepared MIMIC-IV admissions and patients tables.
Store the restricted flags in cache/revision/round2/07_facility_flags.csv.
Write aggregate comparisons to revision/round2/out/known_groups.csv.
From ich_early_fever_function, run python revision/round2/07_facility_and_known_groups.py.
"""

import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import M, get_main  # noqa: E402


# Retain the original admission order for alignment with all 20 imputed datasets.
os.umask(0o077)
_, cohort_table = get_main()
if not cohort_table.hadm_id.is_unique or len(cohort_table) != 1928:
    raise ValueError("Admission IDs or sample size differ from the original primary cohort")

admissions_table = pd.read_parquet(
    M / "hosp/admissions.parquet",
    columns=["subject_id", "hadm_id", "dischtime", "admission_location"],
)
if not admissions_table.hadm_id.is_unique:
    raise ValueError("Duplicate admission IDs in the admissions table")

cohort_table = cohort_table.merge(
    admissions_table[["hadm_id", "admission_location"]],
    on="hadm_id", how="left", sort=False, validate="one_to_one",
)
if not cohort_table.hadm_id.isin(admissions_table.hadm_id).all():
    raise ValueError("Some primary cohort admissions have no match in the admissions table")

# Flag only sources explicitly recorded as a skilled nursing facility or nursing home.
cohort_table["facility_admission"] = cohort_table.admission_location.str.contains(
    r"SKILLED NURSING FACILITY|NURSING HOME", case=False, regex=True, na=False,
)
facility_table = cohort_table[["fever", "admission_location", "facility_admission"]].copy()
cache_path = Path("cache/revision/round2/07_facility_flags.csv")
cache_path.parent.mkdir(parents=True, exist_ok=True)
facility_table.to_csv(cache_path, index=False)
os.chmod(cache_path, 0o600)
saved_facility_table = pd.read_csv(cache_path)
if cache_path.stat().st_size == 0 or saved_facility_table.shape != facility_table.shape:
    raise ValueError("Failed to save nursing facility indicators")


# Verify one year of follow-up after each index discharge using the DOD observation limit of 365 days after the last discharge.
last_discharge_table = admissions_table.groupby("subject_id", as_index=False).dischtime.max()
last_discharge_table = last_discharge_table.rename(columns={"dischtime": "last_dischtime"})
cohort_table = cohort_table.merge(
    last_discharge_table, on="subject_id", how="left", sort=False, validate="many_to_one",
)
patients_table = pd.read_parquet(M / "hosp/patients.parquet", columns=["subject_id", "dod"])
cohort_table = cohort_table.merge(
    patients_table, on="subject_id", how="left", sort=False, validate="many_to_one",
)
if len(cohort_table) != len(facility_table):
    raise ValueError("The mortality linkage changed the size of the primary cohort")

cohort_table["discharge_date"] = pd.to_datetime(cohort_table.dischtime).dt.normalize()
cohort_table["last_discharge_date"] = pd.to_datetime(cohort_table.last_dischtime).dt.normalize()
cohort_table["dod_date"] = pd.to_datetime(cohort_table.dod).dt.normalize()
cohort_table["followup_days"] = (cohort_table.last_discharge_date - cohort_table.discharge_date).dt.days + 365
if cohort_table.followup_days.isna().any() or cohort_table.followup_days.lt(365).any():
    raise ValueError("An index admission lacks a full year of observable follow-up")

# DOD gives only the date. Exclude same-day deaths and destinations coded DIED from the live-discharge mortality denominator.
cohort_table["dod_same_day"] = cohort_table.dod_date.eq(cohort_table.discharge_date)
cohort_table["dod_before_discharge"] = cohort_table.dod_date.lt(cohort_table.discharge_date)
cohort_table["death_assessable"] = ~(
    cohort_table.dod_same_day
    | cohort_table.dod_before_discharge
    | cohort_table.discharge_location.eq("DIED")
)
cohort_table["death_1y"] = (
    cohort_table.dod_date.gt(cohort_table.discharge_date)
    & cohort_table.dod_date.le(cohort_table.discharge_date + pd.Timedelta(days=365))
)


# Use five mutually exclusive discharge destinations. Include unknowns in other and also report their count separately.
discharge_location = cohort_table.discharge_location.fillna("")
cohort_table["destination_home"] = discharge_location.eq("HOME")
cohort_table["destination_home_health"] = discharge_location.eq("HOME HEALTH CARE")
cohort_table["destination_rehab"] = discharge_location.str.contains("REHAB", case=False)
cohort_table["destination_nursing"] = discharge_location.str.contains(
    r"SKILLED NURSING FACILITY|NURSING HOME", case=False, regex=True,
)
destination_columns = [
    "destination_home", "destination_home_health", "destination_rehab", "destination_nursing",
]
if cohort_table[destination_columns].sum(axis=1).gt(1).any():
    raise ValueError("Discharge destination categories overlap")
cohort_table["destination_other"] = ~cohort_table[destination_columns].any(axis=1)

known_group_rows = []
outcome_labels = ["independent", "assisted_walking", "assisted_transfer", "bedbound"]
for outcome_grade, outcome_label in enumerate(outcome_labels):
    group_table = cohort_table.loc[cohort_table.functional_outcome.eq(outcome_grade)]
    assessable_table = group_table.loc[group_table.death_assessable]
    if group_table.empty or assessable_table.empty:
        raise ValueError("Empty mobility group or mortality follow-up denominator")

    group_n = len(group_table)
    known_group_rows.append({
        "outcome_grade": outcome_grade,
        "outcome_label": outcome_label,
        "n": group_n,
        "home_n": int(group_table.destination_home.sum()),
        "home_health_n": int(group_table.destination_home_health.sum()),
        "rehab_n": int(group_table.destination_rehab.sum()),
        "nursing_n": int(group_table.destination_nursing.sum()),
        "other_n": int(group_table.destination_other.sum()),
        "unknown_destination_n": int(group_table.discharge_location.isna().sum()),
        "followup_full_n": int(group_table.followup_days.ge(365).sum()),
        "followup_min_days": int(group_table.followup_days.min()),
        "dod_same_day_n": int(group_table.dod_same_day.sum()),
        "dod_before_discharge_n": int(group_table.dod_before_discharge.sum()),
        "died_disposition_n": int(group_table.discharge_location.eq("DIED").sum()),
        "death_assessable_n": len(assessable_table),
        "death_1y_n": int(assessable_table.death_1y.sum()),
        "death_1y_percent": 100 * assessable_table.death_1y.mean(),
    })

known_groups_table = pd.DataFrame(known_group_rows)
destination_total = known_groups_table[
    ["home_n", "home_health_n", "rehab_n", "nursing_n", "other_n"]
].sum(axis=1)
if not destination_total.eq(known_groups_table.n).all():
    raise ValueError("Discharge destinations do not sum to the mobility group size")

output_path = Path("revision/round2/out/known_groups.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)
known_groups_table.to_csv(output_path, index=False)
saved_known_groups_table = pd.read_csv(output_path)
if output_path.stat().st_size == 0 or saved_known_groups_table.shape != known_groups_table.shape:
    raise ValueError("Failed to save the known-groups summary")

print("Admission sources and counts in the primary cohort")
print(cohort_table.admission_location.value_counts(dropna=False).to_string())
print("Discharge destinations and counts for the four mobility levels")
destination_counts = cohort_table.loc[
    cohort_table.functional_outcome.lt(4), "discharge_location"
].value_counts(dropna=False)
print(destination_counts.to_string())
print("Admissions from nursing facilities", int(cohort_table.facility_admission.sum()))
print("Admissions with a full year of follow-up", int(cohort_table.followup_days.ge(365).sum()))
print("Same-day deaths in the four-level mobility sample", int(known_groups_table.dod_same_day_n.sum()))
