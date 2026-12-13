"""Count distinct temperature measurement times in fixed windows for the primary cohort using the original validity rules.

Read the primary cohort from cache/analysis.parquet and temperatures from cache/revision/char.parquet.
Save the restricted counts in cache/revision/round2/01_temperature_windows.csv for local model fitting.
From ich_early_fever_function, run python revision/round2/01_temperature_windows.py.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd


# Preserve the original order of admissions with observed outcomes in analysis.parquet to align with the 20 imputations in same.csv.
os.umask(0o077)
project_dir = Path(__file__).resolve().parents[2]
cohort_table = pd.read_parquet(
    project_dir / "cache/analysis.parquet",
    columns=["hadm_id", "has_functional_outcome", "n_temp", "tmax", "fever"],
)
cohort_table = cohort_table.loc[cohort_table.has_functional_outcome.eq(1)].copy()

# Follow features.py. Convert Fahrenheit to Celsius and retain readings from 32 to 43 degrees Celsius within 48 hours of arrival.
measurement_table = pd.read_parquet(
    project_dir / "cache/revision/char.parquet",
    columns=["hadm_id", "itemid", "h", "valuenum"],
)
measurement_table = measurement_table.loc[measurement_table.itemid.isin([223761, 223762])].copy()
measurement_table["temperature_c"] = np.where(
    measurement_table.itemid.eq(223761),
    (measurement_table.valuenum - 32) * 5 / 9,
    measurement_table.valuenum,
)
measurement_table = measurement_table.loc[
    measurement_table.temperature_c.between(32, 43) & measurement_table.h.le(48)
].copy()
measurement_table = measurement_table.loc[measurement_table.hadm_id.isin(cohort_table.hadm_id)].copy()

# Check raw counts and maxima against the original cohort. Use the median at each distinct time and count it once per admission.
raw_count = measurement_table.groupby("hadm_id").size().reindex(cohort_table.hadm_id).to_numpy()
raw_max = measurement_table.groupby("hadm_id").temperature_c.max().reindex(cohort_table.hadm_id).to_numpy()
if not np.array_equal(raw_count, cohort_table.n_temp.to_numpy()): raise ValueError("Valid temperature counts differ from the original analysis")
if not np.allclose(raw_max, cohort_table.tmax.to_numpy()): raise ValueError("Maximum temperatures differ from the original analysis")

time_table = measurement_table.groupby(["hadm_id", "h"], as_index=False).temperature_c.median()
first_time = time_table.groupby("hadm_id").h.min().rename("first_time")
time_table = time_table.join(first_time, on="hadm_id")

# Use the first 12 hours after arrival for everyone and a six-hour window from the first valid reading, including both endpoints.
count_12h = time_table.loc[time_table.h.le(12)].groupby("hadm_id").size().rename("count_12h")
count_6h = time_table.loc[
    time_table.h.le(time_table.first_time + 6)
].groupby("hadm_id").size().rename("count_6h")
first_fever = measurement_table.loc[
    measurement_table.temperature_c.ge(38.3)
].groupby("hadm_id").h.min().rename("first_fever")

window_table = cohort_table[["hadm_id", "fever"]].copy()
window_table = window_table.join(first_time, on="hadm_id")
window_table = window_table.join(first_fever, on="hadm_id")
window_table = window_table.join(count_12h, on="hadm_id")
window_table = window_table.join(count_6h, on="hadm_id")
window_table[["count_12h", "count_6h"]] = window_table[["count_12h", "count_6h"]].fillna(0).astype(int)
window_table["fever_within_6h"] = window_table.fever.eq(1) & window_table.first_fever.le(
    window_table.first_time + 6
)
if not window_table.first_fever.notna().eq(window_table.fever.eq(1)).all(): raise ValueError("Fever onset times disagree with the fever indicators")
if window_table.count_6h.lt(1).any(): raise ValueError("The six-hour window lacks the first reading")

# Store individual times and counts in the restricted cache and print only aggregate checks.
output_path = project_dir / "cache/revision/round2/01_temperature_windows.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)
window_table.to_csv(output_path, index=False)
os.chmod(output_path, 0o600)
if not output_path.is_file() or output_path.stat().st_size == 0: raise ValueError("Failed to save temperature window counts")
saved_table = pd.read_csv(output_path)
if saved_table.shape != window_table.shape: raise ValueError("Unexpected dimensions after reading back temperature window counts")

print("Primary cohort size", len(window_table))
print("Admissions with fever", int(window_table.fever.sum()))
print("Fever onset within six hours of the first temperature measurement", int(window_table.fever_within_6h.sum()))
