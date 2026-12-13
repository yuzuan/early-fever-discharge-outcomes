# Cohort inputs

These tables list the fields used by the fever analyses, grouped by Arrow storage type. They describe the inputs to each step, not every column that may be present in a local file. Extra columns carried through by joins are omitted. Use the cohort definitions, coding rules and time origins in the Methods and Supplementary Methods. Preserve missing values, timestamp precision and row order.

The build step starts from one row per selected index stay. Use the two tables under `shared_utils/cache/` before applying the 48-hour landmark and the temperature criteria. A missing admission glucose value does not exclude an otherwise eligible admission. The models use glucose and diabetes as covariates. The eICU-CRD models use the combined `diabetes` indicator.

The build script derives temperature measures from MIMIC-IV `icu/chartevents.parquet` and eICU-CRD `vitalperiodic.parquet` and `nursecharting.parquet`. The two files under `ich_early_fever_function/cache/` contain the resulting analysis cohorts. The extended analyses also use the preprocessed tables to describe exclusions and to examine a different time origin.

## `shared_utils/cache/analysis.parquet`

| Arrow type | Fields |
|---|---|
| `int64` | `subject_id`, `hadm_id`, `age`, `note_count` |
| `timestamp[us]` | `intime`, `admittime`, `dischtime`, `deathtime` |
| `timestamp[us]` | `t0`, `gcs_charttime` |
| `string` | `discharge_location`, `sex`, `year_group`, `disease_type` |
| `string` | `gcs_motor_category`, `midline_shift`, `intraventricular_hemorrhage`, `herniation` |
| `string` | `first_ct_note_id` |
| `int32` | `hospital_expire_flag`, `traumatic`, `diabetes_code`, `chronic_anticoagulation_history` |
| `int32` | `gcs_intubated`, `mechanical_ventilation_t0_48h`, `neurosurgery_day0_1`, `activity_grade` |
| `int32` | `discharge_confusion`, `functional_outcome`, `has_functional_outcome`, `in_hospital_mortality` |
| `int32` | `discharge_home` |
| `double` | `admission_glucose_mgdl`, `inr_first`, `platelets_first`, `creatinine_first` |
| `timestamp[ns]` | `first_ct_time` |

## `shared_utils/cache/eicu_replication_cohort.parquet`

| Arrow type | Fields |
|---|---|
| `int64` | `patientunitstayid`, `hospitalid` |
| `string` | `gender`, `disease_type_cat` |
| `double` | `age_numeric`, `intubated`, `motor`, `glucose_mgdl` |
| `double` | `inr_first`, `platelets_first`, `creatinine_first`, `in_hospital_mortality` |
| `double` | `discharge_home` |
| `bool` | `traumatic`, `diabetes` |

## `ich_early_fever_function/cache/analysis.parquet`

| Arrow type | Fields |
|---|---|
| `int64` | `subject_id`, `hadm_id`, `age`, `note_count` |
| `int64` | `fever`, `fever_380`, `fever_385`, `fever_24h` |
| `int64` | `pos_culture`, `cooling` |
| `timestamp[us]` | `intime`, `admittime`, `dischtime`, `deathtime` |
| `timestamp[us]` | `t0`, `gcs_charttime` |
| `string` | `discharge_location`, `sex`, `year_group`, `disease_type` |
| `string` | `gcs_motor_category`, `midline_shift`, `intraventricular_hemorrhage`, `herniation` |
| `string` | `first_ct_note_id`, `temp_cat`, `fever_burden` |
| `int32` | `hospital_expire_flag`, `diabetes_code`, `chronic_anticoagulation_history`, `mechanical_ventilation_t0_48h` |
| `int32` | `neurosurgery_day0_1`, `has_functional_outcome`, `in_hospital_mortality`, `discharge_home` |
| `double` | `admission_glucose_mgdl`, `inr_first`, `platelets_first`, `creatinine_first` |
| `double` | `gcs_intubated`, `activity_grade`, `discharge_confusion`, `functional_outcome` |
| `double` | `tmax`, `n_temp`, `tmax_24h`, `log_n_temp` |
| `timestamp[ns]` | `first_ct_time` |

## `ich_early_fever_function/cache/eicu_analysis.parquet`

| Arrow type | Fields |
|---|---|
| `int64` | `patientunitstayid`, `hospitalid`, `fever` |
| `string` | `gender`, `disease_type_cat` |
| `double` | `age_numeric`, `intubated`, `motor`, `glucose_mgdl` |
| `double` | `inr_first`, `platelets_first`, `creatinine_first`, `in_hospital_mortality` |
| `double` | `discharge_home`, `tmax`, `n_temp`, `log_n_temp` |
| `bool` | `diabetes` |

## Prepared MIMIC-IV source tables

The build and extended steps use the following Parquet files under `FEVER_MIMIC_TABLES`. The scripts also use the eICU-CRD tables and note files listed in [the execution guide](REPRODUCING.md).

- `hosp/admissions.parquet`
- `hosp/d_icd_diagnoses.parquet`
- `hosp/d_icd_procedures.parquet`
- `hosp/diagnoses_icd.parquet`
- `hosp/emar.parquet`
- `hosp/labevents.parquet`
- `hosp/microbiologyevents.parquet`
- `hosp/patients.parquet`
- `hosp/procedures_icd.parquet`
- `icu/chartevents.parquet`
- `icu/d_items.parquet`
- `icu/icustays.parquet`
- `icu/procedureevents.parquet`
