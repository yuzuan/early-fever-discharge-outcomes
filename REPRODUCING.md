# Data inputs and execution order

Run commands from the repository root. The default command `bash run_analysis.sh` checks only the aggregate summaries. The other modes write local files. Use a separate working copy in an authorized environment for those modes.

## Software

The study environment used Python 3.10.14, the packages listed in [requirements.txt](requirements.txt), and R 4.5.0 with MASS 7.3-65, data.table 1.18.0, numDeriv 2016.8-1.1 and mice 3.20.0.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
Rscript --vanilla -e 'for (p in c("MASS","data.table","numDeriv","mice")) print(packageVersion(p))'
```

If R packages are installed outside the default search path, export `R_LIBS_USER` before running R. The runner accepts a `PYTHON` environment variable pointing to the Python interpreter.

## Restricted inputs

Obtain access through PhysioNet for [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/), [MIMIC-IV-Note v2.2](https://physionet.org/content/mimic-iv-note/2.2/) and [eICU-CRD v2.0](https://physionet.org/content/eicu-crd/2.0/). Follow the applicable data-use agreements. A database download alone does not provide the two preprocessed cohort tables.

### Start from the prepared analysis cohorts

Place the study-specific MIMIC-IV and eICU-CRD analysis tables in `ich_early_fever_function/cache/analysis.parquet` and `ich_early_fever_function/cache/eicu_analysis.parquet`. They contain 2,224 and 3,255 temperature-eligible admissions respectively. Preserve the original row order for exact seeded imputation comparisons. Proceed to the core analysis.

### Alternatively, build the 48-hour cohorts

This step requires the preprocessed cohort tables `shared_utils/cache/analysis.parquet` and `shared_utils/cache/eicu_replication_cohort.parquet`. These contain the eligible index stays before applying the fever study windows, demographic and clinical covariates, and discharge outcomes. The MIMIC-IV table already includes the study time origin, neurological examination variables, report-derived CT features and mobility fields. See [input fields](INPUTS.md) for the columns used in these analyses. The build script derives temperature measures from the source tables, so the preprocessed cohorts do not need temperature columns.

Supply the following environment variables as absolute paths to authorized local data. Avoid single quotes in paths embedded in DuckDB queries. The defaults below are relative to `ich_early_fever_function/`.

| Variable | Default | Contents |
|---|---|---|
| `FEVER_MIMIC_TABLES` | `private/mimic` | Prepared Parquet tables under `hosp/` and `icu/` |
| `FEVER_EICU_TABLES` | `private/eicu` | Prepared `patient.parquet`, `vitalperiodic.parquet` and `nursecharting.parquet` |
| `FEVER_NOTE_DIR` | `private/notes` | `discharge.csv.gz` and `radiology.csv.gz` for the extended checks |

```sh
bash run_analysis.sh build
```

This command runs `01_build.py`. It stops if either analysis cohort already exists. The MIMIC-IV exposure window begins at hospital arrival. The eICU-CRD window begins at ICU admission. This difference is examined separately in the extended analyses.

## Core analysis

```sh
bash run_analysis.sh core
```

1. Fit the Python models in `scripts/02_models.py` and the survivor model in `scripts/06_posthoc_survivors.py`. The primary analysis uses 20 imputations and seed 20260925.
2. Use an existing restricted `cache/posthoc_imputed_m20.parquet` when available. Otherwise the runner generates it using `scripts/prepare_imputations.py`. Comparing two newly generated runs checks determinism. Only a comparison with an archived cache checks the historical imputations.
3. Run `verify_python.py`, `tight.py` and `independent.R` in that order. The R model uses MASS::polr and HC0 covariance estimates. A tighter optimization tolerance is examined separately. Imputation number 0 denotes the complete-case analysis.
4. Run [script 10](ich_early_fever_function/revision/round2/10_export_preimputation_data.py) to export the pre-imputation cohort locally, then [script 11](ich_early_fever_function/revision/round2/11_independent_imputation_and_primary_model.R) to run mice with 20 imputations, 20 iterations and seed 20261210. The study run logged five constant and two collinear predictor columns at initialization. Check the diagnostics and the completion status in `round2/out/r_mice.csv`.

## Extended analyses

```sh
bash run_analysis.sh extended
```

This mode requires the core outputs, the two preprocessed cohort tables, the prepared database tables and both note files. It runs extraction, discharge-field checks and then feature construction. It fits disease-specific and external models, tests alternative monitoring windows and temperature definitions, evaluates splines, and runs the additional severity, infection and outcome analyses. The runner uses the following order so that script 15 supplies admission IDs before the linked analyses.

| Script | Analysis |
|---|---|
| [01_temperature_windows.py](ich_early_fever_function/revision/round2/01_temperature_windows.py) | Count temperature measurements in fixed windows. |
| [04_infection_codes_and_hospital_course.py](ich_early_fever_function/revision/round2/04_infection_codes_and_hospital_course.py) | Summarize infection codes, clinical course and missing severity measures. |
| [05_impute_with_wbc.py](ich_early_fever_function/revision/round2/05_impute_with_wbc.py) | Repeat imputation with the admission white blood cell count. |
| [07_facility_and_known_groups.py](ich_early_fever_function/revision/round2/07_facility_and_known_groups.py) | Identify nursing facility admissions and summarize outcomes by mobility level. |
| [15_link_admissions_and_check_ct.py](ich_early_fever_function/revision/round2/15_link_admissions_and_check_ct.py) | Restore admission IDs and check CT availability by outcome status. |
| [02_adjust_for_monitoring.R](ich_early_fever_function/revision/round2/02_adjust_for_monitoring.R) | Adjust for measurement frequency in fixed windows. |
| [03_death_and_hospice.R](ich_early_fever_function/revision/round2/03_death_and_hospice.R) | Fit separate models for in-hospital death and hospice discharge. |
| [06_wbc_and_ich_models.R](ich_early_fever_function/revision/round2/06_wbc_and_ich_models.R) | Fit models with white blood cell count and test the alternative fever threshold in ICH alone. |
| [08_exclude_facility_admissions.R](ich_early_fever_function/revision/round2/08_exclude_facility_admissions.R) | Refit the primary model after excluding admissions from nursing facilities. |
| [09_asah_cohort_counts.py](ich_early_fever_function/revision/round2/09_asah_cohort_counts.py) | Count eligible admissions under two definitions of possible aneurysmal subarachnoid hemorrhage. |

The final `audit.py` checks model agreement, denominators, coverage and confidence limits. Inspect `revision/out/audit.csv` after completion. The `motor1-3` sensitivity fit flagged for separation is excluded from interpretation. The motor-stratum estimates are in `monitor_motor.csv`.

Repeated runs may overwrite generated summaries. The runner keeps locally generated outputs under `cache/`, `results/` and the two `out/` directories. The public `verification/` files are separate. Keep generated outputs private.
