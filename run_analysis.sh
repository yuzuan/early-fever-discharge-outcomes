#!/usr/bin/env bash
# Use a secure working copy for restricted data. The default check uses model summaries only.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mode=${1:-verify}
case "$mode" in
    verify) exec Rscript --vanilla verification/check_results.R ;;
    core|extended|build) ;;
    *) echo 'Usage: bash run_analysis.sh [verify|build|core|extended]' >&2; exit 2 ;;
esac
py=${PYTHON:-python3}
cd ich_early_fever_function
v=revision
r="$v/round2"
need() {
    for required in "$@"; do
        if [[ ! -e "$required" ]]; then
            echo "Missing private input or prerequisite: $required" >&2
            exit 1
        fi
    done
}
run() {
    for script in "$@"; do
        echo "Running $script"
        case "$script" in
            *.py) "$py" "$script" ;;
            *.R) Rscript --vanilla "$script" ;;
            *) exit 2 ;;
        esac
    done
}
if [[ "$mode" == build ]]; then
    need ../shared_utils/cache/analysis.parquet ../shared_utils/cache/eicu_replication_cohort.parquet
    need "${FEVER_MIMIC_TABLES:-private/mimic}/icu/chartevents.parquet" "${FEVER_EICU_TABLES:-private/eicu}/patient.parquet"
    if [[ -e cache/analysis.parquet || -e cache/eicu_analysis.parquet ]]; then
        echo 'Use a fresh private working copy to rebuild the cohort.' >&2
        exit 1
    fi
    run scripts/01_build.py
    exit 0
fi
need cache/analysis.parquet cache/eicu_analysis.parquet
Rscript --vanilla -e 'for (p in c("MASS","data.table","numDeriv","mice")) if (!requireNamespace(p, quietly=TRUE)) stop("Missing R package: ", p)'
mkdir -p results "$v/out" "$r/out"
if [[ "$mode" == core ]]; then
    run scripts/02_models.py scripts/06_posthoc_survivors.py
    if [[ ! -f cache/posthoc_imputed_m20.parquet ]]; then
        run scripts/prepare_imputations.py
    fi
    run "$v/verify_python.py" "$v/tight.py" "$v/independent.R"
    run "$r/10_export_preimputation_data.py" "$r/11_independent_imputation_and_primary_model.R"
    exit 0
fi
need results/02_models.json cache/posthoc_imputed_m20.parquet "cache/$v/same.csv" "$v/out/r_independent.csv"
need ../shared_utils/cache/analysis.parquet ../shared_utils/cache/eicu_replication_cohort.parquet
need "${FEVER_NOTE_DIR:-private/notes}/discharge.csv.gz" "${FEVER_NOTE_DIR:-private/notes}/radiology.csv.gz"
run "$v/extract.py" "$v/notes.py" "$v/features.py" "$v/feasibility.py"
run "$v/external.py" "$v/extra_eicu.py"
run "$v/sensitivity.R" "$v/followup.R" "$v/spline.R" "$v/targeted.py" "$v/check_extra.py"
run "$r/01_temperature_windows.py" "$r/04_infection_codes_and_hospital_course.py"
run "$r/05_impute_with_wbc.py" "$r/07_facility_and_known_groups.py" "$r/15_link_admissions_and_check_ct.py"
run "$r/02_adjust_for_monitoring.R" "$r/03_death_and_hospice.R"
run "$r/06_wbc_and_ich_models.R" "$r/08_exclude_facility_admissions.R" "$r/09_asah_cohort_counts.py"
run "$v/audit.py"
