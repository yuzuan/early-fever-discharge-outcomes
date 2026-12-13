# Compare associations with fever after adjusting for early measurement counts, all 48-hour counts or neither.
# Read the keyed imputations and covariates from script 15 and the measurement counts in 01_temperature_windows.csv.
# Save model summaries in revision/round2/out/monitor_baseline.csv.
# From ich_early_fever_function, run Rscript --vanilla revision/round2/02_adjust_for_monitoring.R.

source("revision/independent.R")

# Join each imputation to covariates and monitoring windows by admission ID. Retain the original age spline knots.
analysis_table <- as.data.frame(fread("cache/revision/round2/15_primary_imputations_by_admission.csv", na.strings = c("", "NA")))
imputation_tables <- split(analysis_table[analysis_table$mi > 0, ], analysis_table$mi[analysis_table$mi > 0])
extra_table <- as.data.frame(fread("cache/revision/round2/15_covariates_by_admission.csv", na.strings = c("", "NA")))
window_source_table <- read.csv("cache/revision/round2/01_temperature_windows.csv")
if (length(imputation_tables) != 20 || anyDuplicated(extra_table$hadm_id)) stop("Check the imputation count and admission IDs in the supplementary covariates")
if (anyDuplicated(window_source_table$hadm_id)) stop("Duplicate admission IDs in the temperature windows")
fever_check_table <- merge(
    imputation_tables[["1"]][, c("hadm_id", "fever")],
    window_source_table[, c("hadm_id", "fever")],
    by = "hadm_id", all = TRUE, suffixes = c("_model", "_window")
)
if (nrow(fever_check_table) != nrow(extra_table) || anyNA(fever_check_table)) stop("Missing admission matches for the temperature windows")
if (!all(as.logical(fever_check_table$fever_model) == as.logical(fever_check_table$fever_window))) {
    stop("Fever indicators disagree after matching by admission ID")
}

window_source_table <- window_source_table[, colnames(window_source_table) != "fever"]
for (i in seq_along(imputation_tables)) {
    imputed_table <- imputation_tables[[i]]
    imputed_table$row_order <- seq_len(nrow(imputed_table))
    if (anyDuplicated(imputed_table$hadm_id)) stop("Duplicate admission IDs in an imputed dataset")
    imputed_table <- merge(imputed_table, extra_table, by = "hadm_id", all.x = TRUE)
    imputed_table <- merge(imputed_table, window_source_table, by = "hadm_id", all.x = TRUE)
    if (nrow(imputed_table) != nrow(extra_table) || anyNA(imputed_table$adequate)) {
        stop("Failed to join covariates or temperature windows by admission ID")
    }
    if (anyNA(imputed_table$count_6h) || anyNA(imputed_table$fever_within_6h)) {
        stop("Failed to join temperature windows by admission ID")
    }
    imputed_table <- imputed_table[order(imputed_table$row_order), , drop = FALSE]
    imputed_table$row_order <- NULL
    imputation_tables[[i]] <- imputed_table
}

extra_table <- imputation_tables[["1"]]
window_table <- imputation_tables[["1"]]
window_table$fever_within_6h <- as.logical(window_table$fever_within_6h)
if (!all(as.logical(extra_table$poslate) == (!is.na(extra_table$first_f) & extra_table$first_f > 12))) {
    stop("Inconsistent fever indicators at the landmark")
}

# Apply the original sev12 and motor score criteria at the landmark and the adequate criterion for monitoring coverage.
land12_index <- which(as.logical(extra_table$sev12) & extra_table$motor != "missing")
full_index <- seq_len(nrow(extra_table))
full_late_index <- which(!as.logical(window_table$fever_within_6h))
three_each_index <- which(as.logical(extra_table$adequate))
three_each_late_index <- which(as.logical(extra_table$adequate) & !window_table$fever_within_6h)

# Vary only the monitoring adjustment. Retain the other design terms, ordinal logistic model, HC0 variances and pooling rules.
age_knots <- knots3(imputation_tables[["1"]]$age)
functional_outcome <- imputation_tables[["1"]]$functional_outcome

fit_monitor_model <- function(model_name, index, exposure, adjustment, window_counts, window_name) {
    if (length(index) == 0 || length(unique(exposure[index])) != 2) stop("The analysis sample is empty or does not contain both exposure groups")

    beta <- numeric(length(imputation_tables))
    within_variance <- numeric(length(imputation_tables))

    for (i in seq_along(imputation_tables)) {
        imputed_table <- imputation_tables[[i]][index, , drop = FALSE]
        imputed_table$fever <- as.integer(as.logical(exposure[index]))
        if (adjustment == "baseline") imputed_table$log_n_temp <- log1p(window_counts[index])

        design_matrix <- mat(imputed_table, age_knots)
        if (adjustment == "none") design_matrix <- design_matrix[, colnames(design_matrix) != "monitor", drop = FALSE]
        if (colnames(design_matrix)[1] != "fever") stop("Fever must be the first column of the design matrix")

        fitted_model <- ordinal(design_matrix, functional_outcome[index])
        beta[i] <- fitted_model$b[1]
        within_variance[i] <- fitted_model$V[1, 1]
    }

    pooled_table <- pool(beta, within_variance)
    exposed_count <- window_counts[index][as.logical(exposure[index])]
    unexposed_count <- window_counts[index][!as.logical(exposure[index])]
    exposed_quartiles <- unname(quantile(exposed_count, c(0.25, 0.75)))
    unexposed_quartiles <- unname(quantile(unexposed_count, c(0.25, 0.75)))
    early_fever_count <- NA_integer_
    if (grepl("^full_", model_name) || model_name == "three_each_exclude_early_fever") {
        early_fever_count <- sum(window_table$fever_within_6h[index])
    }

    result_table <- data.frame(
        model                    = model_name,
        window                   = window_name,
        n                        = length(index),
        exposed                  = sum(as.logical(exposure[index])),
        cOR                      = pooled_table$OR,
        low                      = pooled_table$low,
        high                     = pooled_table$high,
        p                        = pooled_table$p,
        exposed_median           = median(exposed_count),
        exposed_q1               = exposed_quartiles[1],
        exposed_q3               = exposed_quartiles[2],
        unexposed_median         = median(unexposed_count),
        unexposed_q1             = unexposed_quartiles[1],
        unexposed_q3             = unexposed_quartiles[2],
        early_fever_within_6h    = early_fever_count
    )

    return(result_table)
}

land12_baseline_table <- fit_monitor_model(
    "land12_baseline_0_12", land12_index, extra_table$poslate, "baseline", window_table$count_12h, "0-12h"
)
land12_original_table <- fit_monitor_model(
    "land12_original_total", land12_index, extra_table$poslate, "original", window_table$count_12h, "0-12h"
)
land12_no_count_table <- fit_monitor_model(
    "land12_no_count", land12_index, extra_table$poslate, "none", window_table$count_12h, "0-12h"
)

# Start the six-hour window at the first valid reading. The exclusion analysis removes only admissions with fever onset in that window.
full_baseline_table <- fit_monitor_model(
    "full_baseline_first_6", full_index, window_table$fever, "baseline", window_table$count_6h, "first-6h"
)
full_original_table <- fit_monitor_model(
    "full_original_total", full_index, window_table$fever, "original", window_table$count_6h, "first-6h"
)
full_late_table <- fit_monitor_model(
    "full_exclude_early_fever", full_late_index, window_table$fever, "baseline", window_table$count_6h, "first-6h"
)

# Use the original adequate sample for direct comparison with three_each_all.
three_each_baseline_table <- fit_monitor_model(
    "three_each_baseline_first_6", three_each_index, window_table$fever, "baseline", window_table$count_6h,
    "first-6h"
)
three_each_original_table <- fit_monitor_model(
    "three_each_original_total", three_each_index, window_table$fever, "original", window_table$count_6h,
    "first-6h"
)
three_each_late_table <- fit_monitor_model(
    "three_each_exclude_early_fever", three_each_late_index, window_table$fever, "baseline",
    window_table$count_6h, "first-6h"
)

# Refit the original monitoring models in the same samples and compare with the stored numerical estimates.
reference_table <- read.csv("revision/out/sensitivity.csv")
land12_reference <- reference_table$OR[reference_table$model == "land12_base"]
three_each_reference <- reference_table$OR[reference_table$model == "three_each_all"]
if (length(land12_reference) != 1 || length(three_each_reference) != 1) stop("Missing original reference models")
if (abs(land12_original_table$cOR - land12_reference) > 0.001) stop("Could not reproduce the original land12 model")
if (abs(three_each_original_table$cOR - three_each_reference) > 0.001) stop("Could not reproduce the original three_each model")

monitor_table_total <- rbind(
    land12_baseline_table, land12_original_table, land12_no_count_table,
    full_baseline_table, full_original_table, full_late_table,
    three_each_baseline_table, three_each_original_table, three_each_late_table
)
dir.create("revision/round2/out", recursive = TRUE, showWarnings = FALSE)
write.csv(monitor_table_total, "revision/round2/out/monitor_baseline.csv", row.names = FALSE)
saved_table <- read.csv("revision/round2/out/monitor_baseline.csv")
wrong_size <- nrow(saved_table) != nrow(monitor_table_total) || ncol(saved_table) != ncol(monitor_table_total)
if (wrong_size) stop("Unexpected dimensions after reading back the monitoring summary")

cat("Landmark sample size ", length(land12_index), ", adequate coverage sample size ", length(three_each_index), "\n", sep = "")
cat("Admissions with fever onset within six hours of the first reading ", sum(window_table$fever_within_6h), "\n", sep = "")
cat("Both original models reproduced. Saved ", nrow(saved_table), " models\n", sep = "")
