# Refit the five-level primary model after excluding nursing facility admissions using the original 20 imputations.
# Use the keyed imputations and facility indicators from script 15 and the original r_independent.csv.
# Save counts and pooled estimates in revision/round2/out/no_facility.csv.
# From ich_early_fever_function, run Rscript --vanilla revision/round2/08_exclude_facility_admissions.R.

source("revision/independent.R")

# Join facility indicators by admission ID in each imputation. Verify one-to-one matches and consistent fever status.
analysis_table <- as.data.frame(fread("cache/revision/round2/15_primary_imputations_by_admission.csv", na.strings = c("", "NA")))
imputation_tables <- split(analysis_table, analysis_table$mi)
facility_source_table <- read.csv("cache/revision/round2/15_facility_flags_by_admission.csv")
if (length(imputation_tables) != 20 || anyDuplicated(facility_source_table$hadm_id)) {
    stop("Invalid imputation count or duplicate admission IDs in the facility table")
}
for (i in seq_along(imputation_tables)) {
    imputed_table <- imputation_tables[[i]]
    imputed_table$row_order <- seq_len(nrow(imputed_table))
    if (anyDuplicated(imputed_table$hadm_id)) stop("Duplicate admission IDs in an imputed dataset")
    imputed_table <- merge(
        imputed_table, facility_source_table[, c("hadm_id", "fever", "admission_location", "facility_admission")],
        by = "hadm_id", all.x = TRUE, suffixes = c("_model", "_source")
    )
    if (nrow(imputed_table) != nrow(facility_source_table) || anyNA(imputed_table$facility_admission)) {
        stop("Some admissions lack a matching facility indicator")
    }
    if (!all(as.logical(imputed_table$fever_model) == as.logical(imputed_table$fever_source))) {
        stop("Fever indicators differ between the facility table and imputed data")
    }
    imputed_table$fever <- imputed_table$fever_model
    imputed_table <- imputed_table[order(imputed_table$row_order), , drop = FALSE]
    imputed_table$row_order <- NULL
    imputation_tables[[i]] <- imputed_table
}

facility_table <- imputation_tables[["1"]]
facility_table$fever <- facility_table$fever_model
facility_table$facility_admission <- as.logical(facility_table$facility_admission)

source_values <- unique(facility_table$admission_location[facility_table$facility_admission])
if (length(source_values) != 1 || is.na(source_values)) stop("Check the source values used to identify nursing facility admissions")
analysis_index <- which(!facility_table$facility_admission)
if (length(analysis_index) == 0 || length(unique(facility_table$fever[analysis_index])) != 2) {
    stop("The remaining cohort is empty or lacks a fever group")
}

# Retain the full-cohort age spline knots, ordinal model, HC0 variances and pooling rules.
age_knots <- knots3(imputation_tables[["1"]]$age)
functional_outcome <- imputation_tables[["1"]]$functional_outcome
beta <- numeric(length(imputation_tables))
within_variance <- numeric(length(imputation_tables))
for (i in seq_along(imputation_tables)) {
    imputed_table <- imputation_tables[[i]][analysis_index, , drop = FALSE]
    design_matrix <- mat(imputed_table, age_knots)
    if (colnames(design_matrix)[1] != "fever") stop("Fever must be the first design column")

    fitted_model <- ordinal(design_matrix, functional_outcome[analysis_index])
    beta[i] <- fitted_model$b[1]
    within_variance[i] <- fitted_model$V[1, 1]
}
pooled_table <- pool(beta, within_variance)

# Use the original model as a reference only. The facility indicator was not imputed.
reference_table <- read.csv("revision/out/r_independent.csv")
reference_table <- reference_table[reference_table$model == "main", , drop = FALSE]
if (nrow(reference_table) != 1 || reference_table$n != nrow(facility_table)) {
    stop("Reference sample size differs from the original primary fit")
}

facility_counts_table <- data.frame(
    record = "facility_admission",
    source_value = source_values,
    fever = c(0L, 1L),
    group_n = c(sum(facility_table$fever == 0), sum(facility_table$fever == 1)),
    facility_n = c(
        sum(facility_table$fever == 0 & facility_table$facility_admission),
        sum(facility_table$fever == 1 & facility_table$facility_admission)
    ),
    n = NA_integer_, exposed = NA_integer_, m = NA_integer_,
    cOR = NA_real_, low = NA_real_, high = NA_real_, p = NA_real_
)
model_table <- data.frame(
    record = "model_after_exclusion",
    source_value = source_values,
    fever = NA_integer_, group_n = NA_integer_, facility_n = NA_integer_,
    n = length(analysis_index),
    exposed = sum(facility_table$fever[analysis_index] == 1),
    m = length(imputation_tables),
    cOR = pooled_table$OR, low = pooled_table$low,
    high = pooled_table$high, p = pooled_table$p
)
no_facility_table_total <- rbind(facility_counts_table, model_table)
if (sum(facility_counts_table$group_n) != nrow(facility_table)) stop("Group counts do not sum to the original sample size")
if (sum(facility_counts_table$facility_n) + model_table$n != nrow(facility_table)) {
    stop("The number excluded for facility admission does not match the group totals")
}

output_path <- "revision/round2/out/no_facility.csv"
dir.create(dirname(output_path), recursive = TRUE, showWarnings = FALSE)
write.csv(no_facility_table_total, output_path, row.names = FALSE)
saved_table <- read.csv(output_path)
if (file.info(output_path)$size == 0 || !identical(dim(saved_table), dim(no_facility_table_total))) {
    stop("Failed to save the facility exclusion summary")
}

cat("Admissions from nursing facilities ", sum(facility_counts_table$facility_n), ", sample size after exclusion ", model_table$n, "\n", sep = "")
cat("Pooled cOR across 20 imputations ", pooled_table$OR, "\n", sep = "")
