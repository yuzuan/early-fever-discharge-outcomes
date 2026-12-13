# Estimate separate associations with death and hospice discharge versus other live discharges after excluding zero-event levels.
# Read the keyed imputations and covariates from script 15 and the original R model functions.
# Save exclusion counts, fit diagnostics and both pooled estimates in round2/out/death_hospice_logistic.csv.
# From ich_early_fever_function, run Rscript --vanilla revision/round2/03_death_and_hospice.R.

source("revision/independent.R")

# Match outcomes by admission ID and verify the same admissions across all 20 imputations.
analysis_table <- as.data.frame(fread("cache/revision/round2/15_primary_imputations_by_admission.csv", na.strings = c("", "NA")))
imputation_tables <- split(analysis_table, analysis_table$mi)
extra_table <- as.data.frame(fread("cache/revision/round2/15_covariates_by_admission.csv", na.strings = c("", "NA")))
if (length(imputation_tables) != 20 || anyDuplicated(extra_table$hadm_id)) stop("Invalid imputation count or duplicate admission IDs")

for (i in seq_along(imputation_tables)) {
    imputed_table <- imputation_tables[[i]]
    if (anyDuplicated(imputed_table$hadm_id)) stop("Duplicate admission IDs in an imputed dataset")
    imputed_table <- merge(
        imputed_table,
        extra_table[, c("hadm_id", "death", "hospice")],
        by = "hadm_id", all.x = TRUE
    )
    if (nrow(imputed_table) != nrow(extra_table) || anyNA(imputed_table$death)) stop("Incomplete match of death indicators by admission ID")
    if (anyNA(imputed_table$hospice)) stop("Incomplete match of hospice indicators by admission ID")
    if (!all(as.logical(imputed_table$death) == as.logical(imputed_table$in_hospital_mortality))) stop("In-hospital death indicators differ from the original imputed data")
    imputation_tables[[i]] <- imputed_table
}

# Reuse exclusions only after confirming identical admission order and unchanged categorical covariates across imputations.
first_table <- imputation_tables[["1"]]
category_columns <- grep("_cat$", colnames(first_table), value = TRUE)
for (i in seq_along(imputation_tables)) {
    imputed_table <- imputation_tables[[i]]
    if (!identical(imputed_table$hadm_id, first_table$hadm_id)) stop("Admission order differs across imputations")
    for (category_column in category_columns) {
        category_values <- as.character(imputed_table[, category_column])
        first_values <- as.character(first_table[, category_column])
        if (!identical(category_values, first_values)) stop("Categorical covariates differ across imputations")
    }
}

# The three outcomes are mutually exclusive. Retain the age spline knots from the full primary cohort.
if (any(as.logical(first_table$death) & as.logical(first_table$hospice))) stop("Death and hospice discharge overlap")
outcome_labels <- rep("other", nrow(first_table))
outcome_labels[as.logical(first_table$hospice)] <- "hospice"
outcome_labels[as.logical(first_table$death)] <- "death"
age_knots <- knots3(first_table$age)

# Exclude zero-event levels separately for each model. Count overlapping missing motor scores and dual diagnoses only once.
targets <- c("death", "hospice")
model_rows <- vector("list", length(targets))
for (model_index in seq_along(targets)) {
    target <- targets[model_index]
    outcome_index <- outcome_labels %in% c("other", target)
    sparse_motor_index <- outcome_index & first_table$gcs_motor_cat == "missing"
    sparse_disease_index <- rep(FALSE, nrow(first_table))
    if (target == "hospice") sparse_disease_index <- outcome_index & first_table$disease_type_cat == "both"
    excluded_index <- sparse_motor_index | sparse_disease_index
    keep_index <- outcome_index & !excluded_index
    event_flag <- as.integer(outcome_labels[keep_index] == target)
    if (sum(event_flag) == 0 || sum(event_flag) == length(event_flag)) stop("Only one outcome category remains after exclusions")
    cat(
        target, " excluded for missing motor score ", sum(sparse_motor_index), ", dual diagnosis ", sum(sparse_disease_index),
        ", total excluded ", sum(excluded_index), ", retained ", sum(keep_index), ", events ", sum(event_flag), "\n", sep = ""
    )

    # Check both outcome groups at each covariate level. Stop if an empty cell remains or a term loses all variation.
    for (category_column in category_columns) {
        category_values <- as.character(first_table[keep_index, category_column])
        if (anyNA(category_values) || length(unique(category_values)) < 2) stop("A categorical covariate has missing values or only one level after exclusions")
        for (level in unique(category_values)) {
            level_index <- category_values == level
            event_count <- sum(event_flag[level_index])
            other_count <- sum(!as.logical(event_flag[level_index]))
            if (event_count > 0 && other_count > 0) next
            cat(
                target, " still has an empty cell for ", category_column, "=", level, ", events ", event_count,
                ", other live discharges ", other_count, "\n", sep = ""
            )
            stop("Cannot pool when a level still has no events or no reference observations")
        }
    }

    # Retain the original covariates, 20 imputations, HC0 variances and Rubin's rules.
    fever_beta <- rep(NA_real_, length(imputation_tables))
    fever_variance <- rep(NA_real_, length(imputation_tables))
    condition_numbers <- rep(NA_real_, length(imputation_tables))
    max_coefficients <- rep(NA_real_, length(imputation_tables))
    term_names <- NULL
    for (i in seq_along(imputation_tables)) {
        imputed_table <- imputation_tables[[i]][keep_index, , drop = FALSE]
        design_matrix <- mat(imputed_table, age_knots)
        model_matrix <- cbind(design_matrix, intercept = 1)
        if (is.null(term_names)) term_names <- colnames(model_matrix)
        if (!identical(colnames(model_matrix), term_names)) stop("Model terms differ across imputations")
        fever_position <- match("fever", term_names)
        if (is.na(fever_position)) stop("The binary model design matrix lacks the fever term")

        fitted_model <- glm.fit(
            x = model_matrix, y = event_flag, family = binomial(),
            control = glm.control(maxit = 100, epsilon = 1e-11)
        )
        fitted_probability <- fitted_model$fitted.values
        max_coefficients[i] <- max(abs(fitted_model$coefficients), na.rm = TRUE)
        information_matrix <- crossprod(
            model_matrix, model_matrix * (fitted_probability * (1 - fitted_probability))
        )
        condition_numbers[i] <- 1 / rcond(information_matrix)
        unstable_fit <- !fitted_model$converged || anyNA(fitted_model$coefficients)
        unstable_fit <- unstable_fit || !is.finite(condition_numbers[i]) || condition_numbers[i] > 1e12
        unstable_fit <- unstable_fit || !is.finite(max_coefficients[i]) || max_coefficients[i] > 20
        unstable_fit <- unstable_fit || any(fitted_probability < 1e-10 | fitted_probability > 1 - 1e-10)
        if (unstable_fit) {
            cat(
                target, " imputation ", i, " still shows near separation, condition number ", signif(condition_numbers[i], 4),
                ", largest coefficient ", signif(max_coefficients[i], 4), ", converged ", fitted_model$converged, "\n", sep = ""
            )
            stop("Model fit remains unstable after exclusions. Pooling stopped")
        }

        inverse_information <- solve(information_matrix)
        score_matrix <- model_matrix * (event_flag - fitted_probability)
        robust_covariance <- crossprod(score_matrix %*% inverse_information)
        fever_beta[i] <- fitted_model$coefficients[fever_position]
        fever_variance[i] <- robust_covariance[fever_position, fever_position]
        if (!is.finite(fever_variance[i]) || fever_variance[i] <= 0) stop("Invalid HC0 variance for the fever coefficient")
    }

    # Report one row per model with the sample size after its own exclusions.
    pooled_table <- pool(fever_beta, fever_variance)
    model_rows[[model_index]] <- data.frame(
        contrast             = paste0(target, "_vs_other"),
        excluded_motor       = sum(sparse_motor_index),
        excluded_disease     = sum(sparse_disease_index),
        excluded_total       = sum(excluded_index),
        n                    = sum(keep_index),
        exposed              = sum(as.logical(first_table$fever[keep_index])),
        events               = sum(event_flag),
        n_other              = sum(event_flag == 0),
        m                    = length(imputation_tables),
        max_condition_number = max(condition_numbers),
        max_abs_coefficient  = max(max_coefficients),
        cOR                  = pooled_table$OR,
        low                  = pooled_table$low,
        high                 = pooled_table$high,
        p                    = pooled_table$p
    )
}

# Save the summary and read it back only after both models pass the diagnostics.
logistic_table_total <- do.call(rbind, model_rows)
dir.create("revision/round2/out", recursive = TRUE, showWarnings = FALSE)
output_path <- "revision/round2/out/death_hospice_logistic.csv"
write.csv(logistic_table_total, output_path, row.names = FALSE)
saved_table <- read.csv(output_path)
if (!identical(dim(saved_table), dim(logistic_table_total)) || file.info(output_path)$size == 0) {
    stop("Failed to write the death and hospice logistic regression summaries")
}
if (!identical(saved_table$contrast, c("death_vs_other", "hospice_vs_other"))) stop("Unexpected contrasts in the saved model results")

cat("Both models completed with no remaining zero-event levels or near separation\n")
