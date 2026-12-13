# Fit fever models across 20 imputations with WBC and assess the >37.5 degrees Celsius threshold for ICH alone.
# Read 05_first_wbc.csv and the keyed imputations and covariates from script 15.
# Save model summaries in revision/round2/out/wbc.csv and ich_375.csv.
# From ich_early_fever_function, run Rscript --vanilla revision/round2/06_wbc_and_ich_models.R.

source("revision/independent.R")

# Join WBC imputations, measured values and covariates by admission ID. Check uniqueness, sample size and fever status in all 20 datasets.
imputation_table_total <- read.csv("cache/revision/round2/15_wbc_imputations_by_admission.csv")
imputation_tables <- split(imputation_table_total, imputation_table_total$mi)
raw_wbc_table <- read.csv("cache/revision/round2/05_first_wbc.csv")
extra_table <- as.data.frame(fread("cache/revision/round2/15_covariates_by_admission.csv", na.strings = c("", "NA")))
if (length(imputation_tables) != 20) stop("Expected 20 imputations with WBC")
if (anyDuplicated(raw_wbc_table$hadm_id) || anyDuplicated(extra_table$hadm_id)) {
    stop("Duplicate admission IDs in the measured WBC or supplementary covariate table")
}
raw_wbc_table <- merge(raw_wbc_table, extra_table[, "hadm_id", drop = FALSE], by = "hadm_id", all.y = TRUE)
if (nrow(raw_wbc_table) != nrow(extra_table) || anyNA(raw_wbc_table$hadm_id)) stop("Incomplete admission IDs in the WBC table")

for (i in seq_along(imputation_tables)) {
    imputed_table <- imputation_tables[[i]]
    imputed_table$row_order <- seq_len(nrow(imputed_table))
    if (anyDuplicated(imputed_table$hadm_id)) stop("Duplicate admission IDs in an imputed WBC dataset")
    imputed_table <- merge(imputed_table, extra_table, by = "hadm_id", all.x = TRUE)
    if (nrow(imputed_table) != nrow(extra_table) || anyNA(imputed_table$ich)) {
        stop("Admission IDs differ between WBC imputations and supplementary covariates")
    }
    if (!all(as.logical(imputed_table$fever) == (imputed_table$tmax >= 38.3))) {
        stop("Fever indicators disagree after matching by admission ID")
    }
    imputed_table <- imputed_table[order(imputed_table$row_order), , drop = FALSE]
    imputed_table$row_order <- NULL
    imputation_tables[[i]] <- imputed_table
}

extra_table <- imputation_tables[["1"]]

# Observed WBC values are positive and right-skewed. Use natural logarithms and standardize within each imputation.
wbc_observed <- raw_wbc_table$wbc_first[!is.na(raw_wbc_table$wbc_first)]
wbc_quartiles <- unname(quantile(wbc_observed, c(0.25, 0.5, 0.75)))
wbc_missing <- sum(is.na(raw_wbc_table$wbc_first))
age_knots <- knots3(imputation_tables[["1"]]$age)
culture_dummies <- model.matrix(~cultgroup, data = extra_table)[, -1, drop = FALSE]
antibiotic <- as.integer(as.logical(extra_table$antibiotic))
model_specs_table <- data.frame(
    model           = c("main_reimputed", "main_plus_wbc", "culture_abx_reimputed", "culture_abx_plus_wbc"),
    add_wbc         = c(FALSE, TRUE, FALSE, TRUE),
    add_culture_abx = c(FALSE, FALSE, TRUE, TRUE)
)

# Fit four models to the same WBC imputations using the original covariates, HC0 variances and pooling rules.
wbc_results <- vector("list", nrow(model_specs_table))
for (model_index in seq_len(nrow(model_specs_table))) {
    add_wbc <- model_specs_table$add_wbc[model_index]
    add_culture_abx <- model_specs_table$add_culture_abx[model_index]
    fever_beta <- numeric(length(imputation_tables))
    fever_variance <- numeric(length(imputation_tables))
    wbc_beta <- rep(NA_real_, length(imputation_tables))
    wbc_variance <- rep(NA_real_, length(imputation_tables))

    for (i in seq_along(imputation_tables)) {
        imputed_table <- imputation_tables[[i]]
        design_matrix <- mat(imputed_table, age_knots)
        if (add_wbc) {
            wbc_standardized <- as.numeric(scale(imputed_table$log_wbc_first))
            design_matrix <- cbind(design_matrix, log_wbc_first = wbc_standardized)
        }
        if (add_culture_abx) {
            design_matrix <- cbind(design_matrix, culture_dummies, antibiotic = antibiotic)
        }

        # Added terms can be collinear with categorical indicators. Use the intercept-inclusive QR check from culture_abx.
        if (add_culture_abx) {
            rank_check <- qr(cbind(intercept = 1, design_matrix))
            selected_positions <- rank_check$pivot[seq_len(rank_check$rank)]
            selected_positions <- sort(selected_positions[selected_positions != 1] - 1)
            design_matrix <- design_matrix[, selected_positions, drop = FALSE]
        }
        fever_position <- match("fever", colnames(design_matrix))
        if (is.na(fever_position)) stop("Rank screening removed the fever term")
        if (add_wbc && !"log_wbc_first" %in% colnames(design_matrix)) stop("Rank screening removed the WBC term")

        fitted_model <- ordinal(design_matrix, imputed_table$functional_outcome)
        fever_beta[i] <- fitted_model$b[fever_position]
        fever_variance[i] <- fitted_model$V[fever_position, fever_position]
        if (add_wbc) {
            wbc_position <- match("log_wbc_first", colnames(design_matrix))
            wbc_beta[i] <- fitted_model$b[wbc_position]
            wbc_variance[i] <- fitted_model$V[wbc_position, wbc_position]
        }
    }

    fever_pooled_table <- pool(fever_beta, fever_variance)
    wbc_pooled_table <- data.frame(OR = NA_real_, low = NA_real_, high = NA_real_, p = NA_real_)
    if (add_wbc) wbc_pooled_table <- pool(wbc_beta, wbc_variance)
    wbc_results[[model_index]] <- data.frame(
        model            = model_specs_table$model[model_index],
        n                = nrow(imputation_tables[["1"]]),
        exposed          = sum(as.logical(imputation_tables[["1"]]$fever)),
        wbc_observed     = length(wbc_observed),
        wbc_missing      = wbc_missing,
        wbc_missing_pct  = 100 * wbc_missing / nrow(raw_wbc_table),
        wbc_median       = wbc_quartiles[2],
        wbc_q1           = wbc_quartiles[1],
        wbc_q3           = wbc_quartiles[3],
        cOR              = fever_pooled_table$OR,
        low              = fever_pooled_table$low,
        high             = fever_pooled_table$high,
        p                = fever_pooled_table$p,
        wbc_cOR_per_log_sd = wbc_pooled_table$OR,
        wbc_low          = wbc_pooled_table$low,
        wbc_high         = wbc_pooled_table$high,
        wbc_p            = wbc_pooled_table$p
    )
}

wbc_table_total <- do.call(rbind, wbc_results)


# Keep the primary age spline knots in both ICH analyses to separate sample effects from knot placement.
# Apply a strict >37.5 degrees Celsius threshold in the original window and reuse the 20 original imputations.
original_table_total <- as.data.frame(fread(
    "cache/revision/round2/15_primary_imputations_by_admission.csv",
    na.strings = c("", "NA")
))
original_imputations <- split(
    original_table_total, original_table_total$mi
)
if (length(original_imputations) != 20) stop("Expected 20 original imputations")
for (i in seq_along(original_imputations)) {
    original_table <- original_imputations[[i]]
    original_table$row_order <- seq_len(nrow(original_table))
    if (anyDuplicated(original_table$hadm_id)) stop("Duplicate admission IDs in the original imputations")
    original_table <- merge(
        original_table,
        extra_table[, c("hadm_id", "ich", "sev", "motor", "f375")],
        by = "hadm_id", all.x = TRUE
    )
    if (nrow(original_table) != nrow(extra_table) || anyNA(original_table$ich)) {
        stop("Admission IDs differ between the original imputations and ICH indicators")
    }
    original_table <- original_table[order(original_table$row_order), , drop = FALSE]
    original_table$row_order <- NULL
    if (!identical(original_table$hadm_id, extra_table$hadm_id)) stop("Admission IDs are out of order in the ICH outcome table")
    original_imputations[[i]] <- original_table
}
ich_index <- which(as.logical(extra_table$ich))
ich_extended_index <- which(as.logical(extra_table$ich) & as.logical(extra_table$sev) & extra_table$motor != "missing")
ich_indices <- list(ich_all = ich_index, ich_severity_available = ich_extended_index)
ich_results <- vector("list", length(ich_indices))
for (model_index in seq_along(ich_indices)) {
    index <- ich_indices[[model_index]]
    fever_beta <- numeric(length(original_imputations))
    fever_variance <- numeric(length(original_imputations))

    for (i in seq_along(original_imputations)) {
        imputed_table <- original_imputations[[i]][index, , drop = FALSE]
        imputed_table$fever <- as.integer(as.logical(extra_table$f375[index]))
        design_matrix <- mat(imputed_table, age_knots)
        fever_position <- match("fever", colnames(design_matrix))
        if (is.na(fever_position)) stop("Rank screening removed the fever term in the ICH model")
        fitted_model <- ordinal(design_matrix, imputed_table$functional_outcome)
        fever_beta[i] <- fitted_model$b[fever_position]
        fever_variance[i] <- fitted_model$V[fever_position, fever_position]
    }

    pooled_table <- pool(fever_beta, fever_variance)
    ich_results[[model_index]] <- data.frame(
        model   = names(ich_indices)[model_index],
        n       = length(index),
        exposed = sum(as.logical(extra_table$f375[index])),
        cOR     = pooled_table$OR,
        low     = pooled_table$low,
        high    = pooled_table$high,
        p       = pooled_table$p
    )
}

ich_375_table_total <- do.call(rbind, ich_results)


# Read both summary tables back to check their dimensions and file sizes.
dir.create("revision/round2/out", recursive = TRUE, showWarnings = FALSE)
write.csv(wbc_table_total, "revision/round2/out/wbc.csv", row.names = FALSE)
write.csv(ich_375_table_total, "revision/round2/out/ich_375.csv", row.names = FALSE)
saved_wbc_table <- read.csv("revision/round2/out/wbc.csv")
saved_ich_table <- read.csv("revision/round2/out/ich_375.csv")
if (!identical(dim(saved_wbc_table), dim(wbc_table_total))) stop("Unexpected dimensions in the WBC model results")
if (!identical(dim(saved_ich_table), dim(ich_375_table_total))) stop("Unexpected dimensions in the ICH model results")
if (file.info("revision/round2/out/wbc.csv")$size == 0) stop("The WBC results file is empty")
if (file.info("revision/round2/out/ich_375.csv")$size == 0) stop("The ICH results file is empty")

cat("WBC models ", nrow(saved_wbc_table), ", ICH-only models ", nrow(saved_ich_table), "\n", sep = "")
cat("ICH denominators ", paste(saved_ich_table$n, collapse = "/"), ". Both result checks passed\n", sep = "")
