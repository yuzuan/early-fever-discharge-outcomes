# Impute the primary cohort independently in R and compare the fits with Python imputations and complete cases.
# Read 10_preimputation_data.csv and the original cache/revision/same.csv.
# Write r_mice.csv, R_environment_round2.txt and 11_imputation_diagnostics.csv under round2/out/.
# From ich_early_fever_function, run Rscript --vanilla revision/round2/11_independent_imputation_and_primary_model.R.

source("revision/independent.R")

# Start from the data before imputation. Reuse the design matrix, MASS::polr, HC0 and pooling functions for comparable fits.
input_table <- as.data.frame(fread("cache/revision/round2/10_preimputation_data.csv", na.strings = c("", "NA")))
imputation_columns <- c("log_inr_first", "platelets_first", "log_creatinine_first", "log_glucose")
stopifnot(nrow(input_table) == 1928)
stopifnot(sum(complete.cases(input_table[, imputation_columns])) == 1810)
stopifnot(!anyNA(input_table$fever), !anyNA(input_table$functional_outcome), !anyNA(input_table$age))

dir.create("revision/round2/out", recursive = TRUE, showWarnings = FALSE)
mice_version <- if (requireNamespace("mice", quietly = TRUE)) as.character(packageVersion("mice")) else "not installed"
environment_lines <- c(
    capture.output(sessionInfo()),
    paste0("mice version: ", mice_version),
    paste0("MASS version: ", as.character(packageVersion("MASS"))),
    paste0("numDeriv version: ", as.character(packageVersion("numDeriv")))
)
writeLines(environment_lines, "revision/round2/out/R_environment_round2.txt")
stopifnot(file.info("revision/round2/out/R_environment_round2.txt")$size > 0)

# First comparison. Use the 20 Python imputations with age knots fixed at the original 10th, 50th and 90th percentiles.
python_table_total <- readtab("same")
stopifnot(identical(sort(unique(python_table_total$mi)), 0:20))
stopifnot(all(tabulate(python_table_total$mi + 1L) == c(1810L, rep(1928L, 20L))))
age_knots <- knots3(input_table$age)
python_betas <- numeric(20)
python_variances <- numeric(20)

for (imputation_index in seq_len(20)) {
    completed_table <- python_table_total[python_table_total$mi == imputation_index, ]
    fit <- ordinal(mat(completed_table, age_knots), completed_table$functional_outcome)
    python_betas[imputation_index] <- fit$b[1]
    python_variances[imputation_index] <- fit$V[1, 1]
}

python_pool_table <- pool(python_betas, python_variances)
stopifnot(abs(python_pool_table$OR - 1.4907) < 0.00005)

# Second comparison. Exclude only admissions with missing values in the four laboratory variables.
complete_case_table <- input_table[complete.cases(input_table[, imputation_columns]), ]
complete_case_fit <- ordinal(mat(complete_case_table, age_knots), complete_case_table$functional_outcome)
complete_case_pool_table <- pool(complete_case_fit$b[1], complete_case_fit$V[1, 1])
stopifnot(abs(complete_case_pool_table$OR - 1.4519) < 0.00005)

# If mice is unavailable, save both comparison fits and leave the fresh R imputation results missing.
result_table_total <- data.frame(
    model   = c("R_mice", "Python_imputation", "complete_case"),
    n       = c(nrow(input_table), nrow(input_table), nrow(complete_case_table)),
    m       = c(20L, 20L, 1L),
    cOR     = c(NA_real_, python_pool_table$OR, complete_case_pool_table$OR),
    low     = c(NA_real_, python_pool_table$low, complete_case_pool_table$low),
    high    = c(NA_real_, python_pool_table$high, complete_case_pool_table$high),
    p       = c(NA_real_, python_pool_table$p, complete_case_pool_table$p),
    within  = c(NA_real_, python_pool_table$within, complete_case_pool_table$within),
    between = c(NA_real_, python_pool_table$between, complete_case_pool_table$between),
    status  = c("not_run", "completed", "completed")
)
write.csv(result_table_total, "revision/round2/out/r_mice.csv", row.names = FALSE, na = "")
saved_table <- read.csv("revision/round2/out/r_mice.csv")
stopifnot(nrow(saved_table) == 3, ncol(saved_table) == ncol(result_table_total))
stopifnot(identical(saved_table$model, result_table_total$model))

if (!requireNamespace("mice", quietly = TRUE)) stop("R package mice is not installed; two controls were saved")
library(mice)

# Impute only the four laboratory variables. Predictors include age, exposure, five-level outcome, monitoring and the original indicator variables.
dummy_columns <- grep("__", colnames(input_table), value = TRUE, fixed = TRUE)
imputation_fields <- c(imputation_columns, "age", "fever", "functional_outcome", "log_n_temp", dummy_columns)
imputation_table <- input_table[, imputation_fields]
imputation_methods <- rep("", ncol(imputation_table))
names(imputation_methods) <- colnames(imputation_table)
imputation_methods[imputation_columns] <- "norm"

predictor_matrix <- matrix(0L, nrow = ncol(imputation_table), ncol = ncol(imputation_table))
dimnames(predictor_matrix) <- list(colnames(imputation_table), colnames(imputation_table))
predictor_matrix[imputation_columns, ] <- 1L
diag(predictor_matrix) <- 0L

# Apply the same zero lower bound as in Python to platelet counts alone after normal regression draws in mice.
post <- rep("", ncol(imputation_table))
names(post) <- colnames(imputation_table)
post["platelets_first"] <- "imp[[j]][, i] <- pmax(0, imp[[j]][, i])"

imputation_result <- mice(
    data            = imputation_table,
    m               = 20,
    method          = imputation_methods,
    predictorMatrix = predictor_matrix,
    visitSequence   = imputation_columns,
    post            = post,
    maxit           = 20,
    printFlag       = FALSE,
    seed            = 20261210
)
stopifnot(imputation_result$m == 20)
if (!is.null(imputation_result$loggedEvents)) {
    logged_events_table <- imputation_result$loggedEvents
    write.csv(logged_events_table, "revision/round2/out/11_imputation_diagnostics.csv", row.names = FALSE)
    saved_events_table <- read.csv("revision/round2/out/11_imputation_diagnostics.csv")
    stopifnot(nrow(saved_events_table) == nrow(logged_events_table))
}

# Fit the same primary model with HC0 variances to every R imputation and both comparison samples.
r_betas <- numeric(imputation_result$m)
r_variances <- numeric(imputation_result$m)

for (imputation_index in seq_len(imputation_result$m)) {
    completed_table <- complete(imputation_result, imputation_index)
    stopifnot(!anyNA(completed_table[, imputation_columns]))
    stopifnot(all(completed_table$platelets_first >= 0))
    model_table <- input_table
    model_table[, imputation_columns] <- completed_table[, imputation_columns]
    fit <- ordinal(mat(model_table, age_knots), model_table$functional_outcome)
    r_betas[imputation_index] <- fit$b[1]
    r_variances[imputation_index] <- fit$V[1, 1]
}

r_pool_table <- pool(r_betas, r_variances)
result_table_total$cOR[1] <- r_pool_table$OR
result_table_total$low[1] <- r_pool_table$low
result_table_total$high[1] <- r_pool_table$high
result_table_total$p[1] <- r_pool_table$p
result_table_total$within[1] <- r_pool_table$within
result_table_total$between[1] <- r_pool_table$between
result_table_total$status[1] <- "completed"
write.csv(result_table_total, "revision/round2/out/r_mice.csv", row.names = FALSE, na = "")

saved_table <- read.csv("revision/round2/out/r_mice.csv")
stopifnot(nrow(saved_table) == 3, all(saved_table$status == "completed"))
stopifnot(all(is.finite(saved_table$cOR)), all(is.finite(saved_table$within)))
cat("R mice ", round(saved_table$cOR[1], 4), "; Python ", round(saved_table$cOR[2], 4),
    "; complete case ", round(saved_table$cOR[3], 4), "\n", sep = ""
)
