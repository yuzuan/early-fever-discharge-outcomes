# Run from the repository root with public model summaries only. No clinical records are required.
root <- "verification"
read_summary <- function(filename) read.csv(file.path(root, filename), stringsAsFactors = FALSE)
models <- read_summary("reference.csv")
fits <- read_summary("imputation_estimates.csv")
cc <- read_summary("complete_case.csv")
stopifnot(identical(models$model, c("Python", "R_refit", "R_fresh", "R_complete")),
          all(models$n == c(1928, 1928, 1928, 1810)),
          all(models$m == c(20, 20, 20, 1)), nrow(fits) == 60, nrow(cc) == 1,
          identical(cc$model, "R_complete"), setequal(unique(fits$model), models$model[1:3]))

# Pool log odds ratios and robust variances, then transform the confidence limits to the odds ratio scale.
combine <- function(x) {
    m <- nrow(x)
    stopifnot(m >= 1, all(is.finite(x$log_cOR)), all(is.finite(x$robust_se)), all(x$robust_se > 0))
    estimate <- mean(x$log_cOR)
    within <- mean(x$robust_se^2)
    between <- if (m > 1) var(x$log_cOR) else 0
    added <- (1 + 1 / m) * between
    df <- if (added > 0) (m - 1) * (1 + within / added)^2 else Inf
    halfwidth <- qt(0.975, df) * sqrt(within + added)
    exp(estimate + c(0, -halfwidth, halfwidth))
}

for (i in seq_len(nrow(models))) {
    ref <- models[i, ]
    x <- if (ref$m == 1) cc else fits[fits$model == ref$model, ]
    stopifnot(nrow(x) == ref$m)
    if (ref$m > 1) stopifnot(identical(sort(x$imputation), seq_len(ref$m)))
    observed <- combine(x)
    expected <- c(ref$cOR, ref$lower, ref$upper)
    if (max(abs(observed - expected)) > 1e-8) stop("Mismatch for ", ref$model)
    cat(sprintf("%-12s  n=%d  m=%2d  cOR %.4f  (95%% CI %.4f to %.4f)\n",
                ref$model, ref$n, ref$m, observed[1], observed[2], observed[3]))
}
cat("All four aggregate comparisons passed. No patient records were accessed.\n")
