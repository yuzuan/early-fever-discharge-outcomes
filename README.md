# Early fever and discharge outcomes

Analysis code for *Early fever and discharge outcomes after spontaneous intracerebral hemorrhage or traumatic intracranial injury: a retrospective cohort study*.

The primary analysis relates a recorded temperature of at least 38.3°C within 48 hours of hospital arrival to an ordered composite of discharge mobility, in-hospital death and hospice discharge. It includes 1,928 admissions with a recorded outcome in MIMIC-IV. The eICU-CRD analyses examine hospital death and discharge home separately.

[Version 1.0.0](https://github.com/yuzuan/early-fever-discharge-outcomes/releases/tag/v1.0.0) contains the analysis scripts, documentation and model summaries for the revised manuscript.

## Check the primary results without clinical data

From the repository root, run the following command with base R.

```sh
Rscript --vanilla verification/check_results.R
```

The script pools the model-level log odds ratios and robust variances from each set of 20 imputations using Rubin’s rules. It also checks the complete-case estimate. All four estimates and confidence limits must match the stored reference values to within 0.00000001. No download, patient identifiers or database login are needed for this check.

| Fit | Admissions | Common odds ratio | 95% confidence interval |
|---|---:|---:|---:|
| Original Python fit | 1,928 | 1.4902 | 1.1261–1.9721 |
| R refit of Python imputations | 1,928 | 1.4907 | 1.1265–1.9727 |
| R fit after fresh imputation with mice | 1,928 | 1.4935 | 1.1283–1.9768 |
| R complete-case fit | 1,810 | 1.4519 | 1.0895–1.9349 |

These checks cover the arithmetic behind the primary estimates. All fits use the same underlying cohort. Assessing cohort selection, clinical labels or the model fits themselves requires authorized access to the underlying records.

## Find an analysis

| Question | Source |
|---|---|
| Who entered the 48-hour cohort? | [Cohort construction](ich_early_fever_function/scripts/01_build.py) |
| How were the exposure, covariates, imputations, main model and external analyses specified? | [Python models](ich_early_fever_function/scripts/02_models.py) and [statistical functions](shared_utils/scripts) |
| What happens when the analysis is restricted to survivors discharged without hospice? | [Four-level mobility analysis](ich_early_fever_function/scripts/06_posthoc_survivors.py) |
| How was the primary model checked in R? | [R refitting and variance estimation](ich_early_fever_function/revision/independent.R), [pre-imputation export](ich_early_fever_function/revision/round2/10_export_preimputation_data.py) and [independent imputation in R](ich_early_fever_function/revision/round2/11_independent_imputation_and_primary_model.R) |
| How were the temperature threshold, measurement frequency, exposure window and diagnosis examined? | [Sensitivity models](ich_early_fever_function/revision/sensitivity.R), [splines](ich_early_fever_function/revision/spline.R) and [additional imputations](ich_early_fever_function/revision/targeted.py) |
| Where are the additional analyses of severity, infection and outcome definition? | [First set of analyses](ich_early_fever_function/revision) and [follow-up analyses](ich_early_fever_function/revision/round2) |
| Which checks compare the numerical results? | [Cross-checks on locally fitted models](ich_early_fever_function/revision/audit.py) and [public aggregate checks](verification) |

## Rerun models in a secure environment

See [Data inputs and execution order](REPRODUCING.md). The analysis uses MIMIC-IV v3.1, MIMIC-IV-Note v2.2 and eICU-CRD v2.0. The scripts start from preprocessed cohort tables or prepared analysis files. The repository does not include database harmonization or the initial derivation of clinical labels.

The public files contain code, documentation and model-level summaries. The study databases, individual records, clinical notes, completed imputation datasets and review worksheets are excluded. Keep any files derived from restricted records in an authorized private workspace. Do not include them in issues or pull requests.
