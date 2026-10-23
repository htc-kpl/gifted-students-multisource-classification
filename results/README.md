# Selected cohort-level results

These are aggregate numerical summaries, not a student dataset. They use the
fixed environment in `environment.json`. Values are kept at numerical precision
for verification; manuscript rounding can be applied when reporting them.

| File | Content |
|---|---|
| main_model_summary.csv | Five fixed models for each of five targets; 25 rows |
| teacher_adhd_pool_summary.csv | Seven teacher-target input pools × five models; 35 rows |
| student_adhd_pool_summary.csv | Seven student-target input pools × five models; 35 rows |
| teacher_adhd_paired_deltas.csv | Same-algorithm process-pool minus demography-only differences |
| student_adhd_paired_deltas.csv | Same-algorithm process-pool minus demography-only differences |
| grade_reference.csv | Training-grade-rate reference evaluated in held-out folds |
| pearson_correlations.csv | Five-scale total-score Pearson matrix |
| leader_permutation_importance.csv | Importance and selection frequency for each target's composite leader |
| cronbach_alpha.csv | Raw alpha for 15 scale totals/subscales; no item responses |
| fit_warning_counts.csv | Counts of fitting warnings by target, pool and model |
| environment.json | Numeric reproduction environment |

`svm`=SVM, `dt`=decision tree, `rf`=random forest, `mlp`=multilayer perceptron,
`gb`=scikit-learn gradient boosting. Teacher target key `teacher_adhd` refers to
attention **and behavior**, as defined in the variable dictionary.

In summary tables, `roc_auc`, `macro_f1`, `balanced_accuracy`, `accuracy`,
`sensitivity`, `specificity` and `pr_auc` are means of fold scores. The `pr_auc`
field uses scikit-learn **average precision**, not trapezoidal PR integration.
`*_sd` fields are sample SDs across the same 25 overlapping folds. Composite
weights are 0.5 ROC-AUC and 0.5 macro-F1. Paired delta SDs are descriptive.

Pool names: `tam_havuz`=full; `bcdo_cikarilmis`=without BCDO total;
`scas_cikarilmis`=without anxiety total; `surec_demografi`=process+demography;
`yalniz_surec`=process only; `yalniz_demografi`=demography only;
`yalniz_sinif`=grade only; `demografi_korunmus_surec`=all demographic indicators
retained, with process selection inside the original total encoded-column budget.
`candidates` is the number of variables **before** one-hot encoding, not the
number of selected columns.

For permutation importance, `delta_roc_auc_mean` averages only folds where a
feature was selected, `delta_roc_auc_sd` is the across-fold SD, and
`n_folds_selected` is the selection count out of 25. Negative importance values
are retained. Importance among correlated features is not an independent effect.

The grade reference is an empirical training-rate ranking, separate from the
MLP or other grade-only model. Below-chance held-out values are reported as
obtained. No fold-level rows, individual probabilities, target-overlap tables,
demographic subgroup cells or confusion-matrix cells are distributed here.

Fitting warnings are preserved as counts for transparency; model settings were
not retuned for this public release. The cohort is not an independent external
validation sample, and these outputs are not clinical or deployment validation.
