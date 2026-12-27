# Supplementary analyses

The scripts implement the supplementary analyses for five scale-based outcomes.
They use the original research definitions and the same order of records as the
fixed-model comparison. Inferences concern concurrent scale scores in one cohort.

## Manuscript tables

Table numbers refer to the manuscript dated 28 December 2026. The ranking
file retains its original name for compatibility with existing runs. Its
results now belong to Table 4. Tables 6 and 7 use the pool comparisons from
`run_analysis.py`. All other paths below refer to the two local commands
documented here.

| Table | Analysis | Local output |
|---|---|---|
| 4 | Nested selection by input pool and a simple ranking using other scores from the same informant | `nested_summary.csv`, `comparisons/table8_ranking.csv` |
| 5 | Fixed full-pool leaders and permutation importance | `fixed/performance.csv`, `fixed/importance.csv` |
| 6 | Teacher target by input pool | `teacher_adhd_pool_summary.csv` |
| 7 | Student ADHD target by input pool | `student_adhd_pool_summary.csv` |
| 8 | Consensus errors of the fixed full-pool leaders | `fixed/consensus.csv` |
| A21 | Full-pool model with and without minority resampling | `comparisons/A21_resampling.csv` |
| A22 | Scores relabeled using cut-offs computed in each outer training set | `fixed/training_cutoffs.csv` |
| A23 | Ridge regression with equal numbers of scale totals from each source | `continuous/continuous_equal_summary.csv`, `continuous/continuous_equal_contrasts.csv` |
| A24 | Nested selection within restricted grade groups | `restricted_summary.csv` |
| A25 | Change in mean absolute error after adding ten process indicators | `comparisons/A25_tasks.csv` |
| A26 | Original and K-means groups, bootstrap stability and training-fold label changes | `A26_groups.csv`, `A26_stability.csv`, `A26_bootstrap.csv`, `A26_folds.csv` |
| A27 | Paired ROC-AUC from continuous predictions against both label definitions | `A27_ridge.csv`, `A27_folds.csv` |

The grade and source checks are in `grade_source.py`. The optional item analysis
in `item_check.py` compares alternative Vanderbilt and Barkley scoring rules.
It does not fit a new classification model.

## Running the checks

From the repository root, install the pinned dependencies and run the tests
using Python 3.12. The tests do not require access to study records.

```bash
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B check_release.py
python -B -m revision_analyses --help
python -B -m revision_analyses.kmeans --help
```

## Local analysis with authorized access

Use a restricted local environment. The five score matrices must match
[the input schema](../docs/input_schema.json) in column order and type, with
`target_label` as the final column. The matrices must have identical predictors
in identical row order. Files containing identifiers or extra columns are
outside the input specification.

Set `PRIVATE_MATRICES` to the directory holding the five files and
`NEW_PRIVATE_RESULTS` to a new directory outside the repository and the
input directory. Choose a new destination for every run. Keep assertions enabled.

```bash
python -B -m revision_analyses --input-dir "${PRIVATE_MATRICES:?}" --output-dir "${NEW_PRIVATE_RESULTS:?}" --jobs 4
```

For the item sensitivity checks, add `--items-dir "${PRIVATE_ITEMS:?}"` to
the same command. The corresponding directory must contain the two scored
files described in the [variable dictionary](../docs/VARIABLE_DICTIONARY.md),
`vanderbilt_items.csv` and `bcdo_items.csv`. Supply only the ordered item
columns. Source workbooks are unnecessary.

Output files include fold diagnostics, grade-restricted statistics and
intersections of score groups. Keep all outputs in restricted storage.
The command performs local arithmetic and consistency checks after fitting.

## Tables A26 and A27

Use this separate command for the cut-off analyses only. It takes the same
five restricted matrices in their original row order. Set
`NEW_PRIVATE_CUTOFF_RESULTS` to a fresh directory outside the checkout and
outside the input directory. No item files or previous output files are needed.

```bash
python -B -m revision_analyses.kmeans --input-dir "${PRIVATE_MATRICES:?}" --output-dir "${NEW_PRIVATE_CUTOFF_RESULTS:?}"
```

Keep all six output files in restricted storage. The tables contain local
aggregate diagnostics, including small counts. The program does not export
individual scores, predictions, labels, fold membership or trained models.

### A26 · Cut-offs and stability

For each scale, `two_means` sorts integer scores and compares every split
between distinct scores. It maximizes the between-group sum of squares,
equivalently minimizing within-group squared deviations. Exact integer
comparisons resolve ties in favor of the lowest split. The cut-off is the
ceiling of the midpoint of the two group means. A score at the cut-off
belongs to the upper group. A constant sample causes an explicit failure.

The original rule uses `binary.cutoff`. The student ADHD cut-off stays fixed
at 52 under that rule. The other original cut-offs and all two-means cut-offs
are re-estimated on each resample or training fold.

- `A26_groups.csv` compares the two full-sample groupings. Compute each
  upper-group percentage as 100 times its count divided by `n`.
- `A26_stability.csv` gives empirical 2.5th, 50th and 97.5th percentiles
  using the inverse empirical distribution function and the mean number
  reassigned. For each of 10,000 draws with replacement, the recomputed
  cut-off is applied to all original scores and compared with the full-sample
  labels of that same rule. The same draws are used across scales and rules
  (NumPy default generator, seed 20261227). `A26_bootstrap.csv` records
  cut-off frequencies. Resampling is at the student level and does not
  account for clustering by teacher.
- `A26_folds.csv` uses the five repeated stratified five-fold splits of A22.
  Stratification uses the original labels and the seeds in `core/config.py`.
  The column `held_out_changed` in the stability table adds changes over
  held-out evaluations, so a student can contribute more than once.

### A27 · ROC-AUC from ridge predictions

For each target, reproduce the A23 ridge fits with penalty 10, five repeats
of five unstratified folds (seed 42) and equal numbers of scale totals per
source. Fit the categorical encoder and standardization on training rows.
Derive both cut-offs on the training set and evaluate the same continuous
predictions against the two held-out label sets. The five binary classifiers
are not refitted. For teacher outcomes, average metrics from the three
separate student-score models within each fold.

`A27_folds.csv` leaves ROC-AUC blank for single-class folds.
`A27_ridge.csv` averages the four ROC-AUC values over their common set of
evaluable folds. The mean absolute errors use every fold. Changes in class
membership limit comparisons across rules. Neither the forced two-cluster
split nor the resulting ROC-AUC values establish a clinical threshold.

## Evaluation design

- **Nested models.** Five stratified folds are repeated five times. Each outer
  training set uses three inner folds to compare five fixed configurations.
  Each inner fit repeats preprocessing, feature selection and resampling.
  The criterion is the mean of ROC-AUC and macro-F1. Ties follow the order
  SVM, decision tree, random forest, multilayer perceptron, gradient boosting.
  The selected algorithm is refitted before evaluating the outer fold.
- **Input pools.** FULL retains all eligible predictors, NOSAME excludes the
  other scores from the target informant, and NODIG excludes task summaries.
  Selection runs separately for each pool on matched outer splits. The simple
  ranking uses the other teacher total or the mean of the two remaining student
  totals standardized on the training set. It produces no class decisions.
- **Sensitivity checks.** Thresholds estimated from training scores are applied
  to both parts of each original split. The student ADHD threshold is fixed.
  Fixed models are compared on the same evaluable folds. Grade restrictions
  use grades 2–4 for teacher targets and grades 4–5 for student targets.
  Grade cannot identify the individual rater.
- **Continuous scores.** Ridge regression uses a penalty of 10 and training-set
  scaling. Five repeats of five unstratified folds use seed 42. Each repetition
  contributes one mean absolute error from pooled out-of-fold predictions.
  Paired differences precede rounding.

The inner loop evaluates algorithm selection conditional on the existing
configurations, input pools and sampling rules. These analyses do not provide
external validation. Their results are sensitive to the operational definitions
of the targets.
