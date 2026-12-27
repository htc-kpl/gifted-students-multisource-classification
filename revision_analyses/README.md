# Supplementary analyses

The scripts implement the supplementary analyses for five scale-based outcomes.
They use the original research definitions and the same order of records as the
fixed-model comparison. Inferences concern concurrent scale scores in one cohort.

## Manuscript tables

| Table | Analysis | Local output |
|---|---|---|
| 8 | Nested selection by input pool and a simple ranking with other scores from the same informant | `nested_summary.csv`, `comparisons/table8_ranking.csv` |
| A21 | Full-pool model with and without minority resampling | `comparisons/A21_resampling.csv` |
| A22 | Scores relabeled using cut-offs computed in each outer training set | `fixed/training_cutoffs.csv` |
| A23 | Ridge regression with equal numbers of scale totals from each source | `continuous/continuous_equal_contrasts.csv` |
| A24 | Nested selection within restricted grade groups | `restricted_summary.csv` |
| A25 | Change in mean absolute error after adding ten process indicators | `comparisons/A25_tasks.csv` |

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
