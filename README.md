# Information sources in scale-based classification of gifted students

Analysis code and selected cohort-level results accompanying a thesis-derived
manuscript by Hatice Küpeli, İbrahim Kuru, and Kerim Kürşat Çevik.
**Base release 1.1.0 · 27 December 2026**

This working copy adds the cut-off analyses for the 28 December manuscript.

**No participant-level data are distributed.** This is a code-and-aggregate-results
release, not an anonymized student dataset. Original data are required to
reproduce the empirical estimates; they are not downloaded by any script.

Türkçe açıklamalar: [README_TR.md](README_TR.md).

## Revision analyses

The [supplementary analysis code](revision_analyses/README.md) covers nested
cross-validation, the same-source ranking, alternative cut-offs, resampling,
continuous scores and grade restrictions. Table 4 reports performance after
algorithm selection within the training data. Tables 5–8 describe the initial
fixed-model comparison. The [separate cut-off analysis](revision_analyses/README.md#tables-a26-and-a27)
compares the original rules with one-dimensional two-cluster K-means. It
examines label stability (A26) and ranks continuous ridge predictions against
both sets of labels (A27).

The supplementary analyses are distributed as code only. The results directory
retains the public summaries from the original study.

## Contents

| Path | Purpose |
|---|---|
| `run_analysis.py` | Fixed main analyses, pool comparisons, grade reference, correlations |
| `revision_analyses/` | Methods for Tables 4, 5, 8 and A21–A27 |
| `tez_ml/` | Models, fold preprocessing, resampling, evaluation, process summaries, alpha |
| `results/` | Selected cohort-level performance, importance, correlation and reliability summaries |
| `docs/METHODS.md` | Evaluation design and interpretation |
| `docs/VARIABLE_DICTIONARY.md` | Feature definitions and private-input contract |
| `docs/input_schema.json` | Column order and dtypes only; no participant records |
| `docs/PRIVACY.md` | Public-release boundaries and data-access statement |
| `tests/` | Tests using artificial fixtures created in memory |
| `check_release.py`, `PUBLIC_MANIFEST.json` | Check exact public file membership and content integrity |
| `CITATION.cff` | Citation metadata for this code release |

## Installation and checks

The supplementary analyses were checked with Python 3.12.16. The original
release used Python 3.12.14 and the thesis reported Python 3.12.3. The files
in `results/` retain the original verification environment. Use a clean
checkout and the dependencies in `requirements.txt`.

```bash
python -m venv .venv
# Activate the environment using the command appropriate for your operating system.
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B check_release.py
```

## Reproduction by authorized researchers

Private inputs are five CSV files, named `teacher_adhd.csv`, `teacher_bcdo.csv`,
`anxiety.csv`, `student_adhd.csv`, and `perfectionism.csv`. Each contains the
25 predictor columns in `docs/input_schema.json`, followed by `target_label`.
They must be prepared and accessed under the original research permissions.
Private row order must match the analytical source used for the reported splits.
No row-order identifiers, participant names, or input fingerprints are published.

**Both input and output directories must be outside this repository.** The
entry point rejects paths within the repository, resolves symlinks, and requires
a new or empty output directory. Use your own absolute paths, for example:

```bash
python -B run_analysis.py --input-dir /secure/private_inputs --output-dir /secure/new_results --analysis all --permutation
```

Individual commands:

```bash
python -B run_analysis.py --input-dir /secure/private_inputs --output-dir /secure/main_run --analysis main
python -B run_analysis.py --input-dir /secure/private_inputs --output-dir /secure/teacher_run --analysis pools --target teacher_adhd
python -B run_analysis.py --input-dir /secure/private_inputs --output-dir /secure/student_run --analysis pools --target student_adhd
python -B run_analysis.py --input-dir /secure/private_inputs --output-dir /secure/grade_run --analysis grade
python -B run_analysis.py --input-dir /secure/private_inputs --output-dir /secure/correlation_run --analysis correlations
```

`--permutation` enables 10 held-out permutations per selected feature for main
models. It does not change fitting or predictions. The CLI exports aggregates
only: no student-level predictions, probabilities, split membership or fitted
models. Low-level functions calculate predictions in memory for evaluation.
Reliability is available through `run_reliability.py` and the pure function
`tez_ml.reliability.cronbach_alpha`; it requires private, already scored complete
item matrices. See the variable dictionary for the private item-file contract.
Item responses and scale question text are not included.

Results generated later are **not automatically approved for public release**.
Keep them outside the repository and review them before sharing. The manifest
checks this fixed release; it is not a legal anonymization test.

## Scope and interpretation

Five scale-based targets were evaluated in one research cohort. Labels are
operational research categories, not clinical diagnoses. Teacher attention and
behavior includes the full 28-item Vanderbilt symptom total, not only core ADHD.
BCDO is a separate teacher-reported construct. The analyses describe associations
with information sources; they do not isolate a causal rater effect or quantify
method variance separately from trait relationships.

The initial evaluation used fixed configurations with five repeats of stratified
five-fold cross-validation. The nested analysis added three inner folds for
algorithm selection in each outer training set. Fold standard deviations are descriptive,
not confidence intervals. Sensitivity analyses were exploratory and not
preregistered. For the fixed models, see [Methods](docs/METHODS.md).
For inner selection and sensitivity analyses, see [Revision analyses](revision_analyses/README.md).

## Data and materials access

Real student data, including pseudonymized analytical inputs, are not released
because this research concerns children and sensitive assessment information.
This repository provides analysis code, a variable dictionary and selected
cohort-level summaries. It does not promise unrestricted or on-request access
to private data. Full scale forms and proprietary platform materials are not
redistributed. Code review and artificial-fixture tests can be run without data;
empirical replication requires separately authorized access to the original data.

Please use `CITATION.cff` when citing this code. The respective rights holders
retain their rights. This repository does not grant an additional software license.
