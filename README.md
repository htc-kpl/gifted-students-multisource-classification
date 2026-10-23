# Information sources in scale-based classification of gifted students

Analysis code and selected cohort-level results accompanying a thesis-derived
manuscript by Hatice Küpeli, İbrahim Kuru, and Kerim Kürşat Çevik.
Public code release: **23 October 2026, version 1.0.0**.

**No participant-level data are distributed.** This is a code-and-aggregate-results
release, not an anonymized student dataset. Original data are required to
reproduce the empirical estimates; they are not downloaded by any script.

Türkçe açıklamalar: [README_TR.md](README_TR.md).
Direct GitHub upload: [GITHUB_YUKLEME.md](GITHUB_YUKLEME.md).

## Contents

| Path | Purpose |
|---|---|
| `run_analysis.py` | Fixed main analyses, pool comparisons, grade reference, correlations |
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

Tested with **Python 3.12.14**; numeric dependencies are pinned in `requirements.txt`.
The thesis reported Python 3.12.3. The public frozen numerical results use the
later verification environment; old output variants are not mixed into this release.
Matplotlib is not needed for these numerical scripts; manuscript artwork is not included.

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

Main evaluation uses fixed recorded parameters and repeated stratified 5-fold
cross-validation with five repeats. Fold standard deviations are descriptive,
not confidence intervals. Sensitivity analyses were exploratory and not
preregistered. Full methods, budgets and seeds are documented in `docs/METHODS.md`.

## Data and materials access

Real student data, including pseudonymized analytical inputs, are not released
because this research concerns children and sensitive assessment information.
This repository provides analysis code, a variable dictionary and selected
cohort-level summaries. It does not promise unrestricted or on-request access
to private data. Full scale forms and proprietary platform materials are not
redistributed. Code review and artificial-fixture tests can be run without data;
empirical replication requires separately authorized access to the original data.

Please use `CITATION.cff` when citing this code. No manuscript DOI or final
repository URL is asserted in this release. No software license granting
additional reuse rights has been assigned here; those rights remain with the
respective rights holders.
