# Validation

## Supplementary analyses · 27 December 2026

The supplementary procedures were rerun in Python 3.12.16 with the dependencies
listed in the root requirements file. The rerun used the separately held research
data. The revised command accepts ordered item columns in two CSV files instead
of reading the original spreadsheets. We checked the following outputs locally.

- Five targets, three input pools and 25 outer splits yielded 375 evaluations.
- Two input pools and the grade restrictions yielded 250 further evaluations.
- The ranking, resampling, score-rule and continuous-score calculations were
  compared with the original supplementary analysis outputs.

All 26 output tables matched the earlier calculations byte for byte after
matching filenames to the revised table numbers. These files remain private.
The comparison checks implementation consistency within the study. It provides
no independent cohort validation.

The test suite uses artificial fixtures and temporary directories. It checks
that inner validation uses only outer training observations, source exclusions
are applied correctly and the command rejects repository paths, unexpected
input columns and existing destinations.

## Fixed models · 23 October 2026

- The public numerical entry point was run on the separately held private
  final analytical inputs, without changing participant records or labels.
- All five main targets and all five models were rerun (625 fits).
- All seven teacher-target and seven student-target pools were rerun (1,750 fits).
- Held-out permutation importance was rerun for the five composite leaders
  (125 fits, with ten shuffles per selected feature).
- Current main summaries, original H10 summaries and the latest additional
  pool comparisons matched the corresponding previously checked current
  numerical results within absolute tolerance 1e-12 for the compared metrics.
- The five training-only grade references and the full-cohort Pearson matrix
  were recalculated. The Pearson matrix matched the supplied H12 matrix.
- Fifteen raw alpha coefficients were recalculated from private complete item
  responses and matched the previously checked alpha results within 1e-12.
- Sixteen tests with artificial fixtures passed, covering training-only
  preprocessing, categorical-preserving resampling, the retained-demography
  budgets, external-path guards including symlinks, aggregate-only exporting,
  alpha calculation, source-relationship utilities and release-file checks.
- The release includes fitting-warning counts. Existing fixed configurations
  were retained rather than tuned to remove those warnings.

Private inputs, individual predictions, fitted models and split memberships
were not included in this release. The release file set was checked separately
for private names, source-data fingerprints, unreviewed file types and row-level
CSV fields. Checksums in `PUBLIC_MANIFEST.json` concern public files only.

These checks establish the scope and numerical consistency of this release;
they are not an independent scientific validation or legal certification.
