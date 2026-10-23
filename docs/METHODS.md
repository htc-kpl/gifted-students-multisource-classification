# Analysis specification

## Targets and fixed main evaluation

All five targets are scale-derived research categories. The analytical cohort
has 135 participants; none are released as records. Target exclusion is applied
before modeling: the target scale's items, subscales and total do not enter its
own predictor pool. Other scales may carry related information or share an
informant. This is evaluated descriptively, not as a causal decomposition.

| Target key | Interpretation | Candidate variables | Selected encoded columns | Scaling | Balancing | Seed |
|---|---|---:|---:|---|---|---:|
| teacher_adhd | Teacher attention and behavior, Vanderbilt total | 18 | 10 | Robust | Gaussian jitter | 20260823 |
| teacher_bcdo | Teacher BCDO | 15 | 8 | Standard | Gaussian jitter | 42 |
| anxiety | Student anxiety total | 18 | 8 | Robust | Gaussian jitter | 42 |
| student_adhd | Student ADHD self-report total | 19 | 8 | Robust | Gaussian jitter | 42 |
| perfectionism | Student perfectionism total | 18 | 10 | Robust | Custom Borderline-SMOTE | 20260823 |

RepeatedStratifiedKFold uses five folds and five repeats. Preprocessing is fitted
on training rows only: numeric median/category mode safeguards, scaling of
continuous columns, one-hot encoding of grade and sex, zero-variance removal,
then ANOVA F selection. The final inputs have no missing values. Training-only
balancing follows selection. Evaluation rows are never balanced or used to fit
preprocessing. Categorical columns receive no Gaussian perturbation.

Gaussian jitter uses standard deviation 0.03 in scaled continuous space and
resamples the minority to majority size. The perfectionism sampler uses up to
five nearest neighbors, seeds minority observations whose neighborhood majority
fraction is at least 0.5 and below 1, interpolates continuous columns, and
copies the whole selected categorical block from the seed. It creates no
observations when no danger seeds exist. It is a custom adaptation, not an
assertion of canonical SMOTENC implementation.

Model parameters are fixed as recorded in `tez_ml.models.final_params`.
Five families: RBF SVM, decision tree, random forest, MLP and scikit-learn
GradientBoostingClassifier. SVM uses `probability=True`; SVM/tree/forest use
balanced class weights. Random forest uses one job. Other unspecified settings
follow scikit-learn 1.8.0. The historical search helpers remain available in
the core to document development; `run_analysis.py` does not invoke them and
does not claim nested validation of the reported fixed-setting estimates.

For fold index f=0,...,24, resampling seed=target seed+f; permutation
seed=target seed+100000+f. Model random_state=target seed. Numerical thread pools
are limited to one thread by the entry point. CSV reads use round-trip floating
precision and restore the recorded dtypes; preserve original private row order
for exact split reproduction. Reported metrics are means of the 25 held-out
fold metrics. Their sample SD uses ddof=1 and is descriptive, not a confidence
interval. Composite=0.5 ROC-AUC+0.5 macro-F1; leaders are descriptive selections
from the five models under this criterion.

## Girdi havuzları / pool comparisons

Teacher target: full18; without BCDO17; process+demography14; process12;
demography2; grade1; demographics-retained process+demography14.
The original selection budget is ten encoded columns. Demography-only and
grade-only keep all nonconstant encoded columns and skip ANOVA selection.
The retained-demography pool keeps all six indicators and selects four
process columns in each training fold, keeping ten columns in total.

Student ADHD target: full19; without anxiety total18; process+demography12;
process10; demography2; grade1; demographics-retained process+demography12.
Its selection budget is eight encoded columns; the retained-demography pool
keeps six indicators and selects two process columns. Other preprocessing,
models, seeds and evaluation splits remain unchanged. The student target and
forced-demography analyses are adviser-requested exploratory extensions after
the main results; they were not preregistered.

Paired differences compare each algorithm with itself on the same fold.
Their means and SDs describe sensitivity to input pools; no significance tests
or independence assumptions for the overlapping folds are introduced.

## Grade reference (H11)

For each target, compute positive rates by grade **in the training fold only**,
assign those rates to held-out students by grade, then average the 25 held-out
ROC-AUC values. If a held-out grade were unseen, the training overall rate
would be used. No balancing or model fitting is applied. Scores below 0.5 are
retained as obtained; they are not flipped. This reference is separate from
the fixed-model grade-only pool and does not measure the predictive value of
all demographic information.

## Correlations, importance and reliability

Pearson correlations describe associations among five totals using the common
complete cohort. Target-overlap calculations, when needed by an authorized
researcher, are elementary private comparisons; the small-cell tables are not
part of this public release. Held-out permutation importance is the mean
ROC-AUC reduction over ten shuffles. Cross-fold importance is averaged only
where the feature was selected and is accompanied by selection frequency.
Correlated predictors can share importance; it is not an independent effect.

Raw Cronbach alpha is computed on complete, scored item matrices with sample
variances. Constant items are retained. Current item groupings are documented
in `docs/reliability_item_keys.json`, without item text or responses. Alpha
does not establish age appropriateness, structural validity or form equivalence.
McDonald omega is not estimated. The public summary contains aggregate alpha
values only, with no individual item responses or total-score rows.

## Reproducibility boundary

This is a public code release, not a public empirical dataset. Selected
aggregate results were checked with the fixed numerical environment shown
in `results/environment.json`. Authorized reproduction requires the separately
held private analytical inputs. Use the current numerical summaries together;
older archived variants from different loading/environment conditions are not
bundled. No target definitions, participant records or model settings were
changed for packaging.
