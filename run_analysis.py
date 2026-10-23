"""Portable analysis entry point. Private inputs and outputs stay outside this repo."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from threadpoolctl import threadpool_limits

from tez_ml import config as C
from tez_ml import cv
from tez_ml.models import final_params
from tez_ml.preprocessing import FoldPreprocessor

REPO = Path(__file__).resolve().parent
TARGETS = list(C.TARGET_SETTINGS)
TOTALS = ['Vanderbilt_Toplam', 'BCDO_Toplam', 'Kaygi_Toplam',
          'OgrenciDEHB_Toplam', 'Mukemmeliyetcilik_Toplam']


def external_directory(path: str | Path) -> Path:
    """Resolve symlinks and reject the repository and all its descendants."""
    resolved = Path(path).expanduser().resolve()
    if resolved == REPO or REPO in resolved.parents:
        raise ValueError('Private input/output paths must be outside this repository.')
    return resolved


def load_analytic(directory: Path, target: str):
    """Preserve original column order and numeric precision; reject unexpected fields."""
    schema = json.loads((REPO/'docs/input_schema.json').read_text())
    dtypes = schema[target]['dtypes']
    input_path = (directory/f'{target}.csv').resolve()
    external_directory(input_path)
    df = pd.read_csv(input_path, float_precision='round_trip')
    if list(df.columns) != list(dtypes) + ['target_label']:
        raise ValueError('Input columns/order must exactly match docs/input_schema.json plus target_label.')
    target_values = df.pop('target_label')
    if target_values.isna().any() or not target_values.isin([0, 1]).all():
        raise ValueError('Target values must be complete binary 0/1 labels.')
    y = target_values.to_numpy(dtype='int64')
    if len(np.unique(y)) != 2 or np.bincount(y).min() < C.OUTER_SPLITS:
        raise ValueError('Both classes need sufficient records for stratified folds.')
    df = df.astype(dtypes)
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError('The final analytic inputs must contain only finite, complete values.')
    return df, y


class FixedMask:
    def __init__(self, mask):
        self.mask = np.asarray(mask, dtype=bool)

    def transform(self, Z):
        return Z[:, self.mask]

    def get_support(self):
        return self.mask


class DemographicsRetained(FoldPreprocessor):
    """Keep all six nonconstant demographic indicators within the original budget."""
    def fit(self, X, y):
        budget = self.k_best
        self.k_best = None
        super().fit(X, y)
        Z = super().transform(X)
        names = list(self.feature_names_)
        continuous = self.is_continuous_.copy()
        demo = np.array([n.startswith(('Sinif_', 'Cinsiyet_')) for n in names])
        if demo.sum() != 6 or not np.array_equal(~demo, continuous):
            raise ValueError('This sensitivity analysis requires four grade and two sex indicators.')
        slots = budget - int(demo.sum())
        if not 0 < slots <= continuous.sum():
            raise ValueError('Invalid feature budget for the demographics-retained analysis.')
        candidates = np.where(~demo)[0]
        selector = SelectKBest(f_classif, k=slots).fit(Z[:, candidates], y)
        mask = demo.copy()
        mask[candidates[selector.get_support()]] = True
        self.selector_ = FixedMask(mask)
        self.feature_names_ = [n for n, keep in zip(names, mask) if keep]
        self.is_continuous_ = continuous[mask]
        self.k_best = budget
        self.anova_scores_ = dict(zip(np.array(names)[candidates], selector.scores_))
        return self


@contextmanager
def preprocessor_class(forced: bool):
    original = cv.FoldPreprocessor
    cv.FoldPreprocessor = DemographicsRetained if forced else FoldPreprocessor
    try:
        yield
    finally:
        cv.FoldPreprocessor = original


def plans(target: str):
    """H10 plus adviser-requested exploratory comparisons; no new tuning."""
    if target not in ['teacher_adhd', 'student_adhd']:
        raise ValueError('Pool comparisons were performed for teacher_adhd and student_adhd.')
    process = C.PROCESS_FEATURES_12 if target == 'teacher_adhd' else C.PROCESS_FEATURES_10
    k = C.TARGET_SETTINGS[target]['k_best']
    removed = 'BCDO_Toplam' if target == 'teacher_adhd' else 'Kaygi_Toplam'
    label = 'bcdo_cikarilmis' if target == 'teacher_adhd' else 'scas_cikarilmis'
    return {
        'tam_havuz': (C.FEATURE_POOLS[target], k, False),
        label: ([c for c in C.FEATURE_POOLS[target] if c != removed], k, False),
        'surec_demografi': (process+C.DEMOGRAPHICS, k, False),
        'yalniz_surec': (process, k, False),
        'yalniz_demografi': (C.DEMOGRAPHICS, None, False),
        'yalniz_sinif': (['Sinif'], None, False),
        'demografi_korunmus_surec': (process+C.DEMOGRAPHICS, k, True),
    }


def write_result(result: dict, destination: Path):
    """Export aggregates only, even to the external private output directory."""
    destination.mkdir(parents=True, exist_ok=True)
    result['summary'].to_csv(destination/'summary.csv', index=False)
    warning_counts = result['folds'].assign(has_warning=lambda d: d.fit_warnings.ne(''))
    warning_counts = warning_counts.groupby('model').has_warning.sum().reset_index(name='fits_with_warning')
    warning_counts.to_csv(destination/'fit_warning_counts.csv', index=False)
    for model, importance in result['importance'].items():
        if not importance.empty:
            importance.to_csv(destination/f'importance_{model}.csv', index=False)
    # predictions, student indices, probabilities, split membership, and small
    # confusion-matrix cells are deliberately never written by this entry point.


def run_main(directory: Path, output: Path, targets: list[str], permutation: bool):
    summaries = []
    for target in targets:
        print('main:', target, flush=True)
        X, y = load_analytic(directory, target)
        result = cv.run_repeated_cv(target, X[C.FEATURE_POOLS[target]], y,
            final_params(target), None, dict(C.TARGET_SETTINGS[target]),
            permutation=permutation, verbose=False)
        write_result(result, output/'main'/target)
        summaries.append(result['summary'].assign(target=target))
    pd.concat(summaries, ignore_index=True).to_csv(output/'main_summary.csv', index=False)


def run_pools(directory: Path, output: Path, targets: list[str]):
    for target in targets:
        X, y = load_analytic(directory, target)
        summaries, folds = [], []
        for pool, (columns, k, forced) in plans(target).items():
            print('pool:', target, pool, flush=True)
            settings = dict(C.TARGET_SETTINGS[target], k_best=k)
            with preprocessor_class(forced):
                result = cv.run_repeated_cv(target, X[columns], y, final_params(target), None,
                    settings, permutation=False, verbose=False)
            write_result(result, output/'pools'/target/pool)
            summaries.append(result['summary'].assign(target=target, pool=pool, candidates=len(columns)))
            folds.append(result['folds'].assign(pool=pool))
        pd.concat(summaries, ignore_index=True).to_csv(output/f'{target}_pool_summary.csv', index=False)
        fs = pd.concat(folds, ignore_index=True)
        deltas = []
        for pool in ['surec_demografi', 'demografi_korunmus_surec']:
            for model in final_params(target):
                a = fs[(fs.pool == pool) & (fs.model == model)].set_index('fold')
                b = fs[(fs.pool == 'yalniz_demografi') & (fs.model == model)].set_index('fold')
                for metric in ['roc_auc','macro_f1','balanced_accuracy']:
                    diff = a[metric]-b[metric]
                    deltas.append(dict(pool=pool, model=model, metric=metric,
                                       mean_delta=diff.mean(), sd_delta=diff.std(ddof=1)))
        pd.DataFrame(deltas).to_csv(output/f'{target}_paired_deltas.csv', index=False)


def run_grade_reference(directory: Path, output: Path):
    rows = []
    for target in TARGETS:
        X, y = load_analytic(directory, target)
        splitter = RepeatedStratifiedKFold(n_splits=C.OUTER_SPLITS, n_repeats=C.OUTER_REPEATS,
                                          random_state=C.TARGET_SETTINGS[target]['seed'])
        aucs = []
        for train, test in splitter.split(X, y):
            training = pd.DataFrame({'grade': X.Sinif.iloc[train].to_numpy(), 'label': y[train]})
            rates = training.groupby('grade').label.mean()
            scores = X.Sinif.iloc[test].map(rates).fillna(y[train].mean()).to_numpy()
            aucs.append(roc_auc_score(y[test], scores))
        rows.append(dict(target=target, folds=len(aucs), cv_auc_mean=np.mean(aucs),
                         cv_auc_sd=np.std(aucs, ddof=1)))
    pd.DataFrame(rows).to_csv(output/'grade_reference.csv', index=False)


def run_correlations(directory: Path, output: Path):
    X, _ = load_analytic(directory, 'teacher_adhd')
    X[TOTALS].corr(method='pearson').to_csv(output/'pearson_correlations.csv', index_label='scale')


def environment():
    return {'python': platform.python_version(), **{p: importlib.metadata.version(p)
        for p in ['numpy','pandas','scipy','scikit-learn','threadpoolctl']}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', required=True, help='Private CSV directory outside repository')
    parser.add_argument('--output-dir', required=True, help='New output directory outside repository')
    parser.add_argument('--analysis', choices=['all','main','pools','grade','correlations'], default='all')
    parser.add_argument('--target', choices=TARGETS, help='Restrict main or pool analyses to one target')
    parser.add_argument('--permutation', action='store_true', help='Compute 10-repeat held-out importance for main models')
    args = parser.parse_args()
    directory, output = external_directory(args.input_dir), external_directory(args.output_dir)
    if not directory.is_dir():
        parser.error('The private input directory does not exist.')
    if output == directory or directory in output.parents or output in directory.parents:
        parser.error('Input and output directories must be separate, non-overlapping paths.')
    if output.exists() and any(output.iterdir()):
        parser.error('Use a new or empty output directory to avoid mixing analysis versions.')
    if args.analysis == 'pools' and args.target not in [None,'teacher_adhd','student_adhd']:
        parser.error('Pool analyses are available only for teacher_adhd and student_adhd.')
    output.mkdir(parents=True, exist_ok=True)
    (output/'environment.json').write_text(json.dumps(environment(), indent=2)+'\n')
    targets = [args.target] if args.target else TARGETS
    with threadpool_limits(limits=1):
        if args.analysis in ['all','main']:
            run_main(directory, output, targets, args.permutation)
        if args.analysis in ['all','pools']:
            pool_targets = [t for t in targets if t in ['teacher_adhd','student_adhd']]
            run_pools(directory, output, pool_targets)
        if args.analysis in ['all','grade']:
            run_grade_reference(directory, output)
        if args.analysis in ['all','correlations']:
            run_correlations(directory, output)
    print('Completed. Outputs remain outside the repository.', flush=True)


if __name__ == '__main__':
    main()
