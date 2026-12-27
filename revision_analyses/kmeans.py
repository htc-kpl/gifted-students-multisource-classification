"""Reproduce the exploratory cut-off comparisons in Tables A26 and A27."""
import argparse
import os
import sys
from pathlib import Path
from typing import NamedTuple

from . import binary, continuous_scores as scores
from .core.config import TARGET_SETTINGS
from .storage import locations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class Split(NamedTuple):
    cutoff: int
    lower_center: float
    upper_center: float
    lower_max: int
    upper_min: int
    optima: int


def two_means(values):
    """Find the global one-dimensional two-means split for integer scores."""
    a = np.asarray(values)
    if (a.ndim != 1 or a.dtype.kind not in "iuf" or not np.isfinite(a).all()
            or not np.equal(a, np.floor(a)).all()):
        raise ValueError("Expected a vector of finite integer scores.")
    x = sorted(map(int, a))
    n, total, left = len(x), sum(x), 0
    best, divisor, ties = -1, 1, 0
    for i in range(1, n):
        left += x[i - 1]
        if x[i - 1] == x[i]:
            continue
        # Maximizing between-group SS minimizes within-group SS. Compare
        # fractions using Python integers, omitting the common factor 1/n.
        num, den = (n * left - i * total) ** 2, i * (n - i)
        difference = num * divisor - best * den
        if difference > 0:
            best, divisor, ties = num, den, 1
            k, low = i, left
        elif difference == 0:
            ties += 1  # Retain the first (lowest) optimal split.
    if not ties:
        raise ValueError("Two-means requires at least two distinct scores.")
    m, high = n - k, total - low
    # Round the exact midpoint upward. Equality enters the upper group.
    cutoff = -(-(low * m + high * k) // (2 * k * m))
    assert x[k - 1] < cutoff <= x[k]
    return Split(cutoff, low / k, high / m, x[k - 1], x[k], ties)


def cutoffs(key, x):
    return binary.cutoff(key, x), two_means(x).cutoff


def label_folds(key, x, reference, alternative):
    """A22 stratification and seeds. Estimate both rules on training scores."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5,
                                 random_state=TARGET_SETTINGS[key]["seed"])
    rows = []
    for i, (train, test) in enumerate(cv.split(x, reference)):
        a, b = cutoffs(key, x[train])
        original, kmeans = x[test] >= a, x[test] >= b
        rows.append(dict(
            target=key, repeat=i // 5 + 1, fold=i % 5 + 1,
            original_cutoff=a, kmeans_cutoff=b,
            original_upper=original.sum(), kmeans_upper=kmeans.sum(),
            original_changed=(original != reference[test]).sum(),
            kmeans_changed=(kmeans != alternative[test]).sum(),
            rules_differ=(original != kmeans).sum(),
        ))
    return pd.DataFrame(rows)


def threshold_tables(frame):
    """A26 full-sample groups, bootstrap ranges and held-out label stability."""
    n = len(frame)
    draws = np.random.default_rng(20261227).integers(0, n, size=(10_000, n))
    groups, frequencies, stability, folds = [], [], [], []
    for key, col, _, fixed, _ in scores.MEASURES:
        x = frame[col].to_numpy()
        assert binary.cutoff(key, x) == fixed
        split = two_means(x)
        initial, alternative = x >= fixed, x >= split.cutoff
        groups.append(dict(
            target=key, n=n, original_cutoff=fixed, original_upper=initial.sum(),
            kmeans_cutoff=split.cutoff, kmeans_upper=alternative.sum(),
            changed=(initial != alternative).sum(), moved_up=(~initial & alternative).sum(),
            moved_down=(initial & ~alternative).sum(), lower_center=split.lower_center,
            upper_center=split.upper_center, midpoint=(split.lower_center + split.upper_center) / 2,
            lower_max=split.lower_max, upper_min=split.upper_min,
            kappa=cohen_kappa_score(alternative, initial), optimal_splits=split.optima,
        ))
        held = label_folds(key, x, initial, alternative)
        folds.append(held)
        # Each bootstrap rule is applied back to the same original records.
        estimated = np.array([cutoffs(key, x[draw]) for draw in draws])
        for j, (rule, full) in enumerate([("original", initial), ("kmeans", alternative)]):
            cuts = estimated[:, j]
            changed = ((x[None, :] >= cuts[:, None]) != full).sum(axis=1)
            for value, count in zip(*np.unique(cuts, return_counts=True)):
                frequencies.append(dict(target=key, rule=rule, cutoff=value, frequency=count))
            q = np.quantile(cuts, [0.025, 0.5, 0.975], method="inverted_cdf")
            training = held[rule + "_cutoff"]
            stability.append(dict(
                target=key, rule=rule, p025=q[0], median=q[1], p975=q[2],
                mean_changed=changed.mean(), unchanged_fraction=(changed == 0).mean(),
                fold_min=training.min(), fold_max=training.max(),
                held_out_changed=held[rule + "_changed"].sum(),
                folds_without_upper=(held[rule + "_upper"] == 0).sum(),
                held_out_rules_differ=held.rules_differ.sum(),
            ))
    return {
        "A26_groups": pd.DataFrame(groups),
        "A26_stability": pd.DataFrame(stability),
        "A26_bootstrap": pd.DataFrame(frequencies),
        "A26_folds": pd.concat(folds, ignore_index=True),
    }


def ridge_metrics(features, y, train, test, original, kmeans):
    """Use one held-out score prediction per fit with both label definitions."""
    scaler = StandardScaler().fit(features[train])
    model = Ridge(alpha=10.0, solver="cholesky")
    model.fit(scaler.transform(features[train]), y[train])
    prediction = model.predict(scaler.transform(features[test]))

    def auc(labels):
        if np.unique(labels).size < 2:
            return np.nan
        return roc_auc_score(labels, prediction)

    return np.abs(prediction - y[test]).mean(), auc(original), auc(kmeans)


AUC_FIELDS = ["original_auc_same", "original_auc_other", "kmeans_auc_same", "kmeans_auc_other"]


def paired_summary(key, part):
    """Average AUC on the intersection of evaluable folds, MAE on all folds."""
    auc = part[AUC_FIELDS]
    paired = auc.dropna()
    if paired.empty:
        raise ValueError("No common folds with both classes.")
    return dict(
        target=key, mae_same=part.mae_same.mean(), mae_other=part.mae_other.mean(),
        common_folds=len(paired), **paired.mean().to_dict(),
        original_undefined=auc.original_auc_same.isna().sum(),
        kmeans_undefined=auc.kmeans_auc_same.isna().sum(),
    )


def ridge_tables(frame):
    """A27 reuses the unstratified splits and equal-sized pools of A23."""
    cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
    splits = list(cv.split(frame))
    cov = frame[scores.CATEGORICAL].to_numpy()
    results, folds = [], []
    for key, col, source, _, _ in scores.MEASURES:
        y = frame[col].to_numpy(float)
        pools = list(scores.equal_pools(col, source))
        assert pools[0][0] == "same" and all(col not in cols for _, cols in pools)
        rows = []
        for i, (train, test) in enumerate(splits):
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cov[train])
            coded = enc.transform(cov)
            a, b = cutoffs(key, y[train])
            original, kmeans = y[test] >= a, y[test] >= b
            metrics = []
            for _, columns in pools:
                features = np.column_stack((frame[columns].to_numpy(float), coded))
                metrics.append(ridge_metrics(features, y, train, test, original, kmeans))
            # For teacher outcomes average the three other-source metrics.
            same, other = metrics[0], np.mean(metrics[1:], axis=0)
            rows.append(dict(
                target=key, repeat=i // 5 + 1, fold=i % 5 + 1,
                original_cutoff=a, kmeans_cutoff=b,
                original_upper=original.sum(), kmeans_upper=kmeans.sum(),
                mae_same=same[0], mae_other=other[0],
                original_auc_same=same[1], original_auc_other=other[1],
                kmeans_auc_same=same[2], kmeans_auc_other=other[2],
            ))
        part = pd.DataFrame(rows)
        results.append(paired_summary(key, part))
        folds.append(part)
    return {"A27_ridge": pd.DataFrame(results), "A27_folds": pd.concat(folds, ignore_index=True)}


def run(inputs, outputs):
    if not __debug__:
        raise ValueError("Run Python with assertions enabled.")
    data, dest, _ = locations(inputs, outputs)
    frame = scores.load(data)
    tables = {**threshold_tables(frame), **ridge_tables(frame)}
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, table in tables.items():
        table.to_csv(dest / (name + ".csv"), index=False, float_format="%.12g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Five private score matrices")
    parser.add_argument("--output-dir", type=Path, required=True, help="New private output directory")
    args = parser.parse_args()
    if os.name == "posix":
        os.umask(0o077)
    try:
        run(args.input_dir, args.output_dir)
    except Exception as exc:
        sys.exit(f"Analysis stopped ({type(exc).__name__}). Check paths, inputs and Python settings.")
    print("Cut-off analyses completed in restricted local storage.")


if __name__ == "__main__":
    main()
