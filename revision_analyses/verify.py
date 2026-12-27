"""Consistency checks for private, recomputed outputs."""
import numpy as np
import pandas as pd

from .comparisons import summarize
from .nested import MODELS

KEYS = ["target", "pool"]
METRICS = ["roc_auc", "macro_f1", "ap", "sensitivity", "specificity"]


def close(left, right):
    if not np.allclose(left, right, rtol=0, atol=1e-10):
        raise ValueError("Inconsistent summary statistics.")


def verify(directory, include_items=False):
    for name, size in (("nested", 375), ("restricted", 250)):
        folds = pd.read_csv(directory / f"{name}_folds.csv")
        summary = pd.read_csv(directory / f"{name}_summary.csv").set_index(KEYS).sort_index()
        assert len(folds) == size and not folds.duplicated(KEYS + ["repeat", "fold"]).any()
        per_repeat = folds.groupby(KEYS + ["repeat"])
        assert per_repeat.size().eq(5).all()
        assert folds.groupby(KEYS).size().eq(25).all()
        assert per_repeat.positive.sum().groupby(level="target").nunique().eq(1).all()
        inner = folds[["inner_" + model for model in MODELS]].to_numpy()
        assert np.isfinite(inner).all()
        assert np.array_equal(np.array(MODELS)[inner.argmax(axis=1)], folds.selected)
        close((folds.roc_auc + folds.macro_f1) / 2, folds.composite)
        means = folds.groupby(KEYS)[METRICS].mean()
        assert means.index.equals(summary.index)
        close(means, summary[METRICS])
        if name == "nested":
            reps = per_repeat[METRICS].mean()
            stored = pd.read_csv(directory / "nested_repeats.csv")
            close(reps, stored.set_index(KEYS + ["repeat"]).sort_index()[METRICS])
            for metric in ("roc_auc", "macro_f1"):
                for operation in ("min", "max"):
                    close(reps.groupby(level=KEYS)[metric].agg(operation),
                          summary[f"{metric}_{operation}"])
            wins = pd.crosstab([folds.target, folds.pool], folds.selected)
            close(wins.reindex(columns=MODELS, fill_value=0), summary[MODELS])
    cutoffs = pd.read_csv(directory / "fixed" / "training_cutoffs.csv")
    assert cutoffs.target.nunique() == 5 and cutoffs.valid_folds.between(1, 25).all()
    if include_items:
        counts = pd.read_csv(directory / "item_checks.csv")
        assert (counts.both_positive + counts.only_original == counts.original_positive).all()
        assert (counts.both_positive + counts.only_alternative == counts.alternative_positive).all()
        assert (counts.original_positive + counts.only_alternative + counts.neither == counts.n).all()
    folder = directory / "comparisons"
    series = pd.read_csv(folder / "comparison_folds.csv")
    for name, frame in summarize(directory, series).items():
        pd.testing.assert_frame_equal(frame, pd.read_csv(folder / (name + ".csv")),
                                      rtol=0, atol=2e-9)
