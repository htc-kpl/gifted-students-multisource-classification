"""Calculate test-fold metrics and summarize conditional permutation importance."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, recall_score, roc_auc_score)

def fold_metrics(y_true, y_pred, y_prob) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan,
        "ap": average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan,
        "sensitivity": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
    }

def aggregate_importance(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if df.empty:
        return df
    agg = pd.DataFrame({"delta_roc_auc_mean": df.mean(), "delta_roc_auc_sd": df.std(),
                        "n_folds_selected": df.notna().sum()})
    return agg.sort_values("delta_roc_auc_mean", ascending=False).reset_index(names="feature")
