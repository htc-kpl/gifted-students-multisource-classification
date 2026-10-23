"""Performans ölçütleri, bileşik seçim ölçütü, öğrenci düzeyi uzlaşı karışıklık
matrisi ve permütasyon öznitelik önemi."""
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
        "pr_auc": average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan,
        "sensitivity": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
    }


def composite(row: pd.Series | dict, weights: dict) -> float:
    return float(sum(w * float(row[m]) for m, w in weights.items()))


def summarize_folds(df_folds: pd.DataFrame) -> pd.DataFrame:
    """Kat metriklerini modele göre ortalama ± SS olarak özetler."""
    metrics = ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "pr_auc", "sensitivity", "specificity"]
    g = df_folds.groupby("model")[metrics]
    mean, std = g.mean(), g.std()
    out = mean.copy()
    for m in metrics:
        out[f"{m}_sd"] = std[m]
    return out.reset_index()


def consensus_confusion(pred_records: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """Her öğrencinin tekrarlar arası kat-dışı tahminlerini çoğunluk oyu ile tek sınıfa
    indirger; her öğrenci matriste bir kez sayılır (n = 135)."""
    rows = []
    for model, g in pred_records.groupby("model"):
        votes = g.groupby("student_index")["y_pred"].mean()
        cons = (votes >= 0.5).astype(int).reindex(range(len(y))).fillna(0).astype(int).values
        tn, fp, fn, tp = confusion_matrix(y, cons, labels=[0, 1]).ravel()
        rows.append({"model": model, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                     "sensitivity": tp / (tp + fn) if (tp + fn) else np.nan,
                     "specificity": tn / (tn + fp) if (tn + fp) else np.nan})
    return pd.DataFrame(rows)


def permutation_importance_fold(model, X_test: np.ndarray, y_test: np.ndarray,
                                feature_names: list[str], rng: np.random.Generator, n_repeats: int = 10) -> dict:
    """Test katında her öznitelik sütununu karıştırıp ROC-AUC'daki azalmayı ölçer."""
    if len(np.unique(y_test)) < 2:
        return {}
    base = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    out = {}
    for j, name in enumerate(feature_names):
        drops = []
        for _ in range(n_repeats):
            Xp = X_test.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - roc_auc_score(y_test, model.predict_proba(Xp)[:, 1]))
        out[name] = float(np.mean(drops))
    return out


def aggregate_importance(records: list[dict]) -> pd.DataFrame:
    """Katlar arası permütasyon önemlerini ortalar (öznitelik seçilmediği katlarda yok sayılır)."""
    df = pd.DataFrame(records)
    if df.empty:
        return df
    agg = pd.DataFrame({"delta_roc_auc_mean": df.mean(), "delta_roc_auc_sd": df.std(),
                        "n_folds_selected": df.notna().sum()})
    return agg.sort_values("delta_roc_auc_mean", ascending=False).reset_index(names="feature")
