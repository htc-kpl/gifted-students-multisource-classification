"""Training-fold transformations, feature selection and class resampling."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from . import config as C

CATEGORICAL = ["Sinif", "Cinsiyet"]

class FoldPreprocessor:

    def __init__(self, scaler: str = "robust", k_best: int | None = 10):
        self.scaler_name = scaler
        self.k_best = k_best

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "FoldPreprocessor":
        self.num_cols_ = [c for c in X.columns if c not in CATEGORICAL]
        self.cat_cols_ = [c for c in X.columns if c in CATEGORICAL]

        self.num_imp_ = SimpleImputer(strategy="median").fit(X[self.num_cols_])
        Xn = self.num_imp_.transform(X[self.num_cols_])
        self.scaler_ = (RobustScaler() if self.scaler_name == "robust" else StandardScaler()).fit(Xn)
        Xn = self.scaler_.transform(Xn)

        if self.cat_cols_:
            self.cat_imp_ = SimpleImputer(strategy="most_frequent").fit(X[self.cat_cols_])
            Xc = self.cat_imp_.transform(X[self.cat_cols_])
            self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(Xc)
            Xc = self.ohe_.transform(Xc)
            cat_names = list(self.ohe_.get_feature_names_out(self.cat_cols_))
        else:
            Xc, cat_names = np.empty((len(X), 0)), []

        Z = np.hstack([Xn, Xc])
        names = list(self.num_cols_) + cat_names
        self.is_continuous_ = np.array([True] * len(self.num_cols_) + [False] * len(cat_names))

        keep = Z.std(axis=0) > 1e-12
        self.zero_var_mask_ = keep
        Z, names = Z[:, keep], [n for n, k in zip(names, keep) if k]
        self.is_continuous_ = self.is_continuous_[keep]

        k = min(self.k_best, Z.shape[1]) if self.k_best else Z.shape[1]
        self.selector_ = SelectKBest(f_classif, k=k).fit(Z, y)
        sel = self.selector_.get_support()
        self.feature_names_ = [n for n, s in zip(names, sel) if s]
        self.is_continuous_ = self.is_continuous_[sel]
        self.anova_scores_ = dict(zip(names, np.nan_to_num(self.selector_.scores_)))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Xn = self.scaler_.transform(self.num_imp_.transform(X[self.num_cols_]))
        if self.cat_cols_:
            Xc = self.ohe_.transform(self.cat_imp_.transform(X[self.cat_cols_]))
            Z = np.hstack([Xn, Xc])
        else:
            Z = Xn
        Z = Z[:, self.zero_var_mask_]
        return self.selector_.transform(Z)

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)

def gaussian_jitter(X: np.ndarray, y: np.ndarray, is_continuous: np.ndarray,
                    sigma: float = C.JITTER_SIGMA, rng: np.random.Generator | None = None):
    rng = rng or np.random.default_rng(0)
    minority = int(np.argmin(np.bincount(y, minlength=2)))
    idx_min = np.where(y == minority)[0]
    n_new = int((y != minority).sum() - len(idx_min))
    if n_new <= 0 or len(idx_min) == 0:
        return X, y
    base = X[rng.choice(idx_min, size=n_new, replace=True)]
    noise = rng.normal(0.0, sigma, size=base.shape)
    noise[:, ~is_continuous] = 0.0
    return np.vstack([X, base + noise]), np.concatenate([y, np.full(n_new, minority)])

def smote_like(X: np.ndarray, y: np.ndarray, k: int = C.BSMOTE_K, borderline: bool = True,
               adasyn: bool = False, rng: np.random.Generator | None = None,
               is_continuous=None):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    rng = rng or np.random.default_rng(0)
    minority = int(np.argmin(np.bincount(y, minlength=2)))
    idx_min = np.where(y == minority)[0]
    n_new = int((y != minority).sum() - len(idx_min))
    if n_new <= 0 or len(idx_min) < 2:
        return X, y
    k_eff = min(k, len(idx_min) - 1)

    if borderline or adasyn:
        nn_all = NearestNeighbors(n_neighbors=min(k + 1, len(X))).fit(X)
        _, nb = nn_all.kneighbors(X[idx_min])
        neighbors = [row[row != i][:min(k, len(X)-1)] for i, row in zip(idx_min, nb)]
        maj_frac = np.array([(y[row] != minority).mean() for row in neighbors])
        if borderline:
            danger = idx_min[(maj_frac >= 0.5) & (maj_frac < 1.0)]
            if len(danger) == 0:
                return X, y
            seeds = danger
            weights = None
        else:
            seeds = idx_min
            w = maj_frac.copy()
            weights = w / w.sum() if w.sum() > 0 else None
    else:
        seeds, weights = idx_min, None

    nn_min = NearestNeighbors(n_neighbors=k_eff + 1).fit(X[idx_min])
    _, nb_min = nn_min.kneighbors(X[seeds])
    nb_min = [row[idx_min[row] != i][:k_eff] for i, row in zip(seeds, nb_min)]
    new = []
    pick = rng.choice(len(seeds), size=n_new, replace=True, p=weights)
    for s in pick:
        a = X[seeds[s]]
        j = nb_min[s][rng.integers(0, len(nb_min[s]))]
        b = X[idx_min[j]]
        lam = rng.random()
        generated = a + lam * (b - a)
        if is_continuous is not None:
            generated[~np.asarray(is_continuous, dtype=bool)] = a[~np.asarray(is_continuous, dtype=bool)]
        new.append(generated)
    return np.vstack([X, np.array(new)]), np.concatenate([y, np.full(n_new, minority)])

def resample(X, y, method: str | None, is_continuous, rng):
    if method in (None, "none"):
        return X, y
    if method == "jitter":
        return gaussian_jitter(X, y, is_continuous, rng=rng)
    if method == "smote":
        return smote_like(X, y, borderline=False, rng=rng, is_continuous=is_continuous)
    if method == "bsmote":
        return smote_like(X, y, borderline=True, rng=rng, is_continuous=is_continuous)
    if method == "adasyn":
        return smote_like(X, y, borderline=False, adasyn=True, rng=rng, is_continuous=is_continuous)
    raise ValueError(f"Unknown resampling strategy: {method}")
