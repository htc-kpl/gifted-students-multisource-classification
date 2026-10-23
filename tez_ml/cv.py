"""Çapraz doğrulama düzenleri.

Nihai analiz (run_analysis.py) bütün hedeflerde run_repeated_cv ile sabit (kayıtlı)
yapılandırmalı 5 katlı × 5 tekrarlı tabakalı çapraz doğrulama kullanır.

run_nested ve run_perfectionism, kayıtlı yapılandırmaların geliştirme aşamasında
nasıl belirlendiğini belgelemek için korunmuştur; nihai sonuçların üretiminde
çağrılmaz.

Bütün düzenlerde tamamlama, kodlama, ölçekleme, sıfır varyans filtresi, ANOVA
seçimi ve dengeleme yalnız eğitim katında öğrenilir/uygulanır.
"""
from __future__ import annotations

import itertools
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid, RepeatedStratifiedKFold, StratifiedKFold

from . import config as C
from .evaluation import (aggregate_importance, composite, consensus_confusion, fold_metrics,
                         permutation_importance_fold, summarize_folds)
from .models import FIXED_PARAMS, GRIDS, PERF_SAMPLERS, make_model
from .preprocessing import FoldPreprocessor, resample


def _fit_predict(model_name, params, pre: FoldPreprocessor, X_tr, y_tr, X_te, sampler, seed, rng):
    Z_tr = pre.transform(X_tr)
    Z_te = pre.transform(X_te)
    Z_tr, y_tr_r = resample(Z_tr, y_tr, sampler, pre.is_continuous_, rng)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        model = make_model(model_name, params, seed=seed).fit(Z_tr, y_tr_r)
    model._fit_warnings = [str(w.message) for w in captured]
    return model, Z_te, model.predict(Z_te), model.predict_proba(Z_te)[:, 1]


def _inner_search(model_name, grid, X_tr, y_tr, settings, seed, weights):
    """Dış eğitim katı içinde INNER_SPLITS katlı ızgara araması; bileşik ölçüte göre seçim."""
    inner = StratifiedKFold(n_splits=C.INNER_SPLITS, shuffle=True, random_state=seed)
    best, best_score = None, -np.inf
    for params in ParameterGrid(grid):
        scores = []
        for i_tr, i_va in inner.split(X_tr, y_tr):
            rng = np.random.default_rng(seed)
            pre = FoldPreprocessor(settings["scaler"], settings["k_best"]).fit(X_tr.iloc[i_tr], y_tr[i_tr])
            _, _, pred, prob = _fit_predict(model_name, params, pre, X_tr.iloc[i_tr], y_tr[i_tr],
                                            X_tr.iloc[i_va], settings["sampler"], seed, rng)
            scores.append(composite(fold_metrics(y_tr[i_va], pred, prob), weights))
        s = float(np.nanmean(scores))
        if s > best_score:
            best, best_score = params, s
    return best, best_score


def run_repeated_cv(target: str, X: pd.DataFrame, y: np.ndarray, model_params: dict[str, dict] | None,
                    grids: dict[str, dict] | None, settings: dict, sampler: str | None = None,
                    weights=C.COMPOSITE_WEIGHTS, permutation: bool = True, verbose: bool = True):
    """Genel 5x5 dış döngü. `grids` verilirse iç içe arama, aksi hâlde sabit parametre."""
    # Hedef her zaman konumsal NumPy dizisi olarak taşınır; pandas Series verilirse
    # katlara ayrıldıktan sonra korunan satır etiketleri komşuluk (Borderline-SMOTE)
    # işleminde konumsal indeks gibi kullanılıp KeyError üretiyordu.
    y = np.asarray(y)
    seed = settings["seed"]
    sampler = sampler if sampler is not None else settings["sampler"]
    rskf = RepeatedStratifiedKFold(n_splits=C.OUTER_SPLITS, n_repeats=C.OUTER_REPEATS, random_state=seed)
    model_names = list((model_params or grids).keys())
    fold_rows, pred_rows, imp_records, chosen_params = [], [], {m: [] for m in model_names}, {m: [] for m in model_names}

    for f, (tr, te) in enumerate(rskf.split(X, y)):
        t0 = time.time()
        rng = np.random.default_rng(seed + f)
        pre = FoldPreprocessor(settings["scaler"], settings["k_best"]).fit(X.iloc[tr], y[tr])
        for m in model_names:
            if grids is not None:
                params, _ = _inner_search(m, grids[m], X.iloc[tr], y[tr], settings, seed, weights)
                chosen_params[m].append(params)
            else:
                params = model_params[m]
            # Model order and permutation repeats must not affect training data.
            model, Z_te, pred, prob = _fit_predict(m, params, pre, X.iloc[tr], y[tr], X.iloc[te], sampler, seed, np.random.default_rng(seed + f))
            met = fold_metrics(y[te], pred, prob)
            fold_rows.append({"fold": f, "repeat": f // C.OUTER_SPLITS, "model": m, **met,
                              "fit_warnings": " | ".join(model._fit_warnings)})
            for i, p, pr in zip(te, pred, prob):
                pred_rows.append({"model": m, "fold": f, "repeat": f // C.OUTER_SPLITS,
                                  "student_index": int(i), "y_true": int(y[i]), "y_pred": int(p), "y_prob": float(pr)})
            if permutation:
                imp_records[m].append(permutation_importance_fold(model, Z_te, y[te], pre.feature_names_, np.random.default_rng(seed + 100000 + f)))
        if verbose:
            print(f"  kat {f + 1:2d}/{C.OUTER_SPLITS * C.OUTER_REPEATS} tamamlandı ({time.time() - t0:.1f} sn)")

    folds = pd.DataFrame(fold_rows)
    summary = summarize_folds(folds)
    summary["composite"] = summary.apply(lambda r: composite(r, weights), axis=1)
    summary = summary.sort_values("composite", ascending=False).reset_index(drop=True)
    preds = pd.DataFrame(pred_rows)
    result = {
        "target": target, "settings": settings, "sampler": sampler,
        "folds": folds, "summary": summary, "leader": summary.iloc[0]["model"],
        "consensus": consensus_confusion(preds, y), "predictions": preds,
        "importance": {m: aggregate_importance(r) for m, r in imp_records.items()},
        "chosen_params": chosen_params if grids is not None else None,
    }
    return result


# ---------------------------------------------------------------------------
# Hedefe özgü sürücüler
# ---------------------------------------------------------------------------
def run_fixed(target, X, y, verbose=True):
    return run_repeated_cv(target, X, y, FIXED_PARAMS[target], None, C.TARGET_SETTINGS[target], verbose=verbose)


def run_nested(target, X, y, verbose=True):
    return run_repeated_cv(target, X, y, None, GRIDS[target], C.TARGET_SETTINGS[target], verbose=verbose)


def run_perfectionism(target, X, y, verbose=True):
    """Aşama 1: örnekleyici karşılaştırması (5 kat, sabit RF/SVM ile bileşik = 0,5 AUC + 0,25 F1 + 0,25 BA).
    Aşama 2: seçilen örnekleyici ile 5 katlı ızgara araması (her model).
    Aşama 3: seçilen yapıların aynı örneklemde 5x5 değerlendirilmesi."""
    settings = dict(C.TARGET_SETTINGS[target])
    seed = settings["seed"]
    w = C.COMPOSITE_WEIGHTS_PERF_SEARCH
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    # Aşama 1 — örnekleyici seçimi (ölçek: tüm modellerin ortalama bileşiği)
    sampler_scores = {}
    base_models = FIXED_PARAMS["teacher_adhd"]
    for s in PERF_SAMPLERS:
        vals = []
        for tr, te in skf.split(X, y):
            rng = np.random.default_rng(seed)
            pre = FoldPreprocessor(settings["scaler"], settings["k_best"]).fit(X.iloc[tr], y[tr])
            for m, p in base_models.items():
                _, _, pred, prob = _fit_predict(m, p, pre, X.iloc[tr], y[tr], X.iloc[te], s, seed, np.random.default_rng(seed))
                vals.append(composite(fold_metrics(y[te], pred, prob), w))
        sampler_scores[s] = float(np.nanmean(vals))
        if verbose:
            print(f"  örnekleyici {s:7s}: bileşik = {sampler_scores[s]:.3f}")
    best_sampler = max(sampler_scores, key=sampler_scores.get)
    settings["sampler"] = best_sampler

    # Aşama 2 — ızgara araması
    chosen = {}
    for m, grid in GRIDS[target].items():
        best, best_s = None, -np.inf
        for params in ParameterGrid(grid):
            vals = []
            for tr, te in skf.split(X, y):
                rng = np.random.default_rng(seed)
                pre = FoldPreprocessor(settings["scaler"], settings["k_best"]).fit(X.iloc[tr], y[tr])
                _, _, pred, prob = _fit_predict(m, params, pre, X.iloc[tr], y[tr], X.iloc[te], best_sampler, seed, rng)
                vals.append(composite(fold_metrics(y[te], pred, prob), C.COMPOSITE_WEIGHTS))
            sc = float(np.nanmean(vals))
            if sc > best_s:
                best, best_s = params, sc
        chosen[m] = best
        if verbose:
            print(f"  {m}: seçilen {best} (bileşik {best_s:.3f})")

    # Aşama 3 — 5x5 değerlendirme
    res = run_repeated_cv(target, X, y, chosen, None, settings, sampler=best_sampler, verbose=verbose)
    res["sampler_scores"] = sampler_scores
    res["chosen_params"] = chosen
    return res


def run_ablation_teacher_adhd(X, y, verbose=True):
    """Öğretmen DEHB için ablasyon: (a) BÇDÖ toplam puanı çıkarılmış tam havuz,
    (b) yalnız davranışsal süreç özetleri + demografi."""
    settings = C.TARGET_SETTINGS["teacher_adhd"]
    scenarios = {
        "BCDO_cikarilmis": [c for c in C.FEATURE_POOLS["teacher_adhd"] if c != "BCDO_Toplam"],
        "yalniz_davranis_demografi": C.PROCESS_FEATURES_12 + C.DEMOGRAPHICS,
    }
    out = {}
    for name, cols in scenarios.items():
        if verbose:
            print(f"\n[ablasyon] {name} ({len(cols)} aday öznitelik)")
        out[name] = run_repeated_cv("teacher_adhd", X[cols], y, FIXED_PARAMS["teacher_adhd"], None,
                                    settings, permutation=False, verbose=verbose)
    return out
