"""Reproduce binary models from the restricted, prepared analytic inputs."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import OneHotEncoder

from .storage import read_matrix
from .core import config as C
from .core.preprocessing import FoldPreprocessor, resample
from .core.models import make_model, final_params
from .core.evaluation import fold_metrics, aggregate_importance

# Stored total, positive-class size, fixed full-pool leader, single total removed.
TARGETS = {
    "teacher_adhd": ("Vanderbilt_Toplam", 32, "svm", "BCDO_Toplam"),
    "teacher_bcdo": ("BCDO_Toplam", 17, "rf", "Vanderbilt_Toplam"),
    "anxiety": ("Kaygi_Toplam", 19, "svm", "OgrenciDEHB_Toplam"),
    "student_adhd": ("OgrenciDEHB_Toplam", 28, "rf", "Kaygi_Toplam"),
    "perfectionism": ("Mukemmeliyetcilik_Toplam", 23, "rf", "Kaygi_Toplam"),
}
POOLS = ("FULL", "DROP", "NOSAME", "NODIG", "DEM", "PD", "PROC", "NOSAMP",
         "ALLBASE", "ALLPLUS")
METRICS = ["roc_auc", "macro_f1", "ap", "sensitivity", "specificity",
           "balanced_accuracy", "accuracy", "composite"]


def cutoff(target, score):
    if target == "student_adhd":
        return 52
    if target == "teacher_adhd":
        return int(np.floor(np.mean(score) + 0.5)) + 1
    bound = np.mean(score) + np.std(score, ddof=1)
    if target == "teacher_bcdo":
        bound += 0.5
    return int(np.floor(bound)) + 1


def load(directory):
    ref, labels = None, {}
    for target, (total, count, _, _) in TARGETS.items():
        df, y = read_matrix(directory, target)
        assert df.shape == (135, 25) and np.isfinite(df.to_numpy()).all()
        assert np.array_equal(y, df[total].to_numpy() >= cutoff(target, df[total]))
        assert y.sum() == count
        labels[target] = y
        if ref is None:
            ref = df
        elif not ref.equals(df):
            raise ValueError("The five input matrices must use the same values and row order.")
    return ref, labels


def columns(target, pool):
    full = C.FEATURE_POOLS[target]
    total, _, _, drop = TARGETS[target]
    assert not any(c.startswith(total.split("_")[0]) for c in full)
    demos = C.DEMOGRAPHICS
    process = [c for c in full if c in C.PROCESS_FEATURES_12]
    scales = [c for c in full if c not in demos + process]
    source = target.startswith("teacher")
    same = [c for c in scales if c.startswith(("BCDO", "Vanderbilt")) == source]
    return {
        "FULL": full, "DROP": [c for c in full if c != drop],
        "NOSAME": [c for c in full if c not in same], "NODIG": scales + demos,
        "DEM": demos, "PD": process + demos, "PROC": process, "NOSAMP": full,
        "ALLBASE": scales + demos, "ALLPLUS": full,
    }[pool]


def transform(target, pool, x, v, y, fold):
    settings = C.TARGET_SETTINGS[target]
    if pool == "DEM":
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(x)
        a, b = enc.transform(x), enc.transform(v)
        assert np.all(a.std(0) > 1e-12)
        names = enc.get_feature_names_out().tolist()
        mask = np.zeros(len(names), bool)
    else:
        k = None if pool in ("ALLBASE", "ALLPLUS") else settings["k_best"]
        prep = FoldPreprocessor(settings["scaler"], k).fit(x, y)
        a, b = prep.transform(x), prep.transform(v)
        names, mask = prep.feature_names_, prep.is_continuous_
    method = "none" if pool == "NOSAMP" else settings["sampler"]
    rng = np.random.default_rng(settings["seed"] + fold)
    a, yr = resample(a, y, method, mask, rng)
    return a, b, names, yr


def permute(model, x, y, names, seed, base):
    """Shuffle one selected column at a time. Batch prediction in shuffle order."""
    rng = np.random.default_rng(seed)
    versions = []
    for i in range(len(names)):
        for _ in range(10):
            z = x.copy()
            z[:, i] = x[rng.permutation(len(x)), i]
            versions.append(z)
    prob = model.predict_proba(np.concatenate(versions))[:, 1].reshape(-1, len(y))
    pairs = prob[:, y == 1, None] - prob[:, None, y == 0]
    auc = ((pairs > 0) + 0.5 * (pairs == 0)).mean(axis=(1, 2))
    return dict(zip(names, base - auc.reshape(-1, 10).mean(1)))


def fit_model(m, target, a, yr, b, y):
    seed = C.TARGET_SETTINGS[target]["seed"]
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        model = make_model(m, final_params(target)[m], seed).fit(a, yr)
    pred = model.predict(b)
    result = fold_metrics(y, pred, model.predict_proba(b)[:, 1])
    result["composite"] = (result["roc_auc"] + result["macro_f1"]) / 2
    result["warn"] = int(bool(observed))
    return model, pred, result


def estimate(job):
    target, pool, df, y = job
    total, _, leader, _ = TARGETS[target]
    seed = C.TARGET_SETTINGS[target]["seed"]
    x = df[columns(target, pool)]
    z = df[total].to_numpy()
    votes = {m: np.zeros(len(y), int) for m in final_params(target)}
    used = np.zeros((len(y), 5), int)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed)
    records, mats, importance, shifts = [], [], [], []
    for f, (tr, te) in enumerate(cv.split(x, y)):
        assert len(tr) == 108 and len(te) == 27 and not np.intersect1d(tr, te).size
        used[te, f // 5] += 1
        tx, vx = x.iloc[tr], x.iloc[te]
        a, b, names, yr = transform(target, pool, tx, vx, y[tr], f)
        for m in votes:
            model, pred, met = fit_model(m, target, a, yr, b, y[te])
            votes[m][te] += pred
            records.append(dict(target=target, pool=pool, model=m, fold=f,
                                n_inputs=x.shape[1], n_selected=len(names), **met))
            if m == leader and pool == "FULL":
                importance.append(permute(model, b, y[te], names, seed+100000+f,
                                          met["roc_auc"]))
                # Reconstruct both labels using the training sample only.
                # Keep fold assignments from the original binary labels.
                cut = cutoff(target, z[tr])
                w = (z >= cut).astype(int)
                checks = {}
                if np.unique(w[te]).size == 2:
                    u, v, _, h = transform(target, pool, tx, vx, w[tr], f)
                    _, _, checks = fit_model(m, target, u, h, v, w[te])
                    checks["reference_auc"] = met["roc_auc"]
                shifts.append(dict(target=target, model=m, original_cut=cutoff(target, z),
                                   train_cut=cut, changed=int(sum(w[te] != y[te])),
                                   positives=int(sum(w[te])), **checks))
    assert (used == 1).all()
    for m, v in votes.items():
        tn, fp, fn, tp = confusion_matrix(y, v >= 3, labels=[0,1]).ravel()
        hist = {f"votes_{i}": int((v == i).sum()) for i in range(6)}
        mats.append(dict(target=target, pool=pool, model=m, tp=tp, tn=tn,
                         fp=fp, fn=fn, **hist))
    imp = aggregate_importance(importance).assign(target=target, model=leader)
    return records, mats, imp, shifts


def output(directory, df, labels, results):
    directory.mkdir(exist_ok=True, parents=True)
    def save(name, frame):
        frame.to_csv(directory / (name + ".csv"), index=False, float_format="%.12g")
    folds = pd.DataFrame([row for record, _, _, _ in results for row in record])
    by = ["target", "pool", "model"]
    g = folds.groupby(by)
    assert g.size().eq(25).all()
    s = g[METRICS].mean().join(g[METRICS].std().add_suffix("_sd"))
    s = s.join(g.warn.sum().rename("warn_folds")).join(g.n_inputs.first())
    s = s.join(g.n_selected.mean()).reset_index()
    s["full_leader"] = s.target.map({k:v[2] for k,v in TARGETS.items()}).eq(s.model)
    save("performance", s)
    folds["repeat"] = folds["fold"] // 5
    repeats = folds.groupby(by + ["repeat"])[METRICS].mean().reset_index()
    save("repeats", repeats)
    save("consensus", pd.DataFrame([row for _, r, _, _ in results for row in r]))
    save("importance", pd.concat([i for _, _, i, _ in results if not i.empty]))
    cuts = pd.DataFrame([row for _, _, _, r in results for row in r])
    summary = cuts.groupby(["target","model"]).agg(
        original_cut=("original_cut", "first"), min_cut=("train_cut", "min"),
        max_cut=("train_cut", "max"), changed_test_of_675=("changed", "sum"),
        min_pos=("positives", "min"), max_pos=("positives", "max"),
        valid_folds=("roc_auc", "count"), ref_auc=("reference_auc", "mean"),
        roc_auc=("roc_auc", "mean"), macro_f1=("macro_f1", "mean"),
        sensitivity=("sensitivity", "mean"), specificity=("specificity", "mean"))
    save("training_cutoffs", summary.reset_index())
    both = []
    for t, u in combinations(TARGETS, 2):
        first, second = labels[t], labels[u]
        x, z = df[TARGETS[t][0]], df[TARGETS[u][0]]
        both.append(dict(target1=t, target2=u, n=len(x), pearson=x.corr(z),
                         positive1=first.sum(), positive2=second.sum(),
                         both_positive=int(first @ second)))
    save("correlations", pd.DataFrame(both))

def run(inputs, output_dir, jobs):
    """Use the full pool for the fixed-model and training-cutoff comparisons."""
    frame, labels = load(inputs)
    tasks = [(target, "FULL", frame, labels[target]) for target in TARGETS]
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        output(output_dir, frame, labels, list(workers.map(estimate, tasks)))
