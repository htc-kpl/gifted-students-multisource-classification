"""Aggregate, post hoc descriptions of grades, score sources, and fixed labels.

The private input directory is required. No records or predictions are written.
"""
from .binary import TARGETS, load

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


# Raw totals of the other instrument serve only as descriptive rank markers.
# The three student pairings follow the original full models' importance results.
PAIRINGS = [
    ('teacher_adhd', 'teacher_bcdo'),
    ('teacher_bcdo', 'teacher_adhd'),
    ('anxiety', 'student_adhd'),
    ('student_adhd', 'anxiety'),
    ('perfectionism', 'anxiety'),
]


def partial(x, y, grade, sex=None):
    # One intercept per grade, then optional additive recorded-sex indicator.
    g = np.unique(grade)
    X = (grade[:, None] == g[None, :]).astype(float)
    if sex is not None:
        X = np.column_stack([X, sex])
    xy = np.column_stack([x, y])
    beta, _, rank, _ = np.linalg.lstsq(X, xy, rcond=None)
    assert rank == X.shape[1]
    r = xy - X @ beta
    assert np.max(np.abs(X.T @ r)) < 1e-7 and (r.std(0) > 0).all()
    return np.corrcoef(r.T)[0, 1]


def concordance(y, score, grade, sex):
    # Every distinct opposite-label pair is counted once. No fold repetition.
    pos, neg = y == 1, y == 0
    delta = score[pos, None] - score[None, neg]
    points = (delta > 0).astype(float) + 0.5 * (delta == 0)
    grade_match = grade[pos, None] == grade[None, neg]
    sex_match = sex[pos, None] == sex[None, neg]
    masks = [
        ('all', np.ones_like(grade_match)),
        ('grade', grade_match),
        ('grade_sex', grade_match & sex_match),
    ]
    result = {}
    for group, mask in masks:
        assert mask.sum() > 0
        result[group+'_pairs'] = int(mask.sum())
        result[group+'_ties'] = int((delta[mask] == 0).sum())
        result[group+'_credit'] = float(points[mask].sum())
        result[group+'_concordance'] = float(points[mask].mean())
    assert np.isclose(result['all_concordance'], roc_auc_score(y, score))
    assert result['all_pairs'] == int(pos.sum() * neg.sum())
    return result


def compute(src, dest):
    data, labels = load(src)
    grades = data.Sinif.to_numpy()
    sex = data.Cinsiyet.to_numpy()
    assert set(grades) == {2, 3, 4, 5}
    assert set(sex) == {0, 1}
    rows = []
    for outcome, marker in PAIRINGS:
        subsets = [('grades2to5', grades >= 2)]
        if outcome.startswith('teacher'):
            subsets += [('grades2to4', grades <= 4)]
        else:
            subsets += [('grades4to5', grades >= 4)]
            if outcome == 'student_adhd':
                subsets += [('grade5', grades == 5)]
        for sample, use in subsets:
            y = labels[outcome][use]
            z = data[TARGETS[outcome][0]].to_numpy(dtype=float)[use]
            x = data[TARGETS[marker][0]].to_numpy(dtype=float)[use]
            g, s = grades[use], sex[use]
            assert np.isfinite(x).all() and np.isfinite(z).all()
            both = int((y * labels[marker][use]).sum())
            rows.append(dict(
                outcome=outcome, marker=marker, sample=sample, n=len(y),
                positives=int(y.sum()), negatives=int(len(y)-y.sum()),
                marker_positive=int(labels[marker][use].sum()), both_positive=both,
                pearson_r=np.corrcoef(z, x)[0,1], spearman_rho=spearmanr(z, x).statistic,
                partial_grade=partial(z,x,g), partial_grade_sex=partial(z,x,g,s),
                **concordance(y,x,g,s),
            ))
    table = pd.DataFrame(rows)
    assert table.shape[0] == 11 and not table.isna().any().any()
    dest.mkdir(exist_ok=True,parents=True)
    table.to_csv(dest / 'grade_source.csv',index=False,float_format='%.12g')
    by_grade = []
    for g, group in data.groupby("Sinif"):
        x = group.Vanderbilt_Toplam
        z = group.BCDO_Toplam
        by_grade.append(dict(
            grade=g, n=len(group), vanderbilt_positive=int((x >= 6).sum()),
            bcas_positive=int((z >= 20).sum()), pearson_r=x.corr(z),
            spearman_rho=spearmanr(x, z).statistic,
        ))
    pd.DataFrame(by_grade).to_csv(dest / 'teacher_by_grade.csv',index=False,
                                 float_format='%.12g')
