"""Ridge comparisons on continuous scale totals."""
from . import binary
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Private file stem, stored total, source, binary threshold, positive count
MEASURES = [
    ('teacher_adhd', 'Vanderbilt_Toplam', 'teacher', 6, 32),
    ('teacher_bcdo', 'BCDO_Toplam', 'teacher', 20, 17),
    ('anxiety', 'Kaygi_Toplam', 'student', 54, 19),
    ('student_adhd', 'OgrenciDEHB_Toplam', 'student', 52, 28),
    ('perfectionism', 'Mukemmeliyetcilik_Toplam', 'student', 51, 23),
]
CATEGORICAL = ['Sinif', 'Cinsiyet']
TASKS = [
    'Ortalama_Sure', 'Medyan_Sure', 'Std_Sure', 'Dogruluk_Orani',
    'Toplam_Cevap_Degistirme', 'IlkTiklama_Dogru_Sayisi',
    'Yanlistan_Dogruya', 'Dogrudan_Yanlisa', 'Tereddut_Orani',
    'Durtusellik_Indeksi',
]
POOLS = {
    'cross': (False, False),
    'cross_tasks': (False, True),
    'all_reports': (True, False),
    'all_reports_tasks': (True, True),
}
CONTRASTS = {
    'same_given_tasks': ('all_reports_tasks', 'cross_tasks'),
    'same_without_tasks': ('all_reports', 'cross'),
    'tasks_given_all': ('all_reports_tasks', 'all_reports'),
    'tasks_given_cross': ('cross_tasks', 'cross'),
}


def load(directory):
    ref, labels = binary.load(directory)
    for key, total, _, threshold, count in MEASURES:
        assert np.array_equal(labels[key], (ref[total] >= threshold).astype(int))
        assert labels[key].sum() == count
    assert np.array_equal(ref.Toplam_Gorev_Suresi, 64 * ref.Ortalama_Sure)
    assert np.array_equal(ref.Toplam_Dogru, 64 * ref.Dogruluk_Orani)
    return ref


def standard_pools(target, source):
    for pool, (same, tasks) in POOLS.items():
        columns = [col for _, col, src, _, _ in MEASURES
                   if col != target and (same or src != source)]
        if tasks:
            columns.extend(TASKS)
        yield pool, columns


def equal_pools(target, source):
    same = [col for _, col, src, _, _ in MEASURES
            if col != target and src == source]
    other = [(name, col) for name, col, src, _, _ in MEASURES if src != source]
    yield 'same', same + TASKS
    if source == 'teacher':
        assert len(same) == 1 and len(other) == 3
        for name, col in other:
            yield 'other_' + name, [col] + TASKS
    else:
        assert len(same) == len(other) == 2
        yield 'other_both_teachers', [col for _, col in other] + TASKS


def evaluate(df, pools=standard_pools):
    # The split positions are independent of every score and shared across fits.
    cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
    splits = list(cv.split(df))
    cov = df[CATEGORICAL].to_numpy()
    rows = []
    for key, target, source, _, _ in MEASURES:
        y = df[target].to_numpy(float)
        for pool, columns in pools(target, source):
            assert target not in columns
            scores = df[columns].to_numpy(float)
            for rep in range(5):
                counts = np.zeros(len(y), dtype=int)
                pred = np.empty(len(y))
                base = np.empty(len(y))
                for tr, te in splits[rep*5:(rep+1)*5]:
                    assert len(tr) == 108 and len(te) == 27
                    assert not np.intersect1d(tr, te).size
                    enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
                    enc.fit(cov[tr])
                    def stack(idx):
                        return np.column_stack((scores[idx], enc.transform(cov[idx])))
                    train = stack(tr)
                    assert train.shape[1] == len(columns) + 6
                    scaler = StandardScaler().fit(train)
                    model = Ridge(alpha=10., fit_intercept=True, solver='cholesky')
                    model.fit(scaler.transform(train), y[tr])
                    pred[te] = model.predict(scaler.transform(stack(te)))
                    base[te] = y[tr].mean()
                    counts[te] += 1
                assert (counts == 1).all()
                rows.append(dict(
                    target=key, pool=pool, repetition=rep+1, columns=train.shape[1],
                    mae=np.mean(np.abs(y - pred)),
                    r2_oos=1 - np.sum((y - pred)**2) / np.sum((y - base)**2),
                    training_mean_mae=np.mean(np.abs(y - base)),
                ))
    return pd.DataFrame(rows)


def summarize(df, keys):
    return df.groupby(keys, sort=False)[['mae', 'r2_oos']].agg(
        mae_mean=('mae', 'mean'), mae_min=('mae', 'min'), mae_max=('mae', 'max'),
        r2_mean=('r2_oos', 'mean'), r2_min=('r2_oos', 'min'), r2_max=('r2_oos', 'max'),
    ).reset_index()


def equal_size(df):
    fits = evaluate(df, pools=equal_pools)
    assert len(fits) == 70
    metrics = ['mae', 'r2_oos']
    averaged, deltas = [], []
    for key, part in fits.groupby('target', sort=False):
        assert part['columns'].nunique() == 1
        part = part.set_index('repetition')
        same = part.loc[part.pool == 'same', metrics]
        other = part.loc[part.pool != 'same', metrics + ['pool']]
        mean_other = other[metrics].groupby(level='repetition').mean()
        averaged.append(mean_other.assign(
            target=key, pool='other_mean', columns=part['columns'].iloc[0],
            training_mean_mae=part.loc[part.pool == 'same', 'training_mean_mae']
        ).reset_index())
        for name, subset in other.groupby('pool', sort=False):
            delta = same - subset[metrics]
            deltas.append(delta.assign(
                target=key, contrast='same_minus_' + name).reset_index())
        deltas.append((same - mean_other).assign(
            target=key, contrast='same_minus_other_mean').reset_index())
    all_rows = pd.concat([fits, *averaged], ignore_index=True)
    paired = pd.concat(deltas, ignore_index=True)
    paired_summary = summarize(paired, ['target', 'contrast'])
    flags = paired.assign(
        lower_mae=paired.mae < 0, higher_r2=paired.r2_oos > 0
    ).groupby(['target', 'contrast'])[['lower_mae', 'higher_r2']].sum()
    paired_summary = paired_summary.join(flags, on=['target', 'contrast'])
    return [
        ('equal_repeats', all_rows),
        ('equal_summary', summarize(all_rows, ['target', 'pool'])),
        ('equal_paired_repeats', paired),
        ('equal_contrasts', paired_summary),
    ]


def run(input_path, output_path):
    df = load(input_path)
    results = evaluate(df)
    assert len(results) == 100
    summary = summarize(results, ['target', 'pool'])
    results_by_pool = {p: d.set_index(['target', 'repetition'])[['mae', 'r2_oos']]
                       for p, d in results.groupby('pool')}
    deltas = []
    for name, (larger, smaller) in CONTRASTS.items():
        d = results_by_pool[larger] - results_by_pool[smaller]
        deltas.append(d.assign(contrast=name).reset_index())
    paired = pd.concat(deltas, ignore_index=True)
    differences = summarize(paired, ['target', 'contrast'])
    output_path.mkdir(exist_ok=True, parents=True)
    for suffix, d in [('repeats', results), ('summary', summary),
                      ('paired_repeats', paired), ('contrasts', differences),
                      *equal_size(df)]:
        d.to_csv(output_path / ('continuous_' + suffix + '.csv'),
                 index=False, float_format='%.12g')
