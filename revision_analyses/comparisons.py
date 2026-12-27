"""Paired comparisons for the ranking, resampling and digital indicators."""
import numpy as np
import pandas as pd

METRICS = ['roc_auc', 'sensitivity', 'specificity', 'macro_f1']
ORDER = ['teacher_adhd','teacher_bcdo','anxiety','student_adhd','perfectionism']
KEYS = ['target','repeat','fold']


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=2e-9)


def refit(inputs):
    # Same seeds as binary.py and nested.py. Do not write individual data.
    from .binary import TARGETS, load, C, columns, transform, fit_model
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import RepeatedStratifiedKFold
    frame, labels = load(inputs)
    assert list(TARGETS) == ORDER
    rows = []
    for t in ORDER:
        teacher = t.startswith('teacher')
        others = [spec[0] for key,spec in TARGETS.items()
                  if key != t and key.startswith('teacher') == teacher]
        z = frame[others].to_numpy(float)
        assert z.shape[1] == (1 if teacher else 2)
        model = TARGETS[t][2]
        y = labels[t]
        seed = C.TARGET_SETTINGS[t]['seed']
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed)
        assert columns(t, 'FULL') == columns(t, 'NOSAMP')
        x = frame[columns(t, 'FULL')]
        for k,(tr,te) in enumerate(cv.split(x,y)):
            assert len(tr) == 108 and len(te) == 27 and not np.intersect1d(tr,te).size
            if teacher:
                score = z[te,0]
            else:
                # Population SD within the corresponding training fold.
                score = ((z[te]-z[tr].mean(0))/z[tr].std(0,ddof=0)).mean(1)
            row = dict(target=t, repeat=k//5+1, fold=k%5+1, fixed_model=model,
                       simple_auc=roc_auc_score(y[te],score))
            for pool in ['FULL','NOSAMP']:
                a,b,_,yr = transform(t,pool,x.iloc[tr],x.iloc[te],y[tr],k)
                if pool=='NOSAMP':
                    assert np.array_equal(yr, y[tr])
                fitted,_,met = fit_model(model,t,a,yr,b,y[te])
                assert fitted.class_weight == 'balanced'
                row.update({pool.lower()+'_'+m:met[m] for m in METRICS})
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(directory, folds):
    nested = pd.read_csv(directory/'nested_folds.csv').query("pool=='FULL'")
    assert len(folds)==len(nested)==125
    matched = folds.merge(nested[KEYS+['roc_auc']],on=KEYS,validate='1:1')
    assert len(matched)==125
    repeated = matched.groupby(['target','repeat'])
    assert len(repeated)==25 and repeated.size().eq(5).all()
    fixed = pd.read_csv(directory/'fixed'/'performance.csv').query(
        "pool=='FULL' and full_leader==True").set_index('target')
    resampling = folds.groupby(['target','fixed_model']).mean(numeric_only=True)
    resampling = resampling.drop(columns=['fold','repeat','simple_auc'])
    resampling = resampling.reset_index().set_index('target').loc[ORDER].copy()
    assert resampling.fixed_model.eq(fixed.loc[ORDER,'model']).all()
    for col in METRICS:
        same(resampling['full_'+col],fixed.loc[ORDER,col])
    resampling['auc_drop'] = resampling.full_roc_auc-resampling.nosamp_roc_auc
    reps = repeated[['simple_auc','roc_auc']].mean().rename(
        columns={'roc_auc':'nested_full_auc'})
    reps['simple_higher'] = reps.simple_auc>reps.nested_full_auc
    ranking = reps.groupby(level=0).agg(simple_auc=('simple_auc','mean'),
        nested_full_auc=('nested_full_auc','mean'),
        repeats_simple_higher=('simple_higher','sum')).loc[ORDER]
    ranking['simple_minus_nested'] = ranking.simple_auc-ranking.nested_full_auc
    assert ranking.repeats_simple_higher.between(0, 5).all()
    src = directory/'continuous'
    cont = pd.read_csv(src/'continuous_repeats.csv')
    mae = cont.pivot(index=['target','repetition'],columns='pool',values='mae')
    diff = mae.all_reports_tasks-mae.all_reports
    paired = pd.read_csv(src/'continuous_paired_repeats.csv').query(
        "contrast=='tasks_given_all'").set_index(['target','repetition'])
    same(diff,paired.loc[diff.index,'mae'])
    assert len(diff)==25 and np.isfinite(diff).all()
    tasks = mae[['all_reports','all_reports_tasks']].groupby(level=0).mean().loc[ORDER]
    tasks.columns = ['mae_without_tasks','mae_with_tasks']
    tasks['mae_increase'] = diff.groupby(level=0).mean()
    tasks['repeats_higher_mae'] = (diff>0).groupby(level=0).sum()
    reported = pd.read_csv(src/'continuous_contrasts.csv').query(
        "contrast=='tasks_given_all'").set_index('target')
    same(tasks.mae_increase,reported.loc[ORDER,'mae_mean'])
    return {'A21_resampling':resampling.reset_index(),
            'table8_ranking':ranking.reset_index(),'A25_tasks':tasks.reset_index()}


def run(inputs, directory):
    dest = directory / "comparisons"
    dest.mkdir()
    folds = refit(inputs)
    folds.to_csv(dest / "comparison_folds.csv", index=False, float_format="%.12g")
    for name, frame in summarize(directory, folds).items():
        frame.to_csv(dest / (name + ".csv"), index=False, float_format="%.12g")
