"""Nested choice among five locked configurations on each of three predictor pools.
Input files are private. Only aggregate diagnostics are written.
"""
from concurrent.futures import ProcessPoolExecutor

from . import binary as B
from .core import config as C
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.exceptions import ConvergenceWarning
import warnings
MODELS=['svm','dt','rf','mlp','gb']
POOLS=['FULL','NOSAME','NODIG']
def fit(m,t,a,yr,b,y):
    with warnings.catch_warnings(record=True) as obs:
        warnings.simplefilter('always')
        model=B.make_model(m,B.final_params(t)[m],C.TARGET_SETTINGS[t]['seed']).fit(a,yr)
    out=B.fold_metrics(y,model.predict(b),model.predict_proba(b)[:,1])
    out['composite']=(out['roc_auc']+out['macro_f1'])/2
    out['convergence']=int(any(issubclass(w.category,ConvergenceWarning) for w in obs))
    return out

def run(job):
    t,pool,f,tr,te,X,y=job
    seed=C.TARGET_SETTINGS[t]['seed']
    x=X[B.columns(t,pool)]
    assert len(tr)+len(te)==len(y) and len(te) in (15,16,22,27) and not np.intersect1d(tr,te).size
    scores=np.zeros((3,len(MODELS)))
    flags=np.zeros_like(scores,dtype=int)
    cv=StratifiedKFold(3,shuffle=True,random_state=seed+1000+f)
    for j,(i,v) in enumerate(cv.split(x.iloc[tr],y[tr])):
        train,valid=tr[i],tr[v]
        assert len(train)+len(valid)==len(tr) and not np.intersect1d(te,np.r_[train,valid]).size
        a,b,_,yr=B.transform(t,pool,x.iloc[train],x.iloc[valid],y[train],10000+f*3+j)
        for k,m in enumerate(MODELS):
            s=fit(m,t,a,yr,b,y[valid])
            scores[j,k]=s['composite']
            flags[j,k]=s['convergence']
    assert np.isfinite(scores).all()
    chosen=MODELS[np.argmax(scores.mean(0))]
    a,b,_,yr=B.transform(t,pool,x.iloc[tr],x.iloc[te],y[tr],f)
    result=fit(chosen,t,a,yr,b,y[te])
    return dict(target=t,pool=pool,repeat=f//5+1,fold=f%5+1,positive=int(y[te].sum()),
                selected=chosen,**result,**dict(zip(['inner_'+m for m in MODELS],scores.mean(0))),
                **dict(zip(['warn_'+m for m in MODELS],flags.sum(0))))

def main(folder,out,jobs):
    df,ys=B.load(folder)
    grid=[]
    for t,y in ys.items():
        cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=C.TARGET_SETTINGS[t]['seed'])
        for f,(tr,te) in enumerate(cv.split(df,y)):
            for pool in POOLS:
                grid.append((t,pool,f,tr,te,df,y))
    out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(jobs) as workers:
        rows = list(workers.map(run, grid))
    d=pd.DataFrame(rows)
    d.to_csv(out/'nested_folds.csv',index=False)
    k=['target','pool']
    assert (d.groupby(k).size()==25).all()
    metrics=['roc_auc','macro_f1','ap','sensitivity','specificity','balanced_accuracy','composite']
    reps=d.groupby(k+['repeat'])[metrics].mean().reset_index()
    reps.to_csv(out/'nested_repeats.csv',index=False)
    summ=d.groupby(k)[metrics].mean().join(pd.crosstab([d.target,d.pool],d.selected).reindex(columns=MODELS,fill_value=0))
    for m in ['roc_auc','macro_f1']:
        summ[m+'_min']=reps.groupby(k)[m].min()
        summ[m+'_max']=reps.groupby(k)[m].max()
    summ.to_csv(out/'nested_summary.csv')
