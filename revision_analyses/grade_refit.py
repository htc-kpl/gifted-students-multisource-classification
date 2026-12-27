"""Post hoc restricted-grade reruns of the nested procedure."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from . import binary as B
from .core import config as C
from .nested import run


def main(folder,out,jobs):
    df,ys=B.load(folder)
    grid=[]
    for t,y in ys.items():
        include=(df.Sinif<5 if t.startswith('teacher') else df.Sinif>=4).to_numpy()
        x=df.loc[include].copy().reset_index(drop=True)
        w=y[include]
        if np.unique(w).size != 2 or np.bincount(w).min() < 5:
            raise ValueError("Insufficient observations for the restricted folds.")
        cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=C.TARGET_SETTINGS[t]['seed'])
        for f,(tr,te) in enumerate(cv.split(x,w)):
            for pool in ('FULL','NOSAME'):
                grid.append((t,pool,f,tr,te,x,w))
    out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(jobs) as workers:
        rows=list(workers.map(run,grid))
    d=pd.DataFrame(rows)
    d.to_csv(out/'restricted_folds.csv',index=False)
    k=['target','pool']
    assert (d.groupby(k).size()==25).all()
    summ=d.groupby(k)[['roc_auc','macro_f1','ap','sensitivity','specificity']].mean()
    summ.to_csv(out/'restricted_summary.csv')
