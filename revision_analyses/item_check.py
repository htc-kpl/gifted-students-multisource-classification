"""Aggregate comparisons of research cutoffs, no item or individual output."""
from .storage import read_matrix, read_items
import numpy as np
import pandas as pd
def compare(inputs, items, out):
    df, _ = read_matrix(inputs, 'teacher_adhd')
    rows=[]
    for no,total,k,cut in [(1,'Vanderbilt_Toplam',28,6),(2,'BCDO_Toplam',12,20)]:
        x = read_items(items, total, k)
        assert x.shape==(135,k) and np.isfinite(x).all()
        assert x.min()>=no-1 and x.max()<=no+2
        z=x.sum(axis=1)
        assert np.array_equal(np.sort(z),np.sort(df[total]))
        y=z>=cut
        if no==1:
            short=x[:,:18].sum(axis=1)
            new=int(np.floor(short.mean()+0.5))+1
            rules={'first18_ge6':short>=6,'first18_gt_rounded_mean_'+str(new):short>=new}
        else:
            rules={'at_least_three_items_ge3':(x>=3).sum(axis=1)>=3}
        for rule,m in rules.items():
            rows.append(dict(total=total,rule=rule,n=len(y),original_positive=y.sum(),alternative_positive=m.sum(),
                        both_positive=(y&m).sum(),only_original=(y&~m).sum(),only_alternative=(~y&m).sum(),
                        neither=(~y&~m).sum(),minimum_score_count=(z==(no-1)*k).sum()))
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(out/'item_checks.csv',index=False)
