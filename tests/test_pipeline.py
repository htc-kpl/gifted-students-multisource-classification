import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from tez_ml.preprocessing import FoldPreprocessor, resample, smote_like
from tez_ml.features import summarize_learnmate, RECORD_TYPES
from tez_ml.cv import run_repeated_cv, run_perfectionism
from tez_ml import config as C


class PipelineTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.X = pd.DataFrame({'a': rng.normal(size=40), 'b': rng.normal(size=40),
                               'Sinif': np.tile([2,3,4,5],10), 'Cinsiyet': np.tile([0,1],20)})
        self.y = np.array([0]*26+[1]*14)
        self.settings = dict(scaler='robust', k_best=4, sampler='jitter', seed=42)

    def test_train_only_fit(self):
        pre = FoldPreprocessor(k_best=4).fit(self.X.iloc[:30], self.y[:30])
        center = pre.scaler_.center_.copy()
        z = self.X.iloc[30:].copy(); z['a']=1e9
        pre.transform(z)
        np.testing.assert_array_equal(center, pre.scaler_.center_)
        self.assertTrue(all(n in pre.num_cols_ for n in ['a','b']))
        self.assertNotIn('Sinif',pre.num_cols_)

    def test_categorical_preservation(self):
        X=np.array([[0.,1,0],[1.,0,1],[2.,1,0],[3.,0,1],[4.,1,0],[5.,0,1],[6.,1,0],[7.,0,1]])
        y=np.array([0,0,0,0,0,1,1,1])
        for method in ['jitter','smote','bsmote','adasyn']:
            out, labels=resample(X,y,method,np.array([True,False,False]),np.random.default_rng(3))
            self.assertTrue(np.isin(out[:,1:],[0,1]).all())
            np.testing.assert_array_equal(out[:,1:].sum(1),np.ones(len(out)))
            np.testing.assert_array_equal(out[:len(X)],X)

    def test_no_borderline_seed_no_fallback(self):
        X=np.array([[0.],[.1],[.2],[.3],[100.],[101.]])
        y=np.array([0,0,0,0,1,1])
        z,_=smote_like(X,y,k=1,borderline=True,rng=np.random.default_rng(1))
        self.assertEqual(len(z),len(X))

    def test_summary_masks_and_sample_sd(self):
        row={}
        for q in range(3):
            for key,name in RECORD_TYPES.items():
                row[f'AnaKategori=0, SoruNo={q}, {name}']=0
            row[f'AnaKategori=0, SoruNo={q}, ToplamSüre']=q+1
            row[f'AnaKategori=0, SoruNo={q}, İlkTıklamaYanlış']=1
            row[f'AnaKategori=0, SoruNo={q}, CevapDoğruMu']=[1,-1,0][q]
        s=summarize_learnmate(pd.DataFrame([row])).iloc[0]
        self.assertEqual(s.Dogruluk_Orani,.5)
        self.assertEqual(s.Std_Sure,1.)
        self.assertEqual(s.Toplam_Gorev_Suresi,6.)
        self.assertAlmostEqual(s.Durtusellik_Indeksi,1/3)

    def test_model_order_and_permutation_independence(self):
        p={'dt':dict(max_depth=2),'rf':dict(n_estimators=3,max_depth=2)}
        with patch.object(C,'OUTER_SPLITS',2),patch.object(C,'OUTER_REPEATS',1):
            a=run_repeated_cv('test',self.X,self.y,p,None,self.settings,permutation=True,verbose=False)
            b=run_repeated_cv('test',self.X,self.y,dict(reversed(list(p.items()))),None,self.settings,permutation=False,verbose=False)
        cols=['model','fold','student_index']
        aa=a['predictions'].sort_values(cols).reset_index(drop=True)
        bb=b['predictions'].sort_values(cols).reset_index(drop=True)
        pd.testing.assert_frame_equal(aa,bb)

    def test_nested_synthetic_smoke(self):
        with patch.object(C,'OUTER_SPLITS',2),patch.object(C,'OUTER_REPEATS',1),patch.object(C,'INNER_SPLITS',2):
            r=run_repeated_cv('test',self.X,self.y,None,{'dt':{'max_depth':[1,2]}},self.settings,permutation=False,verbose=False)
        self.assertEqual(len(r['chosen_params']['dt']),2)
        self.assertEqual(len(r['predictions']),40)

    def test_selection_synthetic_smoke(self):
        import tez_ml.cv as cv
        with patch.object(C,'OUTER_SPLITS',2),patch.object(C,'OUTER_REPEATS',1), patch.dict(C.TARGET_SETTINGS,{'test':self.settings}), patch.dict(cv.GRIDS,{'test':{'dt':{'max_depth':[1,2]}}}), patch.dict(cv.FIXED_PARAMS,{'teacher_adhd':{'dt':{'max_depth':1}}}),patch.object(cv,'PERF_SAMPLERS',['smote','bsmote','adasyn','jitter']):
            r=run_perfectionism('test',self.X,self.y,verbose=False)
        self.assertEqual(len(r['sampler_scores']),4)
        self.assertIn('dt',r['chosen_params'])


    def test_final_params_match_thesis_tables(self):
        from tez_ml.models import final_params, FIXED_PARAMS, FINAL_SELECTED_PARAMS
        self.assertEqual(final_params('anxiety')['svm'], dict(C=0.5, gamma=0.01))      # Tablo 6
        self.assertEqual(final_params('student_adhd')['svm'], dict(C=5, gamma=0.01))   # Tablo 6
        self.assertEqual(final_params('teacher_adhd')['svm'], dict(C=2.0, gamma='scale'))  # Tablo 5
        self.assertEqual(set(FIXED_PARAMS), {'teacher_adhd', 'teacher_bcdo'})
        self.assertEqual({t: len(v) for t, v in C.FEATURE_POOLS.items()},
                         {'teacher_adhd': 18, 'teacher_bcdo': 15, 'anxiety': 18, 'student_adhd': 19, 'perfectionism': 18})
        self.assertTrue(all(s['design'] == 'fixed_5x5' for s in C.TARGET_SETTINGS.values()))


if __name__ == '__main__':
    unittest.main()
