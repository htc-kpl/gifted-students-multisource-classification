"""Only artificial, in-memory fixtures; no real participant data."""
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch
import json

import numpy as np
import pandas as pd

import run_analysis as runner
from check_release import check
from tez_ml.reliability import cronbach_alpha
from tez_ml.source_relationships import target_overlaps, demographic_target_distribution


class ReleaseTests(unittest.TestCase):
    def test_paths_cannot_point_inside_repository(self):
        for path in [runner.REPO, runner.REPO/'data', runner.REPO/'new'/'results']:
            with self.assertRaises(ValueError):
                runner.external_directory(path)
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(runner.external_directory(temp), Path(temp).resolve())

    def test_symlink_cannot_bypass_external_path_check(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/'alias'
            p.symlink_to(runner.REPO, target_is_directory=True)
            with self.assertRaises(ValueError):
                runner.external_directory(p/'private')

    def test_retained_demographics_budget_and_train_only_fit(self):
        rng = np.random.default_rng(9)
        n = 80
        X = pd.DataFrame({f'process{i}': rng.normal(size=n) for i in range(12)})
        X['Sinif'] = np.tile([2,3,4,5],20)
        X['Cinsiyet'] = np.tile([0,0,1,1,0,1,0,1],10)
        y = np.tile([0,1,0,0,1],16)
        for budget in [8,10]:
            pre = runner.DemographicsRetained('robust', budget).fit(X.iloc[:64], y[:64])
            self.assertEqual(len(pre.feature_names_),budget)
            self.assertEqual((~pre.is_continuous_).sum(),6)
            self.assertEqual(pre.is_continuous_.sum(),budget-6)
            center = pre.scaler_.center_.copy()
            heldout = X.iloc[64:].copy()
            heldout['process0'] = 1e10
            self.assertEqual(pre.transform(heldout).shape,(16,budget))
            np.testing.assert_array_equal(center,pre.scaler_.center_)

    def test_alpha_retains_constant_items_and_rejects_missing(self):
        items = np.array([[0,1,2],[0,2,3],[0,3,5],[0,4,6]],dtype=float)
        expected = 1.5*(1-items.var(axis=0,ddof=1).sum()/items.sum(axis=1).var(ddof=1))
        self.assertAlmostEqual(cronbach_alpha(items),expected)
        items[0,0] = np.nan
        with self.assertRaises(ValueError):
            cronbach_alpha(items)

    def test_manifest_rejects_added_and_changed_files(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            (p/'PUBLIC_MANIFEST.json').write_text(json.dumps({'files':{}}))
            self.assertEqual(check(p),[])
            (p/'unreviewed.csv').write_text('private\n')
            self.assertTrue(any('Unreviewed file' in e for e in check(p)))

    def test_export_never_writes_predictions(self):
        with tempfile.TemporaryDirectory() as temp:
            result = {'summary':pd.DataFrame({'model':['dt'],'roc_auc':[0.5]}),
                'folds':pd.DataFrame({'model':['dt'],'fit_warnings':['']}),
                'importance':{},'predictions':pd.DataFrame({'student_index':[999]}),
                'consensus':pd.DataFrame({'TN':[1]})}
            runner.write_result(result,Path(temp))
            self.assertEqual({p.name for p in Path(temp).iterdir()},
                             {'summary.csv','fit_warning_counts.csv'})

    def test_private_relationship_utilities(self):
        targets=pd.DataFrame({'a':[1,1,0,0],'b':[1,0,1,0]})
        overlaps,frequencies=target_overlaps(targets)
        self.assertEqual(overlaps.loc['a','b'],1)
        self.assertEqual(frequencies.to_list(),[1,2,1])
        groups=demographic_target_distribution(['x','x','y','y'],[1,0,0,0])
        self.assertEqual(groups.loc['x','positive_rate'],0.5)
        with self.assertRaises(ValueError):
            target_overlaps([[0,2]])

    def test_private_item_alpha_cli_contract(self):
        from run_reliability import run
        rng=np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as temp:
            parent=Path(temp)
            inputs=parent/'items';inputs.mkdir()
            for key,count in {'vanderbilt':28,'bcdo':12,'perfectionism':18,
                              'student_adhd':24,'anxiety':38}.items():
                frame=pd.DataFrame(rng.integers(0,4,size=(20,count)),
                                   columns=[f'Soru{i}' for i in range(1,count+1)])
                frame.to_csv(inputs/f'{key}_items.csv',index=False)
            run(inputs,parent/'out')
            alpha=pd.read_csv(parent/'out/cronbach_alpha.csv')
            self.assertEqual(len(alpha),len(json.loads((runner.REPO/'docs/reliability_item_keys.json').read_text())))
            self.assertEqual(set(alpha.columns),{'scale','n','items','alpha_raw'})


if __name__ == '__main__':
    unittest.main()
