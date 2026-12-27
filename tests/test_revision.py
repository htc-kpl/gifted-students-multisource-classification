"""Small, artificial cases for the supplementary analysis pipeline."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from revision_analyses import binary, continuous_scores, nested, storage


class InputBoundaries(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.parent = Path(folder.name)
        self.inputs = self.parent / "inputs"
        self.inputs.mkdir()
        self.dest = self.parent / "run"

    def test_external_empty_destination(self):
        _, output, _ = storage.locations(self.inputs, self.dest)
        self.assertEqual(output, self.dest.resolve())
        self.assertFalse(output.exists())
        output.mkdir()
        with self.assertRaises(ValueError):
            storage.locations(self.inputs, output)

    def test_disallowed_folders(self):
        for path in [storage.ROOT, storage.ROOT / "results", self.inputs / "out", self.parent]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                storage.locations(self.inputs, path)
        with self.assertRaises(ValueError):
            storage.locations(storage.ROOT, self.dest)

    def test_no_output_through_links(self):
        alias = self.parent / "alias"
        try:
            alias.symlink_to(storage.ROOT, target_is_directory=True)
        except OSError:
            self.skipTest("Cannot create a temporary directory link")
        with self.assertRaises(ValueError):
            storage.locations(self.inputs, alias / "results")

    def test_extra_column_is_rejected_without_echoing_values(self):
        bad = self.inputs / "teacher_adhd.csv"
        bad.write_text("unexpected,target_label\nfixture_value,1\n", encoding="utf-8")
        with self.assertRaises(ValueError) as caught:
            storage.read_matrix(self.inputs, "teacher_adhd")
        self.assertNotIn("fixture_value", str(caught.exception))

    def test_item_columns_only(self):
        columns = [f"Soru{i}" for i in range(1, 13)]
        data = pd.DataFrame(np.ones((135, 12), dtype=int), columns=columns)
        table = self.inputs / "bcdo_items.csv"
        data.to_csv(table, index=False)
        self.assertEqual(storage.read_items(self.inputs, "BCDO_Toplam", 12).shape, (135, 12))
        data.assign(extra=0).to_csv(table, index=False)
        with self.assertRaises(ValueError):
            storage.read_items(self.inputs, "BCDO_Toplam", 12)


class DesignChecks(unittest.TestCase):
    def test_source_and_process_removals(self):
        for target in binary.TARGETS:
            full = set(binary.columns(target, "FULL"))
            same_removed = set(binary.columns(target, "NOSAME"))
            tasks_removed = set(binary.columns(target, "NODIG"))
            demos = set(binary.C.DEMOGRAPHICS)
            tasks = set(binary.C.PROCESS_FEATURES_12)
            reports = full - tasks - demos
            teacher = target.startswith("teacher")
            same = {c for c in reports if c.startswith(("BCDO", "Vanderbilt")) == teacher}
            self.assertTrue(same)
            self.assertEqual(same_removed, full - same)
            self.assertEqual(tasks_removed, full - tasks)
            self.assertTrue(demos <= same_removed & tasks_removed)
            self.assertEqual(full, set(binary.columns(target, "NOSAMP")))

    def test_threshold_rounding(self):
        self.assertEqual(binary.cutoff("teacher_adhd", [1, 2]), 3)
        self.assertEqual(binary.cutoff("student_adhd", [1, 2]), 52)
        self.assertEqual(binary.cutoff("anxiety", [2, 4]), 5)
        self.assertEqual(binary.cutoff("teacher_bcdo", [2, 5]), 7)

    def test_no_target_in_continuous_predictors(self):
        self.assertEqual(len(continuous_scores.TASKS), 10)
        for _, total, source, _, _ in continuous_scores.MEASURES:
            for pools in (continuous_scores.standard_pools, continuous_scores.equal_pools):
                for _, features in pools(total, source):
                    self.assertNotIn(total, features)

    def test_outer_evaluation_is_separate_from_inner_selection(self):
        key = "anxiety"
        cols = binary.columns(key, "FULL")
        frame = pd.DataFrame(0, index=range(135), columns=cols)
        labels = np.arange(135) % 2
        train, held = np.arange(108), np.arange(108, 135)
        splits = []

        def transform(target, pool, x, v, y, seed):
            splits.append((set(x.index), set(v.index)))
            return x, v, list(x.columns), y

        def fit(model, target, x, y, v, w):
            return {"composite": 0.5, "convergence": 0}

        with patch.object(binary, "transform", transform), patch.object(nested, "fit", fit):
            result = nested.run((key, "FULL", 0, train, held, frame, labels))
        self.assertEqual(len(splits), 4)
        for learn, validation in splits[:-1]:
            self.assertFalse(learn & validation)
            self.assertEqual(learn | validation, set(train))
        self.assertEqual(splits[-1], (set(train), set(held)))
        self.assertEqual(result["selected"], "svm")


if __name__ == "__main__":
    unittest.main()
