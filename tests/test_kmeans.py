"""Tests with artificial inputs only for Tables A26 and A27."""
from fractions import Fraction
from itertools import combinations_with_replacement
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from revision_analyses import kmeans, storage


class ExactTwoMeans(unittest.TestCase):
    def test_midpoint_is_inclusive_even_if_not_observed(self):
        result = kmeans.two_means([5, 1, 1, 5])
        self.assertEqual(result.cutoff, 3)
        self.assertEqual((result.lower_max, result.upper_min), (1, 5))
        self.assertEqual(kmeans.two_means([1, 1, 6, 6]).cutoff, 4)

    def test_equal_optima_choose_the_lower_split(self):
        result = kmeans.two_means([0, 1, 2])
        self.assertEqual(result.optima, 2)
        self.assertEqual((result.lower_max, result.upper_min), (0, 1))

    def test_matches_direct_within_group_squared_error(self):
        def cost(group):
            center = Fraction(sum(group), len(group))
            return sum((score - center) ** 2 for score in group)

        for values in combinations_with_replacement(range(5), 6):
            if values[0] == values[-1]:
                continue
            options = [(cost(values[:i]) + cost(values[i:]), i)
                       for i in range(1, len(values)) if values[i] != values[i - 1]]
            error, split = min(options)
            answer = kmeans.two_means(values)
            self.assertEqual(sum(x < answer.cutoff for x in values), split)
            self.assertEqual(answer.optima, sum(v == error for v, _ in options))

    def test_invalid_scores(self):
        for values in ([], [3, 3], [0, 0.3], [np.nan, 3], [1, np.inf], [[1, 2]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                kmeans.two_means(values)


class SensitivityChecks(unittest.TestCase):
    def test_cutoffs_use_training_scores_only(self):
        x = np.arange(20)
        with patch.object(kmeans, "cutoffs", wraps=kmeans.cutoffs) as fit:
            table = kmeans.label_folds("teacher_adhd", x, x >= 10, x >= 8)
        self.assertEqual(fit.call_count, 25)
        self.assertTrue(all(len(call.args[1]) == 16 for call in fit.call_args_list))
        for start in range(0, 25, 5):
            train = [c.args[1] for c in fit.call_args_list[start:start + 5]]
            np.testing.assert_array_equal(np.bincount(np.concatenate(train)), np.full(20, 4))
        self.assertEqual(len(table), 25)

    def test_single_class_and_paired_folds(self):
        x = np.arange(8, dtype=float)
        _, a, b = kmeans.ridge_metrics(x[:, None], x, np.arange(4), np.arange(4, 8),
                                       np.ones(4), np.array([0, 0, 1, 1]))
        self.assertTrue(np.isnan(a))
        self.assertEqual(b, 1)
        frame = pd.DataFrame([
            [0.7, 0.6, 0.5, 0.4], [np.nan, np.nan, 0.9, 0.8], [0.1, 0.2, np.nan, np.nan]
        ], columns=kmeans.AUC_FIELDS)
        frame = frame.assign(mae_same=[1, 2, 3], mae_other=[2, 3, 4])
        result = kmeans.paired_summary("artificial", frame)
        self.assertEqual(result["common_folds"], 1)
        self.assertEqual([result[k] for k in kmeans.AUC_FIELDS], frame.iloc[0, :4].tolist())
        self.assertEqual((result["mae_same"], result["mae_other"]), (2, 3))

    def test_refuse_repository_or_existing_destination_before_reading(self):
        with tempfile.TemporaryDirectory() as parent, patch.object(kmeans.scores, "load") as loader:
            inputs, dest = Path(parent) / "inputs", Path(parent) / "results"
            inputs.mkdir()
            dest.mkdir()
            for output in (storage.ROOT, dest, inputs / "new"):
                with self.assertRaises(ValueError):
                    kmeans.run(inputs, output)
            loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
