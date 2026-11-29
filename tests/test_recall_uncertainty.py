import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recall_uncertainty import paired_recall_intervals


class RecallUncertaintyTests(unittest.TestCase):
    def setUp(self):
        self.baseline = pd.DataFrame([
            {"image_id": "a", "tp": 1, "fn": 1, "n_gt": 2},
            {"image_id": "b", "tp": 3, "fn": 0, "n_gt": 3},
        ])
        self.perturbed = pd.DataFrame([
            {"image_id": "b", "tp": 2, "fn": 1, "n_gt": 3, "perturbation": "noise", "level": 1},
            {"image_id": "a", "tp": 0, "fn": 2, "n_gt": 2, "perturbation": "noise", "level": 1},
        ])

    def test_paired_resampling_uses_pooled_counts_and_is_reproducible(self):
        result = paired_recall_intervals(self.baseline, self.perturbed, replicates=1000, seed=7)
        row = result.iloc[0]
        self.assertAlmostEqual(row["recall_change_pp"], -40)
        samples = np.random.default_rng(7).choice(np.arange(2), size=(1000, 2), replace=True)
        gt = np.array([2, 3])[samples].sum(axis=1)
        diffs = 100 * (np.array([0, 2])[samples].sum(axis=1) - np.array([1, 3])[samples].sum(axis=1)) / gt
        np.testing.assert_allclose([row["ci95_lower_pp"], row["ci95_upper_pp"]], np.quantile(diffs, [0.025, 0.975]))
        pd.testing.assert_frame_equal(
            result, paired_recall_intervals(self.baseline, self.perturbed, replicates=1000, seed=7)
        )

    def test_board_stratification_keeps_fixed_board_composition(self):
        manifest = pd.DataFrame([{"image_id": "a", "board_id": "01"}, {"image_id": "b", "board_id": "02"}])
        row = paired_recall_intervals(self.baseline, self.perturbed, manifest, replicates=100).iloc[0]
        self.assertAlmostEqual(row["ci95_lower_pp"], -40)
        self.assertAlmostEqual(row["ci95_upper_pp"], -40)

    def test_rejects_missing_or_duplicate_images_and_invalid_counts(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            paired_recall_intervals(self.baseline, self.perturbed.iloc[:1])
        with self.assertRaisesRegex(ValueError, "one row per"):
            paired_recall_intervals(self.baseline, pd.concat([self.perturbed, self.perturbed.iloc[:1]]))
        invalid = self.perturbed.copy()
        invalid.loc[0, "fn"] = -1
        with self.assertRaisesRegex(ValueError, "invalid counts"):
            paired_recall_intervals(self.baseline, invalid)


if __name__ == "__main__":
    unittest.main()
