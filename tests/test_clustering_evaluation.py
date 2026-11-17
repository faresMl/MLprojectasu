"""Fast unit tests; use python -m unittest discover -s tests -v."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from clustering_evaluation import (
    ari_on_same_rows,
    evaluate_labels,
    load_and_check_cohorts,
    make_cohorts,
    save_cohorts,
)


class TestSharedEvaluation(unittest.TestCase):
    def setUp(self):
        self.train = np.array([
            [0.0, 0.0],
            [0.0, 0.0],
            [0.2, 0.1],
            [9.0, 9.0],
            [9.0, 9.0],
            [9.2, 9.1],
        ])
        self.validation = np.array([
            [0.1, 0.0],
            [0.2, 0.1],
            [9.0, 9.2],
            [9.1, 9.1],
        ])
        self.train_ids = np.arange(100, 106)
        self.val_ids = np.arange(200, 204)

    def test_01_cohorts_deterministic_and_unique_counts(self):
        first = make_cohorts(self.train, self.train_ids, self.val_ids, common_rows=4, silhouette_rows=3)
        second = make_cohorts(self.train, self.train_ids, self.val_ids, common_rows=4, silhouette_rows=3)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        self.assertEqual(len(first["common_train_positions"]), 4)
        self.assertEqual(len(first["unique_train_positions"]), 4)
        self.assertEqual(int(first["unique_train_profile_counts"].sum()), 6)
        self.assertEqual(len(first["validation_positions"]), 4)

    def test_02_saved_cohorts_reload_and_detect_data_changes(self):
        cohorts = make_cohorts(self.train, self.train_ids, self.val_ids, common_rows=4, silhouette_rows=3)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            save_cohorts(path, cohorts, self.train, self.validation, self.train_ids, self.val_ids)
            loaded, _ = load_and_check_cohorts(path, self.train, self.validation, self.train_ids, self.val_ids)
            np.testing.assert_array_equal(loaded["unique_train_positions"], cohorts["unique_train_positions"])
            modified = self.train.copy()
            modified[0, 0] = 20
            with self.assertRaisesRegex(ValueError, "train_matrix_sha256"):
                load_and_check_cohorts(path, modified, self.validation, self.train_ids, self.val_ids)

    def test_03_common_metrics_and_explicit_noise_policy(self):
        labels = np.array([0, 0, 1, 1])
        result = evaluate_labels(self.validation, labels, silhouette_positions=np.arange(4))
        self.assertEqual(result["n_scored_rows"], 4)
        self.assertIsNotNone(result["silhouette"])
        self.assertEqual(result["n_clusters_excluding_noise"], 2)
        noisy = evaluate_labels(self.validation, np.array([0, 0, 1, -1]))
        self.assertEqual(noisy["n_noise"], 1)
        self.assertEqual(noisy["noise_fraction"], .25)
        self.assertIsNotNone(noisy["davies_bouldin"])

    def test_04_ari_requires_identical_row_ids(self):
        x = np.array([0, 0, 1, 1])
        y = np.array([1, 1, 0, 0])
        ids = np.arange(4)
        self.assertAlmostEqual(ari_on_same_rows(x, y, ids, ids), 1.0)
        with self.assertRaisesRegex(ValueError, "matching row IDs"):
            ari_on_same_rows(x, y, ids, ids[::-1])

    def test_05_tiny_edge_case_all_noise(self):
        result = evaluate_labels(self.validation, np.array([-1, -1, -1, -1]))
        self.assertEqual(result["n_clusters_excluding_noise"], 0)
        self.assertIsNone(result["silhouette"])
        self.assertEqual(result["n_noise"], 4)


if __name__ == "__main__":
    unittest.main()
