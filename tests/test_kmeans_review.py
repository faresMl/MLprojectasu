"""Checks for chunked full-data Silhouette and K-Means setup."""
import unittest
import numpy as np
from sklearn.metrics import silhouette_score
from clustering_evaluation import full_silhouette_chunked
from clustering_kmeans_review import build_model

class TestKMeansReview(unittest.TestCase):
    def test_chunked_silhouette_matches_sklearn(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(131, 5))
        labels = np.repeat([0, 1, 2], [50, 40, 41])
        self.assertAlmostEqual(
            full_silhouette_chunked(x, labels, batch_rows=17),
            silhouette_score(x, labels), places=11)

    def test_singleton_cluster_behavior(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(23, 3))
        labels = np.array([0] + [1]*12 + [2]*10)
        self.assertAlmostEqual(
            full_silhouette_chunked(x, labels, batch_rows=7),
            silhouette_score(x, labels), places=11)

    def test_duplicate_rows(self):
        x = np.array([[0.,0.],[0.,0.],[0.,1.],[3.,3.],[3.,3.],[4.,3.]])
        labels = np.array([0,0,0,1,1,1])
        self.assertAlmostEqual(
            full_silhouette_chunked(x, labels, batch_rows=2),
            silhouette_score(x, labels), places=11)

    def test_model_params(self):
        m = build_model(6, "random", 20)
        self.assertEqual((m.n_clusters, m.init, m.n_init, m.random_state), (6,"random",20,42))

if __name__ == "__main__":
    unittest.main()
