"""Unit tests for geospatial calculations, decay modes, ranking metrics, and graph symmetry."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

from ml.geo_utils import compute_fused_scores, compute_geo_decay, haversine_km
from ml.train_and_eval import compute_recall_ndcg_at_k

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestGeoAndMetrics(unittest.TestCase):
    def test_haversine_known_landmarks(self) -> None:
        # Times Square (40.7580, -73.9855) to Empire State Building (40.7484, -73.9857)
        d = haversine_km(40.7580, -73.9855, 40.7484, -73.9857)
        self.assertGreater(d, 1.0)
        self.assertLess(d, 1.15)
        self.assertAlmostEqual(haversine_km(40.7, -74.0, 40.7, -74.0), 0.0, places=7)

    def test_decay_monotonicity_and_bounds(self) -> None:
        dists = np.array([0.0, 0.5, 1.0, 3.0, 10.0])
        for mode in ("exponential", "powerlaw", "gaussian", "adaptive"):
            dec = compute_geo_decay(dists, mode=mode, alpha=0.5, user_density=2500.0)
            self.assertAlmostEqual(float(dec[0]), 1.0, places=6)
            self.assertTrue(np.all(np.diff(dec) < 0), f"{mode} decay must strictly decrease")
            self.assertTrue(np.all((dec >= 0.0) & (dec <= 1.0)))

    def test_adaptive_decay_density_behavior(self) -> None:
        d = 2.0
        dense_dec = compute_geo_decay(d, mode="adaptive", alpha=0.5, user_density=6000.0, median_density=1500.0)
        sparse_dec = compute_geo_decay(d, mode="adaptive", alpha=0.5, user_density=150.0, median_density=1500.0)
        # Dense regions decay steeper (smaller factor at equal distance) than sparse regions
        self.assertLess(dense_dec, sparse_dec)

    def test_fused_scores_monotonic_with_weight(self) -> None:
        interest = np.array([0.9, 0.2, 0.5])
        dists = np.array([10.0, 0.2, 2.0])
        fused_pure, _, _ = compute_fused_scores(interest, dists, weight_geo=0.0)
        fused_geo, _, _ = compute_fused_scores(interest, dists, weight_geo=0.8)
        self.assertEqual(int(np.argmax(fused_pure)), 0)
        self.assertEqual(int(np.argmax(fused_geo)), 1)

    def test_recall_and_ndcg_exact(self) -> None:
        ranked = np.array([[2, 0, 1, 3], [3, 2, 1, 0]])
        gt = [{0, 1}, {3}]
        r_at_2, n_at_2 = compute_recall_ndcg_at_k(ranked, gt, k=2)
        self.assertAlmostEqual(float(r_at_2[0]), 0.5)
        self.assertAlmostEqual(float(r_at_2[1]), 1.0)
        self.assertAlmostEqual(float(n_at_2[1]), 1.0)
        expected_ndcg0 = (1.0 / np.log2(3)) / (1.0 + 1.0 / np.log2(3))
        self.assertAlmostEqual(float(n_at_2[0]), expected_ndcg0, places=6)

    def test_spatial_graph_symmetry(self) -> None:
        sp_path = PROJECT_ROOT / "data" / "processed" / "spatial_edges.npz"
        if sp_path.exists():
            adj = sparse.load_npz(sp_path)
            diff = (adj - adj.T).nnz
            self.assertEqual(diff, 0)


if __name__ == "__main__":
    unittest.main()
