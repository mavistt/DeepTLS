import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from deeptls.sampler import build_exposure_rows, sample_indices, sampling_weights, summarize_draw


class SamplerTests(unittest.TestCase):
    def setUp(self):
        self.tiles = [
            {"tile_id": "a", "wsi_id": "w1", "split_v2": "train"},
            {"tile_id": "b", "wsi_id": "w2", "split_v2": "train"},
            {"tile_id": "c", "wsi_id": "w3", "split_v2": "train"},
        ]
        self.targets = [
            {"tile_id": "a", "instance_id": "p1", "class_id": "0"},
            {"tile_id": "b", "instance_id": "s1", "class_id": "1"},
            {"tile_id": "b", "instance_id": "s2", "class_id": "1"},
            {"tile_id": "c", "instance_id": "p2", "class_id": "0"},
        ]

    def test_exposure_rows_count_instances_not_wsi(self):
        rows = build_exposure_rows(self.tiles, self.targets)
        self.assertEqual([row["n_primary"] for row in rows], [1, 0, 1])
        self.assertEqual([row["n_secondary"] for row in rows], [0, 2, 0])

    def test_balanced_target_is_instance_exposure(self):
        rows = build_exposure_rows(self.tiles, self.targets)
        weights, beta, expected = sampling_weights(rows, "Balanced-50")
        self.assertIsNotNone(beta)
        self.assertAlmostEqual(expected, 0.5, places=6)
        self.assertGreaterEqual(float(weights[1]), float(weights[0]))

    def test_sampling_is_deterministic_and_reports_wsi_separately(self):
        rows = build_exposure_rows(self.tiles, self.targets)
        first, _, _ = sample_indices(rows, "Balanced-40", sample_size=20, seed=7)
        second, _, _ = sample_indices(rows, "Balanced-40", sample_size=20, seed=7)
        self.assertEqual(first.tolist(), second.tolist())
        summary = summarize_draw(rows, first)
        self.assertLessEqual(summary["unique_wsi_count"], 3)
        self.assertEqual(summary["sampled_tile_count"], 20)
        self.assertGreaterEqual(summary["instance_exposures"]["total"], 20)


if __name__ == "__main__":
    unittest.main()

