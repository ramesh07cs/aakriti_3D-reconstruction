import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from aakriti import selector
from aakriti_pipeline.stages.level9 import graph_metrics
from aakriti_pipeline.stages.level9_inputs import policy


class Level9Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        cls.cfg, _ = policy(SimpleNamespace(guard=SimpleNamespace(resolve=lambda path: root / path)))

    def test_geometric_error_is_explicit_rejection(self):
        row = dict(branch="lightglue", estimation_status="F_ESTIMATION_ERROR", matching_status="PASS",
                   f_valid=False, unique_inliers=0, unique_matches=8, unique_inlier_ratio=0.)
        result = selector.evaluate_branch(row, self.cfg)
        self.assertFalse(result["eligible"])
        self.assertIn("NO_VALID_F", result["rejection_reasons"])
        self.assertIsNone(result["quality_score"])

    def test_strict_f_and_hull_boundaries(self):
        row = dict(branch="sift", estimation_status="ESTIMATED", matching_status="PASS", f_valid=True,
                   unique_inliers=15, unique_matches=60, unique_inlier_ratio=.25,
                   f_sv3_over_sv2=0., f_sv2_over_sv1=.5, fg_grid_occupancy_a=.10, fg_grid_occupancy_b=.10,
                   sampson_px_unique_inlier_median=1., sampson_px_unique_inlier_p90=2.,
                   hull_coverage_a=.01, hull_coverage_b=.01)
        self.assertTrue(selector.evaluate_branch(row, self.cfg)["eligible"])
        for name, value in (("f_sv3_over_sv2", 1e-6), ("f_sv2_over_sv1", 1e-12), ("hull_coverage_a", 0.)):
            with self.subTest(name=name):
                self.assertFalse(selector.evaluate_branch(dict(row, **{name: value}), self.cfg)["eligible"])

    def test_graph_keeps_isolated_images(self):
        rings = {"a": "bottom", "b": "bottom", "c": "mid", "d": "extra"}
        result = graph_metrics(rings, [("a", "b"), ("b", "c")], rings)
        self.assertEqual(result["component_sizes"], [3, 1])
        self.assertEqual(result["isolated_ids"], ["d"])
        self.assertEqual(result["bridge_edges"], [["a", "b"], ["b", "c"]])
        self.assertEqual(result["articulation_ids"], ["b"])
        self.assertEqual(result["ring_pair_edges"], {"bottom|bottom": 1, "bottom|mid": 1})

    def test_cross_detector_coordinate_overlap_does_not_merge_layout(self):
        xy = np.array([[8., 7.], [9., 6.]], dtype=np.float32)
        first = selector.build_layout("a", xy, xy)
        second = selector.build_layout("b", xy[:1], xy)
        np.testing.assert_array_equal(first.xy, np.concatenate((xy, xy)))
        np.testing.assert_array_equal(selector.map_native_indices([[1, 1]], "lightglue", first, second), [[3, 2]])
