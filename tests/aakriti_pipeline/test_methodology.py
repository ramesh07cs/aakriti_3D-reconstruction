import copy
import unittest

from _fixtures import GENERIC_CONFIG
from aakriti_pipeline import methodology as M
from aakriti_pipeline.config import parse_config
from aakriti_pipeline.errors import ConfigError


class MethodologyTests(unittest.TestCase):
    def test_locked_values_match_original_code(self):
        results = M.verify_against_original()
        failed = [r for r in results if not r[1]]
        self.assertEqual(failed, [])
        self.assertGreaterEqual(len(results), 7)

    def test_locked_values(self):
        self.assertEqual(M.PREPROCESSING, {"max_long_edge": 2048, "allow_upscale": False, "resampling": "LANCZOS",
                                           "output_format": "PNG", "png_compress_level": 6,
                                           "normalize_exif_orientation": True})
        self.assertEqual(M.FOREGROUND_WEIGHTS, {"hog": 0.40, "dhash": 0.30, "hsv": 0.20, "aspect": 0.10})
        self.assertAlmostEqual(sum(M.FOREGROUND_WEIGHTS.values()), 1.0)
        self.assertEqual((M.PAIRING["sequence_window"], M.PAIRING["adjacent_ring_top_k"],
                          M.PAIRING["nonadjacent_ring_top_k"]), (3, 6, 3))
        self.assertIsNone(M.PAIRING["minimum_similarity_threshold"])
        self.assertEqual((M.SEGMENTATION["model"], M.SEGMENTATION["threshold"]), ("u2net", 128))

    def test_methodology_is_not_configurable(self):
        base = copy.deepcopy(GENERIC_CONFIG)
        for seg in ({"threshold": 100}, {"model": "isnet-general-use"}, {"cpu_threads": 0}, {"cpu_threads": True},
                    {"weights_dir": "../x"}, {"unknown": 1}):
            with self.assertRaises(ConfigError, msg=str(seg)):
                parse_config(dict(base, segmentation=seg))
        for bad in ({"basis": "random", "closed_loop": True}, {"basis": "filename_sequence"},
                    {"basis": "filename_sequence", "closed_loop": "yes"}, "filename"):
            with self.assertRaises(ConfigError, msg=str(bad)):
                parse_config(dict(base, within_ring_order=bad))
        ok = parse_config(dict(base, within_ring_order={"basis": "exif_capture_time", "closed_loop": False},
                               segmentation={"cpu_threads": 2}, experiment_id="multi_object_v1"))
        self.assertEqual(parse_config(ok.to_dict()), ok)


class ExampleConfigTests(unittest.TestCase):
    def test_levels_1_3_template_is_valid_and_declares_nothing_it_should_not(self):
        from pathlib import Path
        from aakriti_pipeline.config import load_config
        cfg = load_config(Path(__file__).resolve().parents[2] / "configs/pipeline/levels_1_3.example.json")
        self.assertIsNone(cfg.within_ring_order)  # capture order must be declared per object, never assumed
        self.assertEqual(cfg.approval_stages, ("l02_pilot", "l02_mask_verification"))
        self.assertTrue(all(r.expected_images is None for r in cfg.rings))  # no hardcoded counts


if __name__ == "__main__":
    unittest.main()
