import copy
import unittest

from _fixtures import GENERIC_CONFIG
from aakriti_pipeline.config import (PipelineConfig, load_config, parse_config, validate_identifier,
                                     validate_stage_id)
from aakriti_pipeline.errors import ConfigError


class ConfigTests(unittest.TestCase):
    def cfg(self, **kw):
        d = copy.deepcopy(GENERIC_CONFIG)
        d.update(kw)
        return d

    def test_valid_config(self):
        c = parse_config(self.cfg())
        self.assertIsInstance(c, PipelineConfig)
        self.assertEqual((c.object_id, c.session_id), ("pot", "s01"))
        self.assertEqual(c.ring_names_ordered(), ["top", "mid"])
        self.assertIsNone(c.rings[0].expected_images)  # no hardcoded image counts

    def test_single_ring_and_many_rings_allowed(self):
        parse_config(self.cfg(rings=[{"name": "only", "order": 0}]))
        parse_config(self.cfg(rings=[{"name": f"r{i}", "order": i, "expected_images": 10 + i}
                                     for i in range(6)]))

    def test_hash_is_stable_and_sensitive(self):
        a, b = parse_config(self.cfg()), parse_config(self.cfg())
        self.assertEqual(a.sha256, b.sha256)
        self.assertNotEqual(a.sha256, parse_config(self.cfg(rotation_step_deg=10)).sha256)

    def test_roundtrip_through_dict(self):
        c = parse_config(self.cfg(tools={"colmap": "C:/tools/colmap.exe"}, rotation_step_deg=15))
        self.assertEqual(parse_config(c.to_dict()), c)

    def test_load_config_file(self):
        import json, tempfile, pathlib
        with tempfile.TemporaryDirectory() as t:
            p = pathlib.Path(t) / "c.json"
            p.write_text(json.dumps(self.cfg()), encoding="utf-8")
            self.assertEqual(load_config(p).object_id, "pot")

    def test_invalid_identifiers(self):
        for bad in ["", "Pot", "../x", "a/b", "a\\b", "con", "nul", "x" * 60, "-a", "a b", "a.b",
                    "level1-20261219-105115", None, 5]:
            with self.assertRaises(ConfigError, msg=repr(bad)):
                validate_identifier(bad, "object")
        for bad in ["", "L1", "a-b", "1a", "a/b", None]:
            with self.assertRaises(ConfigError, msg=repr(bad)):
                validate_stage_id(bad)

    def test_invalid_configs(self):
        bad_cases = {
            "unknown key": self.cfg(extra=1),
            "bad version": self.cfg(config_version="9"),
            "bad object": self.cfg(object="Pot!"),
            "empty raw": self.cfg(raw_inputs=[]),
            "absolute raw": self.cfg(raw_inputs=["C:/data"]),
            "traversal raw": self.cfg(raw_inputs=["data/../../x"]),
            "no rings": self.cfg(rings=[]),
            "dup ring name": self.cfg(rings=[{"name": "a", "order": 0}, {"name": "a", "order": 1}]),
            "dup ring order": self.cfg(rings=[{"name": "a", "order": 0}, {"name": "b", "order": 0}]),
            "neg order": self.cfg(rings=[{"name": "a", "order": -1}]),
            "min>expected": self.cfg(rings=[{"name": "a", "order": 0, "min_images": 5,
                                             "expected_images": 3}]),
            "bool count": self.cfg(rings=[{"name": "a", "order": 0, "expected_images": True}]),
            "ring extra key": self.cfg(rings=[{"name": "a", "order": 0, "count": 3}]),
            "bad capture order": self.cfg(capture_order="random"),
            "bad step": self.cfg(rotation_step_deg=0),
            "bad tools": self.cfg(tools={"colmap": 5}),
            "bad approval stage": self.cfg(approval_stages=["L9"]),
            "bad extensions": self.cfg(image_extensions=["jpg"]),
        }
        for name, d in bad_cases.items():
            with self.assertRaises(ConfigError, msg=name):
                parse_config(d)
        d = self.cfg()
        del d["object"]
        with self.assertRaises(ConfigError):
            parse_config(d)
        with self.assertRaises(ConfigError):
            parse_config([])


if __name__ == "__main__":
    unittest.main()
