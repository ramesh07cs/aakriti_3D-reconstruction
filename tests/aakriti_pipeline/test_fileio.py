import csv
import json
import tempfile
import unittest
from pathlib import Path

from aakriti_pipeline.errors import IntegrityError, PipelineError
from aakriti_pipeline.fileio import (atomic_write_bytes, atomic_write_json, read_csv, read_json,
                                     sha256_bytes, sha256_file, sha256_json, write_csv_exclusive,
                                     write_json_exclusive)


class FileIOTests(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.addCleanup(self._t.cleanup)
        self.dir = Path(self._t.name)

    def test_streaming_hash_matches_across_chunk_sizes(self):
        p = self.dir / "big.bin"
        data = bytes(range(256)) * 5000
        p.write_bytes(data)
        self.assertEqual(sha256_file(p), sha256_bytes(data))
        self.assertEqual(sha256_file(p, chunk=7), sha256_bytes(data))
        self.assertEqual(sha256_bytes(b""), sha256_file(self._empty()))

    def _empty(self):
        p = self.dir / "empty"
        p.write_bytes(b"")
        return p

    def test_json_hash_is_key_order_independent(self):
        self.assertEqual(sha256_json({"a": 1, "b": [1, 2]}), sha256_json({"b": [1, 2], "a": 1}))

    def test_atomic_json_roundtrip_and_replace(self):
        p = self.dir / "s.json"
        atomic_write_json(p, {"v": 1})
        atomic_write_json(p, {"v": 2})
        self.assertEqual(read_json(p), {"v": 2})
        self.assertEqual([x.name for x in self.dir.iterdir()], ["s.json"])

    def test_atomic_write_failure_leaves_original(self):
        p = self.dir / "s.json"
        atomic_write_json(p, {"v": 1})
        with self.assertRaises(TypeError):
            atomic_write_json(p, {"v": object()})  # not serializable
        self.assertEqual(read_json(p), {"v": 1})
        atomic_write_bytes(p, b"{}")
        self.assertEqual([x.name for x in self.dir.iterdir()], ["s.json"])

    def test_exclusive_writers_refuse_overwrite(self):
        p = self.dir / "a.json"
        write_json_exclusive(p, {"a": 1})
        with self.assertRaises(FileExistsError):
            write_json_exclusive(p, {"a": 2})
        self.assertEqual(read_json(p), {"a": 1})
        c = self.dir / "a.csv"
        write_csv_exclusive(c, ["x", "y"], [{"x": 1, "y": "a,b"}, {"x": 2, "y": "c"}])
        with self.assertRaises(FileExistsError):
            write_csv_exclusive(c, ["x"], [])
        self.assertEqual(read_csv(c), [{"x": "1", "y": "a,b"}, {"x": "2", "y": "c"}])

    def test_read_errors(self):
        with self.assertRaises(PipelineError):
            read_json(self.dir / "missing.json")
        (self.dir / "bad.json").write_text("{oops")
        with self.assertRaises(IntegrityError):
            read_json(self.dir / "bad.json")


if __name__ == "__main__":
    unittest.main()
