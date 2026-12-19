import os
import subprocess
import unittest

from _fixtures import ProjectCase
from aakriti_pipeline.errors import PathSafetyError, ProtectedPathError
from aakriti_pipeline.paths import PathGuard

O, S = "pot", "s01"


class PathTests(ProjectCase):
    def setUp(self):
        super().setUp()
        self.guard = PathGuard(self.root, self.root / "baseline_protection/manifests/test-baseline")
        self.ns, self.data_ns = self.guard.ensure_namespace(O, S)

    def test_namespace_layout(self):
        self.assertEqual(self.ns, self.root / "runs" / O / S)
        self.assertEqual(self.data_ns, self.root / "data" / "objects" / O / S)
        self.assertTrue(self.ns.is_dir() and self.data_ns.is_dir())

    def test_valid_write_target(self):
        t = self.guard.check_write(self.ns / "stage-1" / "a.json", O, S)
        self.assertEqual(t, self.ns / "stage-1" / "a.json")
        self.guard.check_write(self.data_ns / "processed" / "x.png", O, S)

    def test_traversal_rejected(self):
        for bad in ["runs/pot/s01/../../../src/aakriti/x.py", "../outside.txt",
                    str(self.ns) + "/../../../x", "runs\\pot\\s01\\..\\..\\..\\x"]:
            with self.assertRaises(PathSafetyError, msg=bad):
                self.guard.check_write(bad, O, S)

    def test_outside_root_and_absolute_rejected(self):
        outside = self.root.parent / "elsewhere.txt"
        with self.assertRaises(PathSafetyError):
            self.guard.check_write(outside, O, S)

    def test_unsafe_names_rejected(self):
        for name in ["CON", "nul.txt", "a:b", "a?.json", "trail.", "trail ", "a|b", "a\x01b"]:
            with self.assertRaises(PathSafetyError, msg=name):
                self.guard.check_write(self.ns / "stage-1" / name, O, S)

    def test_protected_baseline_files_rejected(self):
        for rel in ["src/aakriti/legacy.py", "scripts/run_legacy.py", "config.json",
                    "runs/level1-20260101-000000-000001/summary.json", "data/raw/Buddha/img_001.jpg",
                    "defense/notes.md", "project_audit.md"]:
            for overwrite in (False, True):
                with self.assertRaises(ProtectedPathError, msg=rel):
                    self.guard.check_write(rel, O, S, overwrite=overwrite)

    def test_protected_check_is_case_insensitive(self):
        for rel in ["SRC/AAKRITI/LEGACY.PY", "Project_Audit.md", "RUNS/level1-20260101-000000-000001/summary.json"]:
            with self.assertRaises(PathSafetyError, msg=rel):
                self.guard.check_write(rel, O, S, overwrite=True)

    def test_legacy_namespace_and_other_object_rejected(self):
        with self.assertRaises(ProtectedPathError):
            self.guard.check_write("runs/level1-20260101-000000-000001/new.json", O, S)
        with self.assertRaises(ProtectedPathError):
            self.guard.check_write("runs/other/s01/a.json", O, S)
        with self.assertRaises(ProtectedPathError):
            self.guard.check_write("runs/pot/s02/a.json", O, S)
        with self.assertRaises(ProtectedPathError):
            self.guard.check_write("data/processed/pot.png", O, S)
        with self.assertRaises(ProtectedPathError):
            self.guard.check_write("runs/pot/S01/a.json", O, S)  # case variant is not our namespace

    def test_namespace_root_itself_and_overwrite(self):
        with self.assertRaises(ProtectedPathError):
            self.guard.check_write(self.ns, O, S)
        f = self.ns / "stage-1"
        f.mkdir()
        (f / "a.json").write_text("{}")
        with self.assertRaises(PathSafetyError):
            self.guard.check_write(f / "a.json", O, S)
        self.guard.check_write(f / "a.json", O, S, overwrite=True)

    def test_case_variant_namespace_collision(self):
        legacy = self.root / "runs" / "Cup"
        legacy.mkdir()
        with self.assertRaises(PathSafetyError):
            self.guard.ensure_namespace("cup", "s01")

    def test_isolation_between_objects_and_sessions(self):
        self.guard.ensure_namespace("cup", "s01")
        self.guard.ensure_namespace(O, "s02")
        for o, s, other in [(O, S, "runs/cup/s01/a.json"), (O, S, "runs/pot/s02/a.json"),
                            ("cup", "s01", "runs/pot/s01/a.json")]:
            with self.assertRaises(ProtectedPathError):
                self.guard.check_write(other, o, s)

    def test_symlink_rejected(self):
        target = self.root / "src"
        link = self.ns / "evil"
        try:
            os.symlink(target, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation not permitted")
        with self.assertRaises(PathSafetyError):
            self.guard.check_write(link / "aakriti" / "new.py", O, S)

    @unittest.skipUnless(os.name == "nt", "junctions are Windows-only")
    def test_junction_rejected(self):
        link = self.ns / "junc"
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(self.root / "src")],
                           capture_output=True, text=True)
        if r.returncode != 0:
            self.skipTest("junction creation failed: " + r.stderr)
        with self.assertRaises(PathSafetyError):
            self.guard.check_write(link / "aakriti" / "new.py", O, S)
        with self.assertRaises(PathSafetyError):
            self.guard.resolve(link)
        os.rmdir(link)  # remove the junction only; never touches the target

    def test_guard_requires_valid_ids(self):
        with self.assertRaises(Exception):
            self.guard.run_root("../x", "s01")


if __name__ == "__main__":
    unittest.main()
