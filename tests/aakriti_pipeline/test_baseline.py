import contextlib
import io
import json
import unittest
from pathlib import Path

from _fixtures import MANIFEST_REL, ProjectCase
from aakriti_pipeline.baseline import build_inventory, main as baseline_main, verify_baseline

O, S = "pot", "s01"


class BaselineTests(ProjectCase):
    def setUp(self):
        super().setUp()
        self.mdir = self.root / MANIFEST_REL
        # new files authorized by an explicit inventory
        self.inv = self.root / "baseline_protection" / "inv.json"
        self.verify = lambda **k: verify_baseline(self.mdir, self.root, **k)

    def test_untouched_tree_with_inventoried_additions_passes(self):
        # scripts/stage_script.py was added after the baseline manifest was built.
        r = self.verify()
        self.assertEqual(r["unauthorized_additions"], ["scripts/stage_script.py"])
        self.assertEqual(r["status"], "FAIL")
        build_inventory(self.mdir, self.root, self.inv, "phase test")
        r = self.verify(inventory_path=self.inv)
        self.assertEqual((r["status"], r["missing"], r["modified"]), ("PASS", [], []))
        self.assertEqual(r["authorized_additions"], ["scripts/stage_script.py"])
        self.assertEqual(r["files_rehashed"], r["expected_files"])

    def test_missing_and_modified_files_fail(self):
        build_inventory(self.mdir, self.root, self.inv)
        (self.root / "src/aakriti/legacy.py").write_bytes(b"changed")
        (self.root / "project_audit.md").unlink()
        r = self.verify(inventory_path=self.inv)
        self.assertEqual(r["status"], "FAIL")
        self.assertEqual(r["modified"], ["src/aakriti/legacy.py"])
        self.assertEqual(r["size_changed"], ["src/aakriti/legacy.py"])
        self.assertEqual(r["missing"], ["project_audit.md"])

    def test_same_size_modification_detected_by_hash(self):
        build_inventory(self.mdir, self.root, self.inv)
        (self.root / "config.json").write_bytes(b"[]\n")  # same length as "{}\n"
        r = self.verify(inventory_path=self.inv)
        self.assertEqual((r["modified"], r["size_changed"]), (["config.json"], []))

    def test_authorized_addition_later_modified_or_removed_fails(self):
        build_inventory(self.mdir, self.root, self.inv)
        (self.root / "scripts/stage_script.py").write_text("# edited\n")
        self.assertEqual(self.verify(inventory_path=self.inv)["authorized_modified"],
                         ["scripts/stage_script.py"])
        (self.root / "scripts/stage_script.py").unlink()
        r = self.verify(inventory_path=self.inv)
        self.assertEqual((r["status"], r["inventory_missing"]), ("FAIL", ["scripts/stage_script.py"]))

    def test_unlisted_new_file_in_protected_area_is_unauthorized(self):
        build_inventory(self.mdir, self.root, self.inv)
        (self.root / "scripts/sneaky.py").write_text("x")
        (self.root / "runs/level1-20260101-000000-000001/extra.json").write_text("{}")
        r = self.verify(inventory_path=self.inv)
        self.assertEqual(r["status"], "FAIL")
        self.assertEqual(r["unauthorized_additions"],
                         ["runs/level1-20260101-000000-000001/extra.json", "scripts/sneaky.py"])

    def test_pipeline_namespaces_are_authorized_additions(self):
        build_inventory(self.mdir, self.root, self.inv)
        with self.session() as s:
            self.run_stage(s, "l01_ingest")
        s.data_root.joinpath("p.txt").write_text("x")
        r = self.verify(inventory_path=self.inv)
        self.assertEqual(r["status"], "PASS", r)
        self.assertTrue(any(p.startswith("runs/pot/s01/") for p in r["authorized_additions"]))
        # a lookalike namespace without pipeline_state.json is not authorized
        fake = self.root / "runs" / "evil" / "s01"
        fake.mkdir(parents=True)
        (fake / "a.json").write_text("{}")
        self.assertEqual(self.verify(inventory_path=self.inv)["unauthorized_additions"],
                         ["runs/evil/s01/a.json"])

    def test_manifest_tampering_detected(self):
        build_inventory(self.mdir, self.root, self.inv)
        with open(self.mdir / "manifest.csv", "a", encoding="utf-8") as f:
            f.write("0" * 64 + ",1,ghost.txt\n")
        r = self.verify(inventory_path=self.inv)
        self.assertEqual(r["status"], "FAIL")
        self.assertIn("manifest file altered: manifest.csv", r["manifest_problems"])
        self.assertEqual(r["missing"], ["ghost.txt"])

    def test_report_written_outside_manifest_and_manifest_unchanged(self):
        build_inventory(self.mdir, self.root, self.inv)
        before = {p.name: p.read_bytes() for p in self.mdir.iterdir()}
        rep = self.root / "baseline_protection" / "reports"
        rep.mkdir()
        r = self.verify(inventory_path=self.inv, report_dir=rep)
        self.assertEqual(json.loads(Path(r["report"]).read_text())["status"], "PASS")
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.mdir.iterdir()})

    def test_authorized_deletion_is_recorded_not_hidden(self):
        (self.root / "project_audit.md").unlink()
        with self.assertRaises(ValueError):  # not deleted / not protected
            build_inventory(self.mdir, self.root, self.inv, deletions=[("config.json", "r", "me")])
        with self.assertRaises(ValueError):
            build_inventory(self.mdir, self.root, self.inv, deletions=[("nope.txt", "r", "me")])
        self.assertEqual(self.verify()["missing"], ["project_audit.md"])  # unauthorized by default
        build_inventory(self.mdir, self.root, self.inv,
                        deletions=[("project_audit.md", "superseded by defense copy", "owner")])
        r = self.verify(inventory_path=self.inv)
        self.assertEqual((r["status"], r["missing"], r["authorized_deletions"]),
                         ("PASS", [], ["project_audit.md"]))
        (self.root / "config.json").unlink()  # other deletions still fail
        r = self.verify(inventory_path=self.inv)
        self.assertEqual((r["status"], r["missing"]), ("FAIL", ["config.json"]))

    def test_inventory_is_write_once(self):
        build_inventory(self.mdir, self.root, self.inv)
        with self.assertRaises(FileExistsError):
            build_inventory(self.mdir, self.root, self.inv)

    def test_cli_exit_codes(self):
        build_inventory(self.mdir, self.root, self.inv)
        args = ["verify", str(self.mdir), "--root", str(self.root), "--inventory", str(self.inv)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(baseline_main(args), 0)
        (self.root / "config.json").write_bytes(b"[]\n")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(baseline_main(args), 1)


if __name__ == "__main__":
    unittest.main()
