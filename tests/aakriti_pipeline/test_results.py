import json
import unittest

from _synthetic import APPROVER, ChainCase, pipeline_config
from aakriti_pipeline import baseline
from aakriti_pipeline.errors import IntegrityError, PathSafetyError, ProtectedPathError, StateError
from aakriti_pipeline.paths import PathGuard
from aakriti_pipeline.results import export_attempt, export_session
from aakriti_pipeline.session import Session
from aakriti_pipeline.stages import level1 as L1

SYN = {"execution_class": "synthetic"}


class ResultsExportTests(ChainCase):
    LEVEL = "l2"

    def results(self, *parts):
        return self.root.joinpath("results", "multi_object_v1", "pot", "s01", *parts)

    def test_export_session_writes_immutable_attempt_records(self):
        with self.session() as s:
            paths = export_session(s)
            names = sorted(p.name for p in paths)
            self.assertIn("l01_ingestion-a01-passed.json", names)
            self.assertIn("l02_pilot-a01-passed.json", names)
            self.assertIn("l02_mask_verification-a01-passed.json", names)
            self.assertTrue(all(p.parent == self.results("synthetic") for p in paths))
            doc = json.loads(self.results("synthetic", "l02_full_masks-a01-passed.json").read_text())
            self.assertEqual(doc["identity"], {"experiment_id": "multi_object_v1", "object": "pot", "session": "s01",
                                               "stage": "l02_full_masks", "attempt": 1, "status": "PASSED"})
            self.assertEqual((doc["execution_class"], doc["inference"]), ("synthetic", "mock"))
            self.assertEqual(doc["research_record"]["identity"]["stage"], "l02_full_masks")
            self.assertTrue(all(a["verified"] and len(a["sha256"]) == 64 for a in doc["artifacts"]))
            self.assertTrue(doc["inputs"])
            self.assertEqual(doc["attempt"]["approval"], None)
            pilot = json.loads(self.results("synthetic", "l02_pilot-a01-passed.json").read_text())
            self.assertEqual(pilot["attempt"]["approval"]["by"], APPROVER)

    def test_export_is_idempotent_and_never_rewrites(self):
        with self.session() as s:
            first = export_attempt(s, "l01_ingestion", 1)
            before = first.read_bytes()
            self.assertEqual(export_attempt(s, "l01_ingestion", 1), first)
            self.assertEqual(first.read_bytes(), before)
            first.write_text(first.read_text().replace('"state_record_sha256": "', '"state_record_sha256": "0'))
            with self.assertRaises(IntegrityError):  # a different record already exists: refuse, do not overwrite
                export_attempt(s, "l01_ingestion", 1)

    def test_status_changes_create_new_records_and_keep_old_ones(self):
        with self.session() as s:
            first = export_attempt(s, "l01_quality", 1)
            s.supersede("l01_quality", "re-measure")
            second = export_attempt(s, "l01_quality", 1)
            self.assertNotEqual(first, second)
            self.assertEqual((first.name, second.name), ("l01_quality-a01-passed.json", "l01_quality-a01-superseded.json"))
            self.assertEqual(json.loads(first.read_text())["identity"]["status"], "PASSED")
            self.assertEqual(json.loads(second.read_text())["attempt"]["superseded"]["reason"], "re-measure")

    def test_failed_attempts_are_exported(self):
        with self.session() as s:
            s.supersede("l01_catalog_verification", "x")
            s.supersede("l01_catalog", "x")
            path = export_attempt(s, "l01_catalog", 1)
            doc = json.loads(path.read_text())
            self.assertEqual(doc["identity"]["status"], "SUPERSEDED")
            from aakriti_pipeline.stages import level1_catalog as C1
            from unittest import mock

            def boom(*a, **k):
                raise IntegrityError("injected failure")
            with mock.patch.object(C1, "build_catalog_db", boom):
                self.assertEqual(C1.run_catalog(s, **SYN)[1], "FAILED")
            failed = json.loads(export_attempt(s, "l01_catalog", 2).read_text())
            self.assertEqual(failed["identity"]["status"], "FAILED")
            self.assertEqual(failed["attempt"]["failure"]["message"], "injected failure")
            self.assertEqual(failed["research_record"]["outcome"]["status"], "FAILED")

    def test_tampered_artifacts_are_not_exported(self):
        with self.session() as s:
            path = self.out_path(s, "l01_quality", "image_quality")
            path.write_text(path.read_text() + "x")
            with self.assertRaises(IntegrityError):
                export_attempt(s, "l01_quality", 1)
            self.assertFalse(self.results("synthetic", "l01_quality-a01-passed.json").exists())

    def test_running_attempts_and_unknown_attempts_are_refused(self):
        with self.session() as s:
            run = s.start_stage("l09_probe", self.script)
            with self.assertRaises(StateError):
                export_attempt(s, "l09_probe", 1)
            run.write_json("o.json", {})
            run.fail("done")
            with self.assertRaises(IntegrityError):  # stage without a research record cannot be classified
                export_attempt(s, "l09_probe", 1)
            with self.assertRaises(StateError):
                export_attempt(s, "l01_ingestion", 9)

    def test_real_and_synthetic_results_are_kept_apart(self):
        real_cfg = pipeline_config(session="s09", raw_inputs=["data/objects/pot/s09/incoming"])
        import shutil
        shutil.copytree(self.root / "data/objects/pot/s01/incoming", self.root / "data/objects/pot/s09/incoming")
        with Session(self.root, real_cfg) as s:
            # The label is what matters for separation; this fixture only exercises the folder layout.
            self.assertEqual(L1.run_ingestion(s, execution_class="real")[1], "PASSED")
            path = export_attempt(s, "l01_ingestion", 1)
        self.assertEqual(path.parent, self.root / "results/multi_object_v1/pot/s09/real")
        self.assertFalse((self.root / "results/multi_object_v1/pot/s09/synthetic").exists())

    def test_exports_are_authorized_additions_only_inside_the_namespace(self):
        with self.session() as s:
            export_session(s)
        mdir = self.root / "baseline_protection/manifests/test-baseline"
        report = baseline.verify_baseline(mdir, self.root)
        rels = set(report["authorized_additions"]) | set(report["unauthorized_additions"])
        self.assertTrue(any(r.startswith("results/multi_object_v1/pot/s01/synthetic/") for r in report["authorized_additions"]))
        self.assertFalse(any(r.startswith("results/") for r in report["unauthorized_additions"]), rels)
        stray = self.root / "results" / "other_experiment"
        stray.mkdir(parents=True)
        (stray / "x.json").write_text("{}")
        report = baseline.verify_baseline(mdir, self.root)
        self.assertIn("results/other_experiment/x.json", report["unauthorized_additions"])


class ResultsGuardTests(ChainCase):
    LEVEL = "l1"

    def test_results_guard_confines_writes(self):
        guard = PathGuard(self.root, self.root / "baseline_protection/manifests/test-baseline")
        ok = guard.check_results_write("results/multi_object_v1/pot/s01/synthetic/a.json", "multi_object_v1", "pot", "s01")
        self.assertTrue(str(ok).endswith("a.json"))
        for bad in ("results/multi_object_v1/cup/s01/a.json", "results/other/pot/s01/a.json",
                    "results/multi_object_v1/pot/s01", "runs/pot/s01/a.json", "src/aakriti/legacy.py",
                    "results/multi_object_v1/pot/s01/../../x.json"):
            with self.assertRaises((ProtectedPathError, PathSafetyError), msg=bad):
                guard.check_results_write(bad, "multi_object_v1", "pot", "s01")
        with self.assertRaises(Exception):
            guard.results_root("../x", "pot", "s01")

    def test_session_guard_does_not_open_results_for_stages(self):
        with self.session() as s:
            with self.assertRaises(ProtectedPathError):
                s.check_write(self.root / "results" / "multi_object_v1" / "pot" / "s01" / "x.json")


if __name__ == "__main__":
    unittest.main()
