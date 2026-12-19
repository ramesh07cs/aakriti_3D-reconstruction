"""Tests for the minimal Phase 1B infrastructure extensions made in Phase 2."""
import json
import unittest
from dataclasses import replace

from _fixtures import ProjectCase
from aakriti_pipeline import state as st
from aakriti_pipeline.errors import ConfigError, PathSafetyError, UpstreamError
from aakriti_pipeline.research import stage_run

O, S = "pot", "s01"


class DataDirectoryTests(ProjectCase):
    def test_data_writes_are_bound_to_running_attempts(self):
        with self.session() as s:
            run = s.start_stage("l01_probe", self.script)
            target = run.data_path("processed/a.txt")
            target.parent.mkdir(parents=True)
            target.write_text("x")
            rec = run.register_output(target, "working_image")
            self.assertTrue(rec["path"].startswith(f"data/objects/{O}/{S}/{run.run_dir.name}/"))
            with self.assertRaises(PathSafetyError):  # write-once: never overwrite
                run.data_path("processed/a.txt")
            with self.assertRaises(PathSafetyError):  # not a running attempt directory
                s.check_write(s.data_root / "loose.txt")
            with self.assertRaises(PathSafetyError):
                s.check_write(s.data_root / "operator_inputs" / "x.csv")
            run.write_json("o.json", {})
            run.succeed()
            with self.assertRaises(PathSafetyError):  # sealed after the attempt ends
                s.check_write(run.data_dir / "processed" / "late.txt")

    def test_data_outputs_are_hash_verified_upstream_artifacts(self):
        with self.session() as s:
            run = s.start_stage("l01_probe", self.script)
            p = run.data_path("x.bin")
            p.parent.mkdir(parents=True)
            p.write_bytes(b"data")
            run.register_output(p, "working_image")
            run.write_json("o.json", {})
            run.succeed()
            self.assertEqual(s.verify_all(), [])
            p.write_bytes(b"DATA")
            self.assertEqual(len(s.verify_all()), 1)

    def test_operator_inputs_are_allowed_as_external_inputs_only(self):
        with self.session() as s:
            folder = s.data_root / "operator_inputs"
            folder.mkdir()
            (folder / "pilot.csv").write_text("a\n")
            run = s.start_stage("l01_probe", self.script,
                                external_inputs=[f"data/objects/{O}/{S}/operator_inputs/pilot.csv"])
            run.write_json("o.json", {})
            run.succeed()
            a = s.state.latest(s.state.load(), "l01_probe")
            self.assertEqual([i["kind"] for i in a["inputs"]], ["external"])
            with self.assertRaises(PathSafetyError):
                s.start_stage("l01_probe2", self.script, external_inputs=["config.json"])


class PackageScriptTests(ProjectCase):
    def test_package_modules_are_accepted_as_stage_code_and_hashed(self):
        import aakriti_pipeline.stages.level1 as module
        with self.session() as s:
            run = s.start_stage("l01_probe", module.__file__)
            run.write_json("o.json", {})
            run.succeed()
            a = s.state.latest(s.state.load(), "l01_probe")
            self.assertEqual(a["script"]["path"], "pkg:aakriti_pipeline/stages/level1.py")
            self.assertEqual(len(a["script"]["sha256"]), 64)
            with self.assertRaises(PathSafetyError):  # arbitrary files outside the project/package are refused
                s.start_stage("l01_probe3", str(self.root.parent / "elsewhere.py"))


class LineageTests(ProjectCase):
    def run_ok(self, s, stage, upstream=()):
        run = s.start_stage(stage, self.script, upstream=upstream)
        run.write_json("o.json", {"s": stage})
        run.succeed()

    def test_stale_and_inconsistent_lineage(self):
        with self.session() as s:
            self.run_ok(s, "a1")
            self.run_ok(s, "b1", ["a1"])
            self.run_ok(s, "c1", ["b1"])
            for stage in ("c1", "b1", "a1"):
                s.supersede(stage, "rebuild")
            self.run_ok(s, "a1")  # a1 attempt 2
            self.run_ok(s, "b1", ["a1"])  # b1 attempt 2 from a1#2
            self.run_ok(s, "c1", ["b1"])  # consistent chain again
            s.supersede("c1", "x")
            s.supersede("a1", "rebuild again")
            self.run_ok(s, "a1")  # a1#3: b1#2 is now stale
            with self.assertRaises(UpstreamError) as ctx:
                self.run_ok(s, "c1", ["b1"])
            self.assertIn("stale lineage", str(ctx.exception))
            self.run_ok(s, "x1", ["a1"])  # a fresh branch from the current a1 is fine

    def test_superseded_upstreams_are_rejected(self):
        with self.session() as s:
            self.run_ok(s, "a1")
            s.supersede("a1", "x")
            with self.assertRaises(UpstreamError):
                self.run_ok(s, "b1", ["a1"])

    def test_diamond_requires_one_attempt_of_each_ancestor(self):
        with self.session() as s:
            self.run_ok(s, "a1")
            self.run_ok(s, "b1", ["a1"])
            self.run_ok(s, "c1", ["a1"])
            s.supersede("c1", "x")
            s.supersede("a1", "x")  # b1#1 stays PASSED but belongs to the old a1
            self.run_ok(s, "a1")
            self.run_ok(s, "c1", ["a1"])
            with self.assertRaises(UpstreamError):
                self.run_ok(s, "d1", ["b1", "c1"])  # b1 from a1#1, c1 from a1#2
            s.supersede("b1", "x")
            self.run_ok(s, "b1", ["a1"])
            self.run_ok(s, "d1", ["b1", "c1"])  # both from a1#2: consistent


class ResearchRecordContractTests(ProjectCase):
    def test_labels_are_validated_before_any_attempt_exists(self):
        with self.session() as s:
            with self.assertRaises(ConfigError):  # mock inference is synthetic-only
                with stage_run(s, "l01_probe", script=self.script, execution_class="real", inference="mock"):
                    pass
            with self.assertRaises(ConfigError):
                with stage_run(s, "l01_probe", script=self.script, execution_class="imaginary"):
                    pass
            with self.assertRaises(ConfigError):  # approval stage must be configured as such
                with stage_run(s, "l09_x", script=self.script, execution_class="synthetic", requires_approval=True):
                    pass
            self.assertEqual(s.state.load()["stages"], {})

    def test_expected_failures_are_recorded_and_unexpected_errors_reraised(self):
        with self.session() as s:
            with stage_run(s, "l01_probe", script=self.script, execution_class="synthetic") as (run, rec):
                run.write_json("partial.json", {"x": 1})
                rec.measure("seen", 1, "items")
                raise ConfigError("expected research failure")
            a = s.state.latest(s.state.load(), "l01_probe")
            self.assertEqual((a["status"], a["failure"]["type"]), (st.FAILED, "ConfigError"))
            self.assertEqual({o["role"] for o in a["outputs"]}, {"output", "research_record"})
            with self.assertRaises(ZeroDivisionError):
                with stage_run(s, "l01_probe", script=self.script, execution_class="synthetic") as (run, rec):
                    run.write_json("partial.json", {"x": 2})
                    1 / 0
            a = s.state.latest(s.state.load(), "l01_probe")
            self.assertEqual((a["attempt"], a["status"], a["failure"]["type"]), (2, st.FAILED, "ZeroDivisionError"))
            rec_path = next(o["path"] for o in a["outputs"] if o["role"] == "research_record")
            doc = json.loads((self.root / rec_path).read_text())
            self.assertEqual(doc["outcome"]["failure"]["type"], "ZeroDivisionError")
            self.assertEqual(len(s.state.load()["stages"]["l01_probe"]["attempts"]), 2)  # attempt 1 preserved

    def test_approval_stage_ends_needs_approval_and_record_says_pending(self):
        cfg = replace(self.config, approval_stages=("l01_probe",))
        with self.session(cfg) as s:
            with stage_run(s, "l01_probe", script=self.script, execution_class="synthetic",
                           requires_approval=True) as (run, rec):
                run.write_json("o.json", {})
            a = s.state.latest(s.state.load(), "l01_probe")
            self.assertEqual(a["status"], st.NEEDS_APPROVAL)
            path = next(o["path"] for o in a["outputs"] if o["role"] == "research_record")
            doc = json.loads((self.root / path).read_text())
            self.assertEqual(doc["human_review"]["status"], "PENDING")
            self.assertEqual(doc["outcome"]["status"], "NEEDS_APPROVAL")


if __name__ == "__main__":
    unittest.main()
