import json
import unittest

from _fixtures import ProjectCase, make_config
from aakriti_pipeline import state as st
from aakriti_pipeline.errors import (ApprovalError, CrossObjectError, IntegrityError, LockError,
                                     PathSafetyError, ProtectedPathError, StateError,
                                     TransitionError, UpstreamError)
from aakriti_pipeline.fileio import read_json

O, S = "pot", "s01"


class SessionTests(ProjectCase):
    def state_file(self, o=O, s=S):
        return read_json(self.root / "runs" / o / s / "pipeline_state.json")

    def test_layout_and_identity(self):
        with self.session() as s:
            run = self.run_stage(s, "l01_ingest")
            self.assertEqual(run.run_dir.parent, self.root / "runs" / O / S)
            self.assertRegex(run.run_dir.name, r"^l01_ingest-\d{8}-\d{6}-\d{6}$")
        state = self.state_file()
        self.assertEqual((state["object"], state["session"]), (O, S))
        a = state["stages"]["l01_ingest"]["attempts"][0]
        self.assertEqual(a["status"], "PASSED")
        self.assertEqual(a["config_sha256"], self.config.sha256)
        self.assertEqual(len(a["script"]["sha256"]), 64)
        self.assertTrue(a["started_at"] and a["ended_at"])
        self.assertEqual(a["outputs"][0]["object"], O)
        self.assertFalse((self.root / "runs" / O / S / "session.lock").exists())

    def test_two_objects_and_sessions_are_isolated(self):
        cup = make_config(object="cup", session="s01")
        pot2 = make_config(session="s02")
        for cfg in (self.config, cup, pot2):
            with self.session(cfg) as s:
                self.run_stage(s, "l01_ingest")
        for o, sess in [(O, S), ("cup", "s01"), (O, "s02")]:
            self.assertEqual(self.state_file(o, sess)["object"], o)
            self.assertEqual(self.state_file(o, sess)["session"], sess)
        with self.session(cup) as s:  # cup does not see pot's stages
            self.assertEqual(s.state.status("l01_ingest"), "PASSED")
            self.assertEqual(s.state.status("l02_masks"), "PENDING")

    def test_cross_object_artifact_rejected(self):
        cup = make_config(object="cup")
        with self.session() as s:
            self.run_stage(s, "l01_ingest")
        with self.session(cup) as s:
            self.run_stage(s, "l01_ingest")
        # Tamper: copy pot's state (with pot artifacts) into cup's namespace
        pot_state = (self.root / "runs" / O / S / "pipeline_state.json").read_text()
        cup_state_path = self.root / "runs" / "cup" / S / "pipeline_state.json"
        cup_state_path.write_text(pot_state)
        with self.assertRaises(CrossObjectError):
            with self.session(cup):
                pass
        # Tamper: cup state whose upstream record points to a pot artifact
        data = json.loads(pot_state)
        data["object"] = "cup"
        for a in data["stages"]["l01_ingest"]["attempts"]:
            a["object"] = "cup"  # attempt claims cup, outputs still stamped pot/inside runs/pot
        cup_state_path.write_text(json.dumps(data))
        with self.session(cup) as s:
            with self.assertRaises(CrossObjectError):
                s.start_stage("l02_masks", self.script, upstream=["l01_ingest"])

    def test_missing_upstream(self):
        with self.session() as s:
            with self.assertRaises(UpstreamError):
                s.start_stage("l02_masks", self.script, upstream=["l01_ingest"])
            self.assertEqual(s.state.status("l02_masks"), "PENDING")
            with self.assertRaises(UpstreamError):
                s.start_stage("l02_masks", self.script, upstream=["l02_masks"])

    def test_upstream_file_deleted(self):
        with self.session() as s:
            run = self.run_stage(s, "l01_ingest")
        (run.run_dir / "out.json").unlink()
        with self.session() as s:
            with self.assertRaises(UpstreamError):
                s.start_stage("l03_pairs", self.script, upstream=["l01_ingest"])

    def test_hash_mismatch_detected(self):
        with self.session() as s:
            run = self.run_stage(s, "l01_ingest")
        (run.run_dir / "out.json").write_text('{"tampered": true}')
        with self.session() as s:
            with self.assertRaises(IntegrityError):
                s.start_stage("l03_pairs", self.script, upstream=["l01_ingest"])
            self.assertEqual(len(s.verify_all()), 1)

    def test_upstream_inputs_recorded_with_hashes(self):
        with self.session() as s:
            self.run_stage(s, "l01_ingest")
            run = s.start_stage("l03_pairs", self.script, upstream=["l01_ingest"],
                                external_inputs=["data/raw/Pot/p1.jpg"])
            run.write_json("o.json", {})
            run.succeed()
        a = self.state_file()["stages"]["l03_pairs"]["attempts"][0]
        kinds = sorted((i["kind"], i["path"].split("/")[-1], len(i["sha256"])) for i in a["inputs"])
        self.assertEqual(kinds, [("artifact", "out.json", 64), ("external", "p1.jpg", 64)])

    def test_external_input_must_be_under_raw_inputs(self):
        with self.session() as s:
            with self.assertRaises(PathSafetyError):
                s.start_stage("l01_ingest", self.script, external_inputs=["config.json"])
            with self.assertRaises(PathSafetyError):
                s.start_stage("l01_ingest", self.script, external_inputs=["../x"])

    def test_failed_stage_preserved_and_retry_creates_new_attempt(self):
        with self.session() as s:
            run1 = s.start_stage("l01_ingest", self.script)
            run1.write_json("partial.json", {"x": 1})
            run1.fail("boom")
            self.assertEqual(s.state.status("l01_ingest"), "FAILED")
            run2 = self.run_stage(s, "l01_ingest", payload={"x": 2})
            self.assertNotEqual(run1.run_dir, run2.run_dir)
            self.assertEqual((run1.run_dir / "partial.json").read_text().count("1"), 1)
        attempts = self.state_file()["stages"]["l01_ingest"]["attempts"]
        self.assertEqual([a["status"] for a in attempts], ["FAILED", "PASSED"])
        self.assertEqual(attempts[0]["failure"]["message"], "boom")
        self.assertEqual([a["attempt"] for a in attempts], [1, 2])

    def test_exception_in_stage_marks_failed(self):
        with self.session() as s:
            with self.assertRaises(ValueError):
                with s.start_stage("l01_ingest", self.script) as run:
                    raise ValueError("bad data")
            a = self.state_file()["stages"]["l01_ingest"]["attempts"][0]
            self.assertEqual((a["status"], a["failure"]["type"]), ("FAILED", "ValueError"))
            with s.start_stage("l01_ingest", self.script):
                pass  # no succeed()/fail(): recorded as FAILED
            self.assertEqual(self.state_file()["stages"]["l01_ingest"]["attempts"][1]["failure"]["type"],
                             "IncompleteStage")

    def test_stage_without_outputs_cannot_pass(self):
        with self.session() as s:
            run = s.start_stage("l01_ingest", self.script)
            with self.assertRaises(StateError):
                run.succeed()
            run.fail("no outputs")

    def test_duplicate_run_prevention(self):
        with self.session() as s:
            run = s.start_stage("l01_ingest", self.script)
            with self.assertRaises(StateError):
                s.start_stage("l01_ingest", self.script)  # RUNNING
            run.write_json("o.json", {})
            run.succeed()
            with self.assertRaises(StateError):
                s.start_stage("l01_ingest", self.script)  # PASSED, not superseded
            before = sorted(p.name for p in s.run_root.iterdir())
            with self.assertRaises(StateError):
                s.start_stage("l01_ingest", self.script)
            self.assertEqual(before, sorted(p.name for p in s.run_root.iterdir()))  # no empty dirs

    def test_supersede_preserves_previous_attempt(self):
        with self.session() as s:
            run1 = self.run_stage(s, "l01_ingest", payload={"v": 1})
            with self.assertRaises(StateError):
                s.supersede("l01_ingest", " ")
            s.supersede("l01_ingest", "re-ingest with new photos")
            self.assertEqual(s.state.status("l01_ingest"), "SUPERSEDED")
            with self.assertRaises(UpstreamError):  # superseded upstream is unusable
                s.start_stage("l03_pairs", self.script, upstream=["l01_ingest"])
            run2 = self.run_stage(s, "l01_ingest", payload={"v": 2})
        self.assertTrue((run1.run_dir / "out.json").exists())
        self.assertNotEqual(run1.run_dir, run2.run_dir)
        a = self.state_file()["stages"]["l01_ingest"]["attempts"]
        self.assertEqual([x["status"] for x in a], ["SUPERSEDED", "PASSED"])
        self.assertEqual(a[0]["superseded"]["reason"], "re-ingest with new photos")

    def test_write_once_run_directories(self):
        with self.session() as s:
            run = self.run_stage(s, "l01_ingest")
            with self.assertRaises(PathSafetyError):  # existing file
                run.write_json("out.json", {})
            with self.assertRaises(PathSafetyError):  # attempt finished: directory sealed
                s.check_write(run.run_dir / "late.json")
            with self.assertRaises(PathSafetyError):
                s.check_write(s.run_root / "stray.json")
            with self.assertRaises(PathSafetyError):
                s.check_write(s.run_root / "pipeline_state.json", overwrite=True)
            with self.assertRaises(ProtectedPathError):
                s.check_write(self.root / "src" / "aakriti" / "legacy.py", overwrite=True)

    def test_output_outside_attempt_dir_rejected(self):
        with self.session() as s:
            run = s.start_stage("l01_ingest", self.script)
            (s.data_root).mkdir(parents=True, exist_ok=True)
            f = s.data_root / "x.txt"
            f.write_text("x")
            with self.assertRaises(PathSafetyError):
                run.register_output(f)
            run.fail("done")

    def test_approval_required_and_explicit(self):
        with self.session() as s:
            run = s.start_stage("l02_masks", self.script)
            run.write_json("masks.json", {"n": 2})
            self.assertEqual(run.succeed(), "NEEDS_APPROVAL")  # never PASSED automatically
            with self.assertRaises(UpstreamError):  # downstream blocked while unapproved
                s.start_stage("l03_pairs", self.script, upstream=["l02_masks"])
            for who, note in [("", "ok"), ("auto", "ok"), ("System", "ok"), ("Reviewer", ""),
                              ("Reviewer", "  ")]:
                with self.assertRaises(ApprovalError, msg=(who, note)):
                    s.approve("l02_masks", 1, who, note)
            self.assertEqual(s.state.status("l02_masks"), "NEEDS_APPROVAL")
            self.assertEqual(s.approve("l02_masks", 1, "Ramesh Oli", "visually checked masks"), "PASSED")
            run3 = self.run_stage(s, "l03_pairs", upstream=["l02_masks"])
            self.assertTrue(run3.run_dir.exists())
        ap = self.state_file()["stages"]["l02_masks"]["attempts"][0]["approval"]
        self.assertEqual((ap["decision"], ap["by"]), ("approved", "Ramesh Oli"))
        self.assertEqual(len(ap["outputs_sha256"]), 64)

    def test_approval_cannot_bypass_via_state_layer(self):
        with self.session() as s:
            run = s.start_stage("l02_masks", self.script)
            run.write_json("masks.json", {})
            with self.assertRaises(ApprovalError):
                s.state.transition("l02_masks", 1, st.PASSED, outputs=list(run._outputs.values()))
            run.succeed()
            with self.assertRaises(ApprovalError):  # no approval record
                s.state.transition("l02_masks", 1, st.PASSED)
            with self.assertRaises(ApprovalError):  # wrong decision
                s.state.transition("l02_masks", 1, st.PASSED,
                                   approval={"decision": "rejected", "by": "X", "note": "n"})

    def test_approval_rejects_tampered_outputs_and_wrong_status(self):
        with self.session() as s:
            run = s.start_stage("l02_masks", self.script)
            run.write_json("masks.json", {})
            run.succeed()
            (run.run_dir / "masks.json").write_text("changed")
            with self.assertRaises(IntegrityError):
                s.approve("l02_masks", 1, "Ramesh", "looks fine")
            self.assertEqual(s.state.status("l02_masks"), "NEEDS_APPROVAL")
            self.run_stage(s, "l01_ingest")
            with self.assertRaises(ApprovalError):  # PASSED stage is not awaiting approval
                s.approve("l01_ingest", 1, "Ramesh", "x")

    def test_rejection_is_recorded_and_preserved(self):
        with self.session() as s:
            run = s.start_stage("l02_masks", self.script)
            run.write_json("masks.json", {})
            run.succeed()
            self.assertEqual(s.reject("l02_masks", 1, "Ramesh", "masks leak background"), "FAILED")
        a = self.state_file()["stages"]["l02_masks"]["attempts"][0]
        self.assertEqual((a["approval"]["decision"], a["failure"]["type"]),
                         ("rejected", "RejectedByReviewer"))

    def test_invalid_state_transitions(self):
        with self.session() as s:
            self.run_stage(s, "l01_ingest")
            for new in ("RUNNING", "FAILED", "NEEDS_APPROVAL", "PASSED", "PENDING", "BOGUS"):
                with self.assertRaises(TransitionError, msg=new):
                    s.state.transition("l01_ingest", 1, new, failure={"type": "x"})
            s.supersede("l01_ingest", "r")
            with self.assertRaises(TransitionError):
                s.state.transition("l01_ingest", 1, st.PASSED)
            with self.assertRaises(StateError):
                s.state.transition("l01_ingest", 7, st.SUPERSEDED)
            with self.assertRaises(StateError):
                s.supersede("l02_masks", "never ran")

    def test_failed_requires_failure_details(self):
        with self.session() as s:
            s.start_stage("l01_ingest", self.script)
            with self.assertRaises(StateError):
                s.state.transition("l01_ingest", 1, st.FAILED)

    def test_state_mutation_requires_lock(self):
        s = self.session()
        with self.assertRaises(StateError):
            s.state.begin_attempt("l01_ingest", "runs/pot/s01/x", {}, "h", [])
        with self.assertRaises(StateError):
            s.start_stage("l01_ingest", self.script)

    def test_interrupted_execution_detected(self):
        with self.session() as s:
            s.start_stage("l01_ingest", self.script)
            # simulate a crash: lock file left behind by a dead process, attempt still RUNNING
            held = json.loads(s.lock.path.read_text())
            s.lock.release()
            held["pid"] = _dead_pid()
            s.lock.path.write_text(json.dumps(held))
            s.lock.token = None
        with self.session() as s2:
            self.assertEqual(s2.recovered, [("l01_ingest", 1)])
            self.assertTrue(s2.lock.broke_stale)
            a = self.state_file()["stages"]["l01_ingest"]["attempts"][0]
            self.assertEqual((a["status"], a["failure"]["type"]), ("FAILED", "Interrupted"))
            run = self.run_stage(s2, "l01_ingest")  # retry allowed, new attempt dir
            self.assertTrue(run.run_dir.exists())
        events = [e["event"] for e in s2.events.read()]
        self.assertIn("attempt_interrupted", events)

    def test_structured_event_log(self):
        with self.session() as s:
            self.run_stage(s, "l01_ingest")
        ev = s.events.read()
        self.assertEqual([e["event"] for e in ev],
                         ["session_open", "attempt_started", "attempt_passed", "session_close"])
        self.assertTrue(all(e["object"] == O and e["session"] == S for e in ev))
        self.assertEqual(ev[1]["stage"], "l01_ingest")

    def test_atomic_state_persistence(self):
        with self.session() as s:
            self.run_stage(s, "l01_ingest")
            leftovers = [p.name for p in s.run_root.iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftovers, [])
            before = (s.run_root / "pipeline_state.json").read_bytes()
            from aakriti_pipeline import fileio
            real = fileio.os.replace
            fileio.os.replace = lambda *a, **k: (_ for _ in ()).throw(OSError("disk full"))
            try:
                with self.assertRaises(OSError):
                    s.state.begin_attempt("l09_x", "runs/pot/s01/x", {}, "h", [])
            finally:
                fileio.os.replace = real
            self.assertEqual(before, (s.run_root / "pipeline_state.json").read_bytes())
            self.assertEqual([p for p in s.run_root.iterdir() if p.name.endswith(".tmp")], [])

    def test_corrupt_state_rejected(self):
        with self.session() as s:
            self.run_stage(s, "l01_ingest")
        p = self.root / "runs" / O / S / "pipeline_state.json"
        p.write_text("{not json")
        with self.assertRaises(IntegrityError):
            with self.session():
                pass
        p.write_text(json.dumps({"schema_version": 99, "stages": {}}))
        with self.assertRaises(StateError):
            with self.session():
                pass

    def test_second_session_cannot_open_while_locked(self):
        with self.session() as s:
            with self.assertRaises(LockError):
                self.session().__enter__()
            self.assertTrue(s.lock.held)

    def test_lock_released_after_failed_open(self):
        p = self.root / "runs" / O / S
        p.mkdir(parents=True)
        (p / "pipeline_state.json").write_text("{bad")
        with self.assertRaises(IntegrityError):
            with self.session():
                pass
        self.assertFalse((p / "session.lock").exists())


def _dead_pid():
    import subprocess, sys
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


if __name__ == "__main__":
    unittest.main()
