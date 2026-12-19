"""Session orchestration primitives: lock, namespace, stage attempts, approvals.

A Session is the single entry point a future stage runner uses:

    with Session(root, config) as s:
        with s.start_stage("l03_pairs", script="scripts/x.py", upstream=["l02_masks"]) as run:
            run.write_json("summary.json", {...})
            run.succeed()          # -> PASSED, or NEEDS_APPROVAL for configured stages
    # later, by a human decision:
    with Session(root, config) as s:
        s.approve("l03_pairs", 1, approver="Name", note="what was reviewed")
"""
from datetime import datetime
from pathlib import Path, PurePosixPath

from . import state as st
from .artifacts import make_external_record, make_record, verify_records
from .config import validate_stage_id
from .errors import (ApprovalError, CrossObjectError, PathSafetyError, PipelineError, StateError,
                     UpstreamError)
from .events import EventLog
from .fileio import sha256_file, sha256_json, write_csv_exclusive, write_json_exclusive
from .locking import SessionLock
from .paths import PathGuard

INTERNAL_FILES = {"pipeline_state.json", "events.jsonl", "session.lock"}


class StageRun:
    def __init__(self, session, stage, attempt, run_dir):
        self.session, self.stage, self.attempt, self.run_dir = session, stage, attempt, run_dir
        self._outputs = {}
        self._closed = False

    def path(self, name):
        """Validated, not-yet-existing output path inside this attempt's directory."""
        return self.session.check_write(self.run_dir / name)

    def write_json(self, name, obj, role="output"):
        p = self.path(name)
        write_json_exclusive(p, obj)
        return self.register_output(p, role)

    def write_csv(self, name, fieldnames, rows, role="output"):
        p = self.path(name)
        write_csv_exclusive(p, fieldnames, rows)
        return self.register_output(p, role)

    def makedirs(self, name):
        """Create a sub-directory inside this attempt's directory."""
        d = self.session.guard.resolve(self.run_dir / name)
        if self.run_dir not in d.parents:
            raise PathSafetyError(f"directory must be inside the attempt directory: {name}")
        d.mkdir(parents=True, exist_ok=True)
        return d

    def register_output(self, path, role="output"):
        s = self.session
        p = s.guard.resolve(path)
        if self.run_dir not in p.parents:
            raise PathSafetyError(f"output must be inside the attempt directory: {path}")
        rec = make_record(s.guard, p, s.config.object_id, s.config.session_id, self.stage,
                          self.attempt, role)
        self._outputs[rec["path"]] = rec
        return rec

    def _finish(self, new_status, **kw):
        if self._closed:
            raise StateError(f"{self.stage}#{self.attempt} already finished")
        a = self.session.state.transition(self.stage, self.attempt, new_status, **kw)
        self._closed = True
        self.session.events.emit("attempt_" + new_status.lower(), self.stage, self.attempt)
        return a["status"]

    def succeed(self):
        s = self.session
        outputs = list(self._outputs.values())
        verify_records(s.guard, outputs, s.config.object_id, s.config.session_id)
        target = st.NEEDS_APPROVAL if self.stage in s.config.approval_stages else st.PASSED
        return self._finish(target, outputs=outputs)

    def fail(self, message, error_type="StageFailure", detail=None):
        return self._finish(st.FAILED, outputs=list(self._outputs.values()),
                            failure={"type": error_type, "message": str(message), "detail": detail})

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._closed:
            if exc is not None:
                self.fail(f"{exc_type.__name__}: {exc}", error_type=exc_type.__name__)
            else:
                self.fail("stage exited without calling succeed() or fail()", "IncompleteStage")
        return False


class Session:
    def __init__(self, root, config, clock=st.utcnow):
        self.config = config
        manifest = (Path(root) / config.protected_manifest) if config.protected_manifest else None
        self.guard = PathGuard(root, manifest)
        self.run_root = self.guard.run_root(config.object_id, config.session_id)
        self.data_root = self.guard.data_root(config.object_id, config.session_id)
        self.lock = SessionLock(self.run_root / "session.lock")
        self.state = st.StateStore(self.run_root / "pipeline_state.json", config.object_id,
                                   config.session_id, self.lock, config.approval_stages, clock)
        self.events = EventLog(self.run_root / "events.jsonl", config.object_id, config.session_id)
        self.recovered = []

    # -- lifecycle --------------------------------------------------------------------
    def __enter__(self):
        self.guard.ensure_namespace(self.config.object_id, self.config.session_id)
        self.lock.acquire()
        try:
            self.state.initialize()
            self.events.emit("session_open", config_sha256=self.config.sha256,
                             stale_lock_broken=self.lock.broke_stale)
            self._recover_interrupted()
        except BaseException:
            self.lock.release()
            raise
        return self

    def __exit__(self, *exc):
        if self.lock.held:
            self.events.emit("session_close")
            self.lock.release()
        return False

    def _recover_interrupted(self):
        """Holding the lock means no live process owns a RUNNING attempt: it was interrupted."""
        for stage, entry in self.state.load()["stages"].items():
            a = entry["attempts"][-1]
            if a["status"] == st.RUNNING:
                self.state.transition(stage, a["attempt"], st.FAILED, failure={
                    "type": "Interrupted",
                    "message": "attempt was RUNNING but no live process held the session lock",
                    "detail": None})
                self.events.emit("attempt_interrupted", stage, a["attempt"])
                self.recovered.append((stage, a["attempt"]))

    def _require_lock(self):
        if not self.lock.held:
            raise StateError("operation requires an open Session (lock held)")

    # -- write protection -------------------------------------------------------------
    def _running_dirs(self):
        out = set()
        for entry in self.state.load()["stages"].values():
            a = entry["attempts"][-1]
            if a["status"] == st.RUNNING:
                out.add(a["run_dir"])
        return out

    def check_write(self, path, overwrite=False):
        """Write guard: namespace, baseline protection, write-once experiment directories."""
        target = self.guard.check_write(path, self.config.object_id, self.config.session_id, overwrite)
        rel = PurePosixPath(self.guard.to_rel(target))
        under_runs = rel.parts[:3] == ("runs", self.config.object_id, self.config.session_id)
        if under_runs:
            tail = rel.parts[3:]
            if tail[0] in INTERNAL_FILES:
                raise PathSafetyError(f"infrastructure file is not writable by stages: {rel}")
            run_dir = "/".join(rel.parts[:4])
            if run_dir not in self._running_dirs():
                raise PathSafetyError(f"write-once: {run_dir} is not a RUNNING attempt directory")
        return target

    # -- stages -----------------------------------------------------------------------
    def verify_upstream(self, stage):
        """Return the verified output records of a PASSED upstream stage."""
        state = self.state.load()
        a = self.state.latest(state, stage)
        if a is None:
            raise UpstreamError(f"upstream stage {stage} has never run")
        if a["object"] != self.config.object_id or a["session"] != self.config.session_id:
            raise CrossObjectError(f"upstream {stage} belongs to {a['object']}/{a['session']}")
        if a["status"] != st.PASSED:
            raise UpstreamError(f"upstream stage {stage}#{a['attempt']} is {a['status']}, not PASSED")
        verify_records(self.guard, a["outputs"], self.config.object_id, self.config.session_id)
        return a["outputs"]

    def start_stage(self, stage, script, upstream=(), external_inputs=()):
        self._require_lock()
        validate_stage_id(stage)
        if stage in upstream:
            raise UpstreamError("a stage cannot depend on itself")
        script_path = self.guard.resolve(script)
        if not script_path.is_file():
            raise PipelineError(f"stage script not found: {script}")
        prev = self.state.latest(self.state.load(), stage)
        if prev and prev["status"] in (st.RUNNING, st.PASSED, st.NEEDS_APPROVAL):
            raise StateError(f"stage {stage} attempt #{prev['attempt']} is {prev['status']}; "
                             f"a new attempt requires supersede() first")
        inputs = []
        for u in upstream:
            validate_stage_id(u)
            for rec in self.verify_upstream(u):
                inputs.append(dict(rec, from_stage=u))
        raw_prefixes = [p.casefold() for p in self.config.raw_inputs]
        for ext in external_inputs:
            rec = make_external_record(self.guard, ext)
            if not any(rec["path"].casefold() == p or rec["path"].casefold().startswith(p + "/")
                       for p in raw_prefixes):
                raise PathSafetyError(f"external input not under configured raw_inputs: {rec['path']}")
            inputs.append(rec)

        run_dir = self._new_run_dir(stage)
        rel = self.guard.to_rel(run_dir)
        a = self.state.begin_attempt(
            stage, rel, {"path": self.guard.to_rel(script_path), "sha256": sha256_file(script_path)},
            self.config.sha256, inputs)
        self.events.emit("attempt_started", stage, a["attempt"], run_dir=rel, inputs=len(inputs))
        return StageRun(self, stage, a["attempt"], run_dir)

    def _new_run_dir(self, stage):
        for _ in range(5):
            name = f"{stage}-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
            d = self.run_root / name
            self.guard.resolve(d)
            try:
                d.mkdir()  # no exist_ok: never reuse or overwrite an attempt directory
                return d
            except FileExistsError:
                continue
        raise StateError(f"could not allocate a unique run directory for {stage}")

    # -- approvals and supersession ---------------------------------------------------
    def _decide(self, stage, attempt, approver, note, decision):
        self._require_lock()
        a = self.state.attempt(stage, attempt)
        if a["status"] != st.NEEDS_APPROVAL:
            raise ApprovalError(f"{stage}#{attempt} is {a['status']}, not NEEDS_APPROVAL")
        verify_records(self.guard, a["outputs"], self.config.object_id, self.config.session_id)
        record = {"decision": decision, "by": approver, "note": note, "at": st.utcnow(),
                  "outputs_sha256": sha256_json(sorted((o["path"], o["sha256"]) for o in a["outputs"]))}
        if decision == "approved":
            res = self.state.transition(stage, attempt, st.PASSED, approval=record)
        else:
            res = self.state.transition(stage, attempt, st.FAILED, approval=record, failure={
                "type": "RejectedByReviewer", "message": note, "detail": None})
        self.events.emit("approval_" + decision, stage, attempt, by=approver)
        return res["status"]

    def approve(self, stage, attempt, approver, note):
        """Record an explicit human approval. Never called by the infrastructure itself."""
        return self._decide(stage, attempt, approver, note, "approved")

    def reject(self, stage, attempt, approver, note):
        return self._decide(stage, attempt, approver, note, "rejected")

    def supersede(self, stage, reason):
        self._require_lock()
        if not isinstance(reason, str) or not reason.strip():
            raise StateError("supersede requires a reason")
        a = self.state.latest(self.state.load(), stage)
        if a is None:
            raise StateError(f"stage {stage} has no attempts")
        self.state.transition(stage, a["attempt"], st.SUPERSEDED, reason=reason)
        self.events.emit("attempt_superseded", stage, a["attempt"], reason=reason)

    def verify_all(self):
        """Re-hash the outputs of every PASSED attempt; returns problems (empty = intact)."""
        problems = []
        for stage, entry in self.state.load()["stages"].items():
            for a in entry["attempts"]:
                if a["status"] == st.PASSED:
                    try:
                        verify_records(self.guard, a["outputs"], self.config.object_id,
                                       self.config.session_id)
                    except PipelineError as exc:
                        problems.append(f"{stage}#{a['attempt']}: {exc}")
        return problems
