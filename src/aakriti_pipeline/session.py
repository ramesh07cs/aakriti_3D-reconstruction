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
import os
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
OPERATOR_DIR = "operator_inputs"  # data/objects/<o>/<s>/operator_inputs/: human-supplied, read-only for stages


class StageRun:
    def __init__(self, session, stage, attempt, run_dir):
        self.session, self.stage, self.attempt, self.run_dir = session, stage, attempt, run_dir
        self._outputs = {}
        self._closed = False

    @property
    def data_dir(self):
        """Per-attempt, write-once processed-data directory: data/objects/<o>/<s>/<run name>/."""
        return self.session.data_root / self.run_dir.name

    def path(self, name):
        """Validated, not-yet-existing output path inside this attempt's directory."""
        return self.session.check_write(self.run_dir / name)

    def data_path(self, name):
        """Validated, not-yet-existing path inside this attempt's data directory."""
        return self.session.check_write(self.data_dir / name)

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

    def write_text(self, name, text, role="output"):
        p = self.path(name)
        with open(p, "x", encoding="utf-8", newline="") as f:
            f.write(text)
        return self.register_output(p, role)

    def write_rows(self, name, rows, role="output", columns=None):
        """CSV with a header; ``columns`` is required when ``rows`` may be empty."""
        cols = list(columns) if columns else (list(rows[0]) if rows else None)
        if cols is None:
            raise StateError(f"cannot write {name}: no rows and no column list")
        return self.write_csv(name, cols, rows, role)

    def register_output(self, path, role="output"):
        s = self.session
        p = s.guard.resolve(path)
        if self.run_dir not in p.parents and self.data_dir not in p.parents:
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
                                   config.session_id, self.lock, config.approval_stages, clock,
                                   experiment_id=config.experiment_id)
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

    def _collect_partial(self, stage, a):
        """Hash whatever an interrupted attempt left behind; mark it explicitly incomplete."""
        records, unreadable = [], []
        dirs = [self.guard.root / a["run_dir"], self.data_root / PurePosixPath(a["run_dir"]).name]
        for base in dirs:
            if not base.is_dir():
                continue
            for dirpath, _, files in os.walk(base):
                for name in sorted(files):
                    p = Path(dirpath) / name
                    try:
                        rec = make_record(self.guard, p, self.config.object_id, self.config.session_id, stage,
                                          a["attempt"], "partial_artifact")
                        rec["incomplete"] = True
                        records.append(rec)
                    except (PipelineError, OSError) as exc:
                        unreadable.append({"path": str(p), "error": f"{type(exc).__name__}: {exc}"})
        return records, unreadable

    def _recover_interrupted(self):
        """Holding the lock means no live process owns a RUNNING attempt: it was interrupted.
        Partial files are hashed and registered as incomplete; nothing is fabricated."""
        for stage, entry in self.state.load()["stages"].items():
            a = entry["attempts"][-1]
            if a["status"] != st.RUNNING:
                continue
            partial, unreadable = self._collect_partial(stage, a)
            failure = {"type": "Interrupted",
                       "message": "attempt was RUNNING but no live process held the session lock",
                       "detail": {"partial_artifacts": len(partial), "unreadable_files": len(unreadable),
                                  "status": "INCOMPLETE"}}
            summary = {"schema": "aakriti.failure_summary/1", "status": "INCOMPLETE",
                       "identity": {"experiment_id": a.get("experiment_id"), "object": a["object"],
                                    "session": a["session"], "stage": stage, "attempt": a["attempt"]},
                       "execution_class": a.get("execution_class"), "inference": a.get("inference"),
                       "failure": failure, "recovered_at": st.utcnow(),
                       "partial_artifacts": [{k: r[k] for k in ("path", "sha256", "size_bytes")} for r in partial],
                       "unreadable_files": unreadable,
                       "measurements": {"available": False,
                                        "reason": "process ended before measurements were recorded"},
                       "research_record": {"available": False,
                                           "reason": "process ended before a research record was written"}}
            outputs = list(partial)
            run_dir = self.guard.root / a["run_dir"]
            if run_dir.is_dir():
                path = run_dir / "failure_summary.json"
                write_json_exclusive(path, summary)
                outputs.append(make_record(self.guard, path, self.config.object_id, self.config.session_id,
                                           stage, a["attempt"], "failure_summary"))
            self.state.transition(stage, a["attempt"], st.FAILED, outputs=outputs, failure=failure)
            self.events.emit("attempt_interrupted", stage, a["attempt"], partial_artifacts=len(partial))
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
        under_data = rel.parts[:4] == ("data", "objects", self.config.object_id, self.config.session_id)
        if under_data and len(rel.parts) > 4:
            names = {PurePosixPath(d).name for d in self._running_dirs()}
            if rel.parts[4] not in names and not rel.parts[4] == OPERATOR_DIR:
                raise PathSafetyError(
                    f"write-once: data/ writes must go to a RUNNING attempt's data directory: {rel}")
            if rel.parts[4] == OPERATOR_DIR:
                raise PathSafetyError(f"operator_inputs is for human-supplied files only: {rel}")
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

    def _lineage_problems(self, state, stage, attempt):
        """(problems, seen): every recorded upstream input of ``attempt`` (recursively) must still come
        from that stage's latest, PASSED attempt. Read-only; never raises."""
        problems, seen = [], set()

        def walk(stage_, a_):
            key = (stage_, a_["attempt"])
            if key in seen:
                return
            seen.add(key)
            for dep in sorted({(i["from_stage"], i["attempt"]) for i in a_["inputs"]
                               if i.get("kind") == "artifact" and i.get("from_stage")}):
                latest = self.state.latest(state, dep[0])
                if latest is None or latest["attempt"] != dep[1] or latest["status"] != st.PASSED:
                    problems.append(f"stale lineage: {stage_}#{a_['attempt']} was built from {dep[0]}#{dep[1]}, "
                                    f"which is no longer the current PASSED attempt")
                    continue
                walk(dep[0], latest)

        walk(stage, attempt)
        return problems, seen

    def check_lineage(self, stages):
        """Reject stale lineage for the latest attempts of ``stages`` and inconsistent shared ancestors."""
        state = self.state.load()
        seen = set()
        for stage in stages:
            a = self.state.latest(state, stage)
            if a is None or a["status"] != st.PASSED:
                raise UpstreamError(f"upstream {stage} is not PASSED (lineage check)")
            problems, visited = self._lineage_problems(state, stage, a)
            if problems:
                raise UpstreamError(problems[0])
            seen |= visited
        by_stage = {}
        for stage, attempt in seen:
            by_stage.setdefault(stage, set()).add(attempt)
        for stage, attempts in by_stage.items():
            if len(attempts) > 1:
                raise UpstreamError(f"inconsistent lineage: multiple attempts of {stage}: {sorted(attempts)}")

    def attempt_currency(self, stage, attempt):
        """Classify an attempt without changing anything: current | stale | superseded | failed |
        pending_approval | running. Only a PASSED, latest attempt with intact lineage is current."""
        state = self.state.load()
        a = self.state.attempt(stage, attempt, state)
        names = {st.FAILED: "failed", st.SUPERSEDED: "superseded", st.NEEDS_APPROVAL: "pending_approval",
                 st.RUNNING: "running"}
        if a["status"] != st.PASSED:
            return {"classification": names[a["status"]], "reasons": [f"attempt status is {a['status']}"]}
        if self.state.latest(state, stage)["attempt"] != a["attempt"]:
            return {"classification": "superseded", "reasons": ["a later attempt of this stage exists"]}
        problems, _ = self._lineage_problems(state, stage, a)
        return {"classification": "stale" if problems else "current", "reasons": problems}

    def start_stage(self, stage, script, upstream=(), external_inputs=(), labels=None):
        self._require_lock()
        validate_stage_id(stage)
        if stage in upstream:
            raise UpstreamError("a stage cannot depend on itself")
        script_path, script_label = self._resolve_script(script)
        prev = self.state.latest(self.state.load(), stage)
        if prev and prev["status"] in (st.RUNNING, st.PASSED, st.NEEDS_APPROVAL):
            raise StateError(f"stage {stage} attempt #{prev['attempt']} is {prev['status']}; "
                             f"a new attempt requires supersede() first")
        self.check_lineage(upstream)
        if labels:
            state = self.state.load()
            for u in upstream:
                ua = self.state.latest(state, u)
                if ua.get("execution_class") != labels["execution_class"]:
                    raise UpstreamError(
                        f"upstream {u}#{ua['attempt']} is labelled {ua.get('execution_class')!r}; a "
                        f"{labels['execution_class']!r} stage cannot consume it (synthetic and real results never mix)")
                if ua.get("experiment_id") != labels["experiment_id"]:
                    raise UpstreamError(f"upstream {u} belongs to experiment {ua.get('experiment_id')!r}")
        inputs = []
        for u in upstream:
            validate_stage_id(u)
            for rec in self.verify_upstream(u):
                inputs.append(dict(rec, from_stage=u))
        operator = f"data/objects/{self.config.object_id}/{self.config.session_id}/{OPERATOR_DIR}"
        raw_prefixes = [p.casefold() for p in self.config.raw_inputs] + [operator]
        for ext in external_inputs:
            rec = make_external_record(self.guard, ext)
            if not any(rec["path"].casefold() == p or rec["path"].casefold().startswith(p + "/")
                       for p in raw_prefixes):
                raise PathSafetyError(f"external input not under raw_inputs or {OPERATOR_DIR}: "
                                      f"{rec['path']}")
            inputs.append(rec)

        run_dir = self._new_run_dir(stage)
        rel = self.guard.to_rel(run_dir)
        a = self.state.begin_attempt(
            stage, rel, {"path": script_label, "sha256": sha256_file(script_path)},
            self.config.sha256, inputs, labels)
        self.events.emit("attempt_started", stage, a["attempt"], run_dir=rel, inputs=len(inputs))
        return StageRun(self, stage, a["attempt"], run_dir)

    def _resolve_script(self, script):
        """Stage code is either a project file or a module of this installed package."""
        p = Path(script)
        if p.is_absolute():
            real = Path(os.path.realpath(p))
            pkg = Path(os.path.realpath(Path(__file__).parent))
            if pkg in real.parents and real.is_file():
                return real, "pkg:aakriti_pipeline/" + real.relative_to(pkg).as_posix()
        resolved = self.guard.resolve(script)
        if not resolved.is_file():
            raise PipelineError(f"stage script not found: {script}")
        return resolved, self.guard.to_rel(resolved)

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
