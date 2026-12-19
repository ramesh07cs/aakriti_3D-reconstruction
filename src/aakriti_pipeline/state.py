"""Pipeline state: per-stage attempts, validated transitions, approval records.

State lives in ``runs/<object>/<session>/pipeline_state.json`` and is rewritten atomically.
Every mutation requires the session lock and re-reads the file first. Attempts are only
ever appended; earlier attempts (failed, superseded) are preserved unchanged.
"""
from datetime import datetime, timezone

from .errors import ApprovalError, CrossObjectError, StateError, TransitionError
from .fileio import atomic_write_json, read_json

SCHEMA_VERSION = 1
PENDING, RUNNING, PASSED = "PENDING", "RUNNING", "PASSED"
FAILED, NEEDS_APPROVAL, SUPERSEDED = "FAILED", "NEEDS_APPROVAL", "SUPERSEDED"
STATUSES = (PENDING, RUNNING, PASSED, FAILED, NEEDS_APPROVAL, SUPERSEDED)
TRANSITIONS = {
    PENDING: {RUNNING},
    RUNNING: {PASSED, FAILED, NEEDS_APPROVAL},
    NEEDS_APPROVAL: {PASSED, FAILED, SUPERSEDED},
    PASSED: {SUPERSEDED},
    FAILED: {SUPERSEDED},
    SUPERSEDED: set(),
}
AUTOMATED_APPROVERS = {"", "auto", "automatic", "system", "pipeline", "script", "bot", "runner", "none"}


def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class StateStore:
    def __init__(self, path, object_id, session_id, lock, approval_stages=(), clock=utcnow, experiment_id=None):
        self.experiment_id = experiment_id
        self.path = path
        self.object_id = object_id
        self.session_id = session_id
        self.lock = lock
        self.approval_stages = frozenset(approval_stages)
        self.clock = clock

    # -- read -------------------------------------------------------------------------
    def _skeleton(self):
        return {"schema_version": SCHEMA_VERSION, "object": self.object_id,
                "session": self.session_id, "created_at": self.clock(), "updated_at": None,
                "experiment_id": self.experiment_id, "execution_class": None, "stages": {}}

    def load(self):
        if not self.path.exists():
            return self._skeleton()
        state = read_json(self.path)
        if not isinstance(state, dict) or state.get("schema_version") != SCHEMA_VERSION \
                or not isinstance(state.get("stages"), dict):
            raise StateError(f"unsupported or corrupt state file: {self.path}")
        if state.get("object") != self.object_id or state.get("session") != self.session_id:
            raise CrossObjectError(
                f"state file belongs to {state.get('object')}/{state.get('session')}, "
                f"not {self.object_id}/{self.session_id}")
        bound = state.get("experiment_id")
        if bound is not None and self.experiment_id is not None and bound != self.experiment_id:
            raise CrossObjectError(
                f"session results are bound to experiment {bound!r}; configuration says {self.experiment_id!r}")
        for stage, entry in state["stages"].items():
            for i, a in enumerate(entry.get("attempts", []), 1):
                if a.get("status") not in STATUSES or a.get("attempt") != i:
                    raise StateError(f"corrupt attempt {stage}#{i} in {self.path}")
        return state

    @staticmethod
    def latest(state, stage):
        attempts = state["stages"].get(stage, {}).get("attempts", [])
        return attempts[-1] if attempts else None

    def status(self, stage, state=None):
        a = self.latest(state or self.load(), stage)
        return a["status"] if a else PENDING

    def attempt(self, stage, number, state=None):
        attempts = (state or self.load())["stages"].get(stage, {}).get("attempts", [])
        if not 1 <= number <= len(attempts):
            raise StateError(f"no attempt {stage}#{number}")
        return attempts[number - 1]

    # -- write ------------------------------------------------------------------------
    def _mutate(self, fn):
        if not self.lock.held:
            raise StateError("state mutation requires the session lock")
        state = self.load()
        if state.get("experiment_id") is None and self.experiment_id is not None:
            state["experiment_id"] = self.experiment_id  # bind legacy/unbound state on first write
        result = fn(state)
        state["updated_at"] = self.clock()
        atomic_write_json(self.path, state)
        return result

    def initialize(self):
        self._mutate(lambda s: None)

    def begin_attempt(self, stage, run_dir, script, config_sha256, inputs, labels=None):
        def fn(state):
            if labels:
                bound = state.get("execution_class")
                if bound is not None and bound != labels["execution_class"]:
                    raise CrossObjectError(
                        f"session is bound to execution class {bound!r}; a {labels['execution_class']!r} "
                        f"attempt would mix synthetic and real results")
                state["execution_class"] = labels["execution_class"]
            prev = self.latest(state, stage)
            if prev and prev["status"] == RUNNING:
                raise StateError(f"stage {stage} already has a RUNNING attempt (#{prev['attempt']})")
            if prev and prev["status"] in (PASSED, NEEDS_APPROVAL):
                raise StateError(f"stage {stage} attempt #{prev['attempt']} is {prev['status']}; "
                                 f"supersede it explicitly before starting a new attempt")
            attempts = state["stages"].setdefault(stage, {"attempts": []})["attempts"]
            now = self.clock()
            a = {"attempt": len(attempts) + 1, "stage": stage, "object": self.object_id,
                 "session": self.session_id, "status": RUNNING, "run_dir": run_dir,
                 "started_at": now, "ended_at": None, "script": script,
                 "config_sha256": config_sha256, "inputs": inputs, "outputs": [], "failure": None,
                 "approval": None, "superseded": None, "history": [{"status": RUNNING, "at": now}]}
            if labels:
                a.update({k: labels[k] for k in ("execution_class", "inference", "experiment_id")})
            attempts.append(a)
            return dict(a)
        return self._mutate(fn)

    def transition(self, stage, number, new_status, outputs=None, failure=None, approval=None,
                   reason=None):
        def fn(state):
            a = self.attempt(stage, number, state)
            old = a["status"]
            if new_status not in STATUSES or new_status not in TRANSITIONS[old]:
                raise TransitionError(f"invalid transition {old} -> {new_status} for {stage}#{number}")
            if new_status == PASSED:
                if old == RUNNING and stage in self.approval_stages:
                    raise ApprovalError(f"stage {stage} requires human approval; "
                                        f"it cannot pass directly from RUNNING")
                if old == NEEDS_APPROVAL:
                    self._check_approval(approval, "approved")
            if new_status == FAILED and old == NEEDS_APPROVAL:
                self._check_approval(approval, "rejected")
            if new_status == FAILED and old == RUNNING and not failure:
                raise StateError("failure details are required for FAILED")
            if new_status in (PASSED, NEEDS_APPROVAL) and old == RUNNING and not (outputs or a["outputs"]):
                raise StateError(f"stage {stage}#{number} has no registered outputs")
            now = self.clock()
            if outputs is not None:
                a["outputs"] = outputs
            if failure:
                a["failure"] = failure
            if approval:
                a["approval"] = approval
            if new_status == SUPERSEDED:
                a["superseded"] = {"at": now, "reason": reason or ""}
            if old == RUNNING:
                a["ended_at"] = now
            a["status"] = new_status
            a["history"].append({"status": new_status, "at": now})
            return dict(a)
        return self._mutate(fn)

    @staticmethod
    def _check_approval(approval, decision):
        if not isinstance(approval, dict) or approval.get("decision") != decision:
            raise ApprovalError(f"an explicit '{decision}' approval record is required")
        who = approval.get("by")
        if not isinstance(who, str) or who.strip().lower() in AUTOMATED_APPROVERS:
            raise ApprovalError("approval requires a named human reviewer (not an automated identity)")
        if not isinstance(approval.get("note"), str) or not approval["note"].strip():
            raise ApprovalError("approval requires a non-empty note describing what was reviewed")
