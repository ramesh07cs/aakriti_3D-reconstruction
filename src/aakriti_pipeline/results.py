"""Safe, immutable export of attempt-level research summaries.

results/<experiment_id>/<object>/<session>/<execution_class>/<stage>-aNN-<status>.json

* Identity is the one recorded when the attempt ran (experiment id, execution class); the current
  configuration can never relabel an existing result.
* One record per (attempt, status): a later approval or supersession produces a NEW record and never
  rewrites an earlier one. Failed, superseded and interrupted attempts are exported too.
* Each record states whether the attempt was *current* at export time. Currency can change later
  (an upstream is superseded), so ``current_status`` re-evaluates an exported record against the live
  state without touching the file. Historical records are kept; only the classification differs.
* Artifact references are re-verified against disk; synthetic and real records live in separate folders.
"""
from datetime import datetime, timezone

from . import state as st
from .artifacts import verify_records
from .errors import CrossObjectError, IntegrityError, StateError
from .fileio import read_json, sha256_json, write_json_exclusive

EXPORT_SCHEMA = "aakriti.results_export/1"


class ExportResult(list):
    """List of exported paths; ``errors`` holds (stage, attempt, message) for attempts that could not be
    exported (they never prevent unrelated attempts from being exported)."""

    def __init__(self, *args):
        super().__init__(*args)
        self.errors = []


def export_attempt(session, stage, attempt):
    cfg, guard = session.config, session.guard
    state = session.state.load()  # raises CrossObjectError if the experiment identity was changed
    a = session.state.attempt(stage, attempt, state)
    if a["status"] == st.RUNNING:
        raise StateError(f"{stage}#{attempt} is still RUNNING; nothing to export")
    experiment, exec_class = a.get("experiment_id"), a.get("execution_class")
    if experiment is None or exec_class not in ("real", "synthetic"):
        raise IntegrityError(f"{stage}#{attempt} has no recorded experiment/execution class; refusing to export")
    if experiment != state.get("experiment_id"):
        raise CrossObjectError(f"{stage}#{attempt} was recorded under experiment {experiment!r}, "
                               f"not {state.get('experiment_id')!r}")
    verify_records(guard, a["outputs"], cfg.object_id, cfg.session_id)
    by_role = {}
    for o in a["outputs"]:
        by_role.setdefault(o.get("role"), []).append(o)
    research = summary = None
    if len(by_role.get("research_record", [])) == 1:
        research = read_json(guard.resolve(by_role["research_record"][0]["path"]))
        identity = research.get("identity", {})
        if (research.get("execution_class") != exec_class or identity.get("experiment_id") != experiment
                or identity.get("object") != cfg.object_id or identity.get("session") != cfg.session_id):
            raise IntegrityError(f"research record of {stage}#{attempt} disagrees with the recorded identity")
    elif len(by_role.get("failure_summary", [])) == 1:
        summary = read_json(guard.resolve(by_role["failure_summary"][0]["path"]))
    else:
        raise IntegrityError(f"{stage}#{attempt} has neither a research record nor a failure summary")
    state_digest = sha256_json(a)
    name = f"{stage}-a{attempt:02d}-{a['status'].lower()}.json"
    target = guard.results_root(experiment, cfg.object_id, cfg.session_id) / exec_class / name
    guard.resolve(target)  # no symlinks/junctions anywhere on the way
    if target.exists():
        if read_json(target).get("state_record_sha256") == state_digest:
            return target  # already exported, identical
        raise IntegrityError(f"a different immutable record already exists: {guard.to_rel(target)}")
    guard.check_results_write(target, experiment, cfg.object_id, cfg.session_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    source = research or {}
    doc = {
        "schema": EXPORT_SCHEMA,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "identity": {"experiment_id": experiment, "object": cfg.object_id, "session": cfg.session_id,
                     "stage": stage, "attempt": attempt, "status": a["status"]},
        "execution_class": exec_class,
        "inference": a.get("inference"),
        "methodology_version": source.get("methodology_version"),
        "record_kind": "research_record" if research else "failure_summary",
        "currency_at_export": session.attempt_currency(stage, attempt),
        "state_record_sha256": state_digest,
        "attempt": {k: a[k] for k in ("started_at", "ended_at", "script", "config_sha256", "failure",
                                      "approval", "superseded", "history")},
        "inputs": [{k: i.get(k) for k in ("kind", "path", "sha256", "size_bytes", "stage", "attempt", "role")}
                   for i in a["inputs"]],
        "artifacts": [{k: o.get(k) for k in ("path", "sha256", "size_bytes", "role", "incomplete")}
                      | {"verified": True} for o in a["outputs"]],
        "research_record_ref": ({"path": by_role["research_record"][0]["path"],
                                 "sha256": by_role["research_record"][0]["sha256"]} if research else None),
        "research_record": research or {"available": False,
                                        "reason": "no research record was written for this attempt"},
        "failure_summary": summary,
    }
    write_json_exclusive(target, doc)
    return target


def export_session(session):
    """Export every non-running attempt; per-attempt problems are collected, never fatal to the rest."""
    result = ExportResult()
    for stage, entry in sorted(session.state.load()["stages"].items()):
        for a in entry["attempts"]:
            if a["status"] == st.RUNNING:
                continue
            try:
                result.append(export_attempt(session, stage, a["attempt"]))
            except (IntegrityError, StateError) as exc:
                result.errors.append((stage, a["attempt"], f"{type(exc).__name__}: {exc}"))
    return result


def current_status(session, exported_path):
    """Classify an exported record against the live state (read-only; the record is never rewritten)."""
    doc = read_json(exported_path)
    ident = doc["identity"]
    if ident["object"] != session.config.object_id or ident["session"] != session.config.session_id:
        raise CrossObjectError("exported record belongs to a different object/session")
    live = session.attempt_currency(ident["stage"], ident["attempt"])
    if live["classification"] == "current":
        attempt = session.state.attempt(ident["stage"], ident["attempt"])
        if doc.get("state_record_sha256") != sha256_json(attempt):
            live = {"classification": "historical",
                    "reasons": ["exported snapshot differs from the current attempt state"]}
    live["exported_status"] = ident["status"]
    live["currency_at_export"] = doc["currency_at_export"]["classification"]
    live["execution_class"] = doc["execution_class"]
    return live


def current_results(session):
    """Exported records whose attempt is still current (historical and stale ones are excluded)."""
    root = session.guard.results_root(session.config.experiment_id, session.config.object_id,
                                      session.config.session_id)
    out = []
    if root.is_dir():
        for p in sorted(root.rglob("*.json")):
            if current_status(session, p)["classification"] == "current":
                out.append(p)
    return out
