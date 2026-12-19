"""Artifact records: registration and integrity verification."""
from pathlib import PurePosixPath

from .errors import CrossObjectError, IntegrityError, UpstreamError
from .fileio import sha256_file

_REQUIRED = {"kind", "path", "sha256", "size_bytes"}


def in_namespace(rel, object_id, session_id):
    parts = PurePosixPath(rel).parts
    return (parts[:3] == ("runs", object_id, session_id)
            or parts[:4] == ("data", "objects", object_id, session_id))


def make_record(guard, path, object_id, session_id, stage, attempt, role="output"):
    """Hash a file produced by this object/session and describe it."""
    p = guard.resolve(path)
    rel = guard.to_rel(p)
    if not in_namespace(rel, object_id, session_id):
        raise CrossObjectError(f"artifact {rel} is not inside the {object_id}/{session_id} namespace")
    if not p.is_file():
        raise IntegrityError(f"artifact does not exist: {rel}")
    return {"kind": "artifact", "path": rel, "sha256": sha256_file(p), "size_bytes": p.stat().st_size,
            "object": object_id, "session": session_id, "stage": stage, "attempt": attempt,
            "role": role}


def make_external_record(guard, path, role="external_input"):
    """Hash a raw input file (no object/session stamp; read-only use)."""
    p = guard.resolve(path)
    if not p.is_file():
        raise UpstreamError(f"external input does not exist: {guard.to_rel(p)}")
    return {"kind": "external", "path": guard.to_rel(p), "sha256": sha256_file(p),
            "size_bytes": p.stat().st_size, "role": role}


def verify_record(guard, record, object_id, session_id):
    """Raise unless the recorded file exists, belongs to this object/session, and matches its hash."""
    missing = _REQUIRED - set(record)
    if missing:
        raise IntegrityError(f"malformed artifact record, missing {sorted(missing)}")
    if record["kind"] == "artifact":
        if record.get("object") != object_id or record.get("session") != session_id:
            raise CrossObjectError(
                f"artifact {record['path']} belongs to {record.get('object')}/{record.get('session')}, "
                f"not {object_id}/{session_id}")
        if not in_namespace(record["path"], object_id, session_id):
            raise CrossObjectError(f"artifact path outside {object_id}/{session_id}: {record['path']}")
    elif record["kind"] != "external":
        raise IntegrityError(f"unknown artifact kind {record['kind']!r}")
    p = guard.resolve(record["path"])
    if not p.is_file():
        raise UpstreamError(f"artifact missing: {record['path']}")
    if p.stat().st_size != record["size_bytes"]:
        raise IntegrityError(f"artifact size changed: {record['path']}")
    if sha256_file(p) != record["sha256"]:
        raise IntegrityError(f"artifact hash mismatch: {record['path']}")


def verify_records(guard, records, object_id, session_id):
    for r in records:
        verify_record(guard, r, object_id, session_id)
