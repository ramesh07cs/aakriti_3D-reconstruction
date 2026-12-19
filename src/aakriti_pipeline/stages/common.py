"""Shared helpers for stage implementations."""
import csv
import hashlib
import io
import json
import sys
from collections import Counter
from math import comb
from pathlib import Path

# The frozen algorithm modules live in src/aakriti; make them importable when this package is
# used from a different working directory.
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ..errors import IntegrityError, UpstreamError  # noqa: E402
from ..fileio import read_csv, sha256_file  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}  # as original ingestion


def script_path(module_file):
    return Path(module_file).resolve()


class Inputs:
    """Verified upstream artifacts of one attempt, looked up by (stage, role)."""

    def __init__(self, session, run):
        self.session = session
        self.records = session.state.attempt(run.stage, run.attempt)["inputs"]

    def find(self, stage, role=None):
        return [r for r in self.records if r.get("from_stage") == stage
                and (role is None or r.get("role") == role)]

    def path(self, stage, role):
        found = self.find(stage, role)
        if len(found) != 1:
            raise UpstreamError(f"expected exactly one '{role}' artifact from {stage}, found {len(found)}")
        return self.session.guard.resolve(found[0]["path"])

    def paths(self, stage, role):
        return [self.session.guard.resolve(r["path"]) for r in self.find(stage, role)]

    def record(self, stage, role):
        found = self.find(stage, role)
        if len(found) != 1:
            raise UpstreamError(f"expected exactly one '{role}' artifact from {stage}, found {len(found)}")
        return found[0]

    def rows(self, stage, role):
        return read_csv(self.path(stage, role))

    def json(self, stage, role):
        return json.loads(self.path(stage, role).read_text(encoding="utf-8"))

    def attempt(self, stage):
        attempts = {r["attempt"] for r in self.find(stage)}
        return attempts.pop() if len(attempts) == 1 else None


def require(condition, message):
    if not condition:
        raise IntegrityError(message)


def to_bool(value):
    return str(value).strip().lower() == "true"


def ring_counts(rows):
    return dict(sorted(Counter(r["ring"] for r in rows).items()))


def exhaustive_pairs(n):
    return comb(n, 2)


def rel(session, path):
    return session.guard.to_rel(path)


def sha_matches(path, digest):
    return sha256_file(path) == digest


def csv_text(rows, columns=None):
    cols = list(columns) if columns else list(rows[0])
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def stable_id(*parts):
    return hashlib.sha256(json.dumps(list(parts)).encode()).hexdigest()
