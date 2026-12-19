"""Synthetic fixtures: a throw-away project root with a fake frozen baseline manifest."""
import copy
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from aakriti_pipeline.config import parse_config
from aakriti_pipeline.session import Session

MANIFEST_REL = "baseline_protection/manifests/test-baseline"
LEGACY_FILES = {
    "src/aakriti/legacy.py": b"print('legacy')\n",
    "scripts/run_legacy.py": b"# legacy script\n",
    "config.json": b"{}\n",
    "runs/level1-20260101-000000-000001/summary.json": b'{"object": "Buddha"}\n',
    "data/raw/Buddha/img_001.jpg": b"jpegbytes",
    "defense/notes.md": b"notes\n",
    "project_audit.md": b"audit\n",
}
GENERIC_CONFIG = {
    "config_version": "1", "object": "pot", "session": "s01", "display_name": "Pot",
    "raw_inputs": ["data/raw/Pot"],
    "rings": [{"name": "top", "order": 0}, {"name": "mid", "order": 1}],
    "approval_stages": ["l02_masks"],
    "protected_manifest": MANIFEST_REL,
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build_project(root):
    root = Path(root)
    for rel, data in LEGACY_FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    (root / "data/raw/Pot").mkdir(parents=True, exist_ok=True)
    (root / "data/raw/Pot/p1.jpg").write_bytes(b"pot-photo-1")
    (root / "data/raw/Pot/p2.jpg").write_bytes(b"pot-photo-2")
    mdir = root / MANIFEST_REL
    mdir.mkdir(parents=True)
    rows = []
    for p in sorted(x for x in root.rglob("*") if x.is_file() and "baseline_protection" not in x.parts):
        rows.append((sha(p.read_bytes()), p.stat().st_size, p.relative_to(root).as_posix()))
    with open(mdir / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sha256", "size_bytes", "relative_path"])
        w.writerows(rows)
    (mdir / "git_state.txt").write_text("HEAD: test\n", encoding="utf-8")
    (mdir / "tracked_inventory.txt").write_text("", encoding="utf-8")
    summary = {"protected_files": len(rows),
               "manifest_sha256": sha((mdir / "manifest.csv").read_bytes()),
               "git_state_sha256": sha((mdir / "git_state.txt").read_bytes()),
               "tracked_inventory_sha256": sha((mdir / "tracked_inventory.txt").read_bytes())}
    (mdir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (root / "scripts/stage_script.py").write_text("# new stage script\n", encoding="utf-8")
    return root


def make_config(**overrides):
    d = copy.deepcopy(GENERIC_CONFIG)
    d.update(overrides)
    return parse_config(d)


class ProjectCase(unittest.TestCase):
    """Creates a fresh synthetic project per test."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = build_project(Path(self._tmp.name).resolve() / "proj")
        self.config = make_config()
        # a "new" stage script (added after the baseline; not part of it)
        self.script = "scripts/stage_script.py"

    def session(self, config=None):
        return Session(self.root, config or self.config)

    def run_stage(self, s, stage, upstream=(), name="out.json", payload=None, succeed=True):
        run = s.start_stage(stage, self.script, upstream=upstream)
        run.write_json(name, payload or {"stage": stage})
        if succeed:
            run.succeed()
        return run
