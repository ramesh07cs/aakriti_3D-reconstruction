"""Synthetic multi-ring image fixtures for Level 1-3 tests (no real datasets)."""
import copy
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from _fixtures import GENERIC_CONFIG, ProjectCase, make_config  # noqa: F401
from aakriti_pipeline.config import parse_config
from aakriti_pipeline.session import Session

INCOMING = "data/objects/pot/s01/incoming"
RING_HUES = {"bottom": (200, 120, 60), "mid": (60, 160, 90), "top": (70, 100, 200), "extra": (180, 60, 160)}


def pipeline_config(**overrides):
    d = copy.deepcopy(GENERIC_CONFIG)
    d["raw_inputs"] = [INCOMING]
    d["rings"] = [{"name": "bottom", "order": 0}, {"name": "mid", "order": 1}, {"name": "top", "order": 2}]
    d["approval_stages"] = ["l02_pilot", "l02_mask_verification"]
    d["within_ring_order"] = {"basis": "filename_sequence", "closed_loop": True}
    d["segmentation"] = {"cpu_threads": 1}
    d.update(overrides)
    return parse_config(d)


def synth_image(ring, index, size=(240, 320)):
    """A coloured ellipse ('object') on a plain background, shifted per index."""
    w, h = size
    img = Image.new("RGB", size, (235, 235, 235))
    draw = ImageDraw.Draw(img)
    dx = (index * 7) % 30 - 15
    box = [w * 0.25 + dx, h * 0.2, w * 0.75 + dx, h * 0.8]
    draw.ellipse(box, fill=RING_HUES[ring])
    draw.rectangle([w * 0.4 + dx, h * 0.35, w * 0.6 + dx, h * 0.5], fill=(240, 240, 20))
    arr = np.asarray(img).astype(np.int16)
    arr += np.random.default_rng(index * 31 + len(ring)).integers(-3, 4, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def make_incoming(root, counts, big_one=True, folder_case=str.capitalize):
    """Write <ring>/<name>.jpg files under the configured raw input; returns list of paths."""
    base = Path(root) / INCOMING
    paths = []
    for ring, n in counts.items():
        folder = base / folder_case(ring)
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(1, n + 1):
            size = (2400, 1800) if big_one and ring == "mid" and i == 1 else (240, 320)
            p = folder / f"IMG_{ring[:1]}{i:03d}.jpg"
            synth_image(ring, i, size).save(p, quality=92)
            paths.append(p)
    return paths


class PipelineCase(ProjectCase):
    COUNTS = {"bottom": 5, "mid": 5, "top": 5}

    def setUp(self):
        super().setUp()
        self.config = pipeline_config()
        make_incoming(self.root, self.COUNTS)

    def read(self, session, stage, role, attempt=None):
        """Rows of the CSV output with ``role`` of the latest attempt of ``stage``."""
        a = session.state.latest(session.state.load(), stage)
        rec = next(o for o in a["outputs"] if o["role"] == role)
        with open(session.guard.resolve(rec["path"]), encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def out_path(self, session, stage, role):
        a = session.state.latest(session.state.load(), stage)
        rec = next(o for o in a["outputs"] if o["role"] == role)
        return session.guard.resolve(rec["path"])


# ---------------------------------------------------------------------------------------
# Cached synthetic chains: build Level 1 / 2 / 3 once per test process, copy per test.
# ---------------------------------------------------------------------------------------
import atexit
import shutil
import sqlite3
import tempfile
from contextlib import closing

_TMP = Path(tempfile.mkdtemp(prefix="aakriti_p2_"))
atexit.register(lambda: shutil.rmtree(_TMP, ignore_errors=True))
_BUILT = {}
APPROVER = "Test Reviewer"


def write_pilot_manifest(session, per_ring=4, drop=0):
    """Operator-supplied pilot manifest: first ``per_ring`` images of every ring."""
    with closing(sqlite3.connect(session.guard.resolve(_catalog_path(session)).as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT image_id,preview_id,ring FROM images ORDER BY ring,preview_id").fetchall()
    chosen = []
    for ring in sorted({r[2] for r in rows}):
        chosen += [r for r in rows if r[2] == ring][:per_ring]
    chosen = chosen[:len(chosen) - drop] if drop else chosen
    folder = session.data_root / "operator_inputs"
    folder.mkdir(exist_ok=True)
    path = folder / "pilot_manifest.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "preview_id", "ring"])
        w.writerows(chosen)
    return path


def _catalog_path(session):
    a = session.state.latest(session.state.load(), "l01_catalog")
    return next(o["path"] for o in a["outputs"] if o["role"] == "catalog_db")


def _level1(root):
    from aakriti_pipeline.stages import level1 as L1, level1_catalog as C1
    with Session(root, pipeline_config()) as s:
        for fn in (L1.run_ingestion, L1.run_inspection, L1.run_previews, L1.run_preprocessing, L1.run_quality,
                   L1.run_similarity, C1.run_catalog, C1.run_catalog_verification):
            assert fn(s, execution_class="synthetic")[1] == "PASSED", fn.__name__


def _level2(root):
    from aakriti_pipeline.stages import level2 as L2
    with Session(root, pipeline_config()) as s:
        write_pilot_manifest(s)
        assert L2.run_pilot(s, execution_class="synthetic", mock=True)[1] == "NEEDS_APPROVAL"
        s.approve("l02_pilot", 1, APPROVER, "pilot overlays reviewed (synthetic fixture)")
        assert L2.run_full_masks(s, execution_class="synthetic", mock=True)[1] == "PASSED"
        assert L2.run_mask_verification(s, execution_class="synthetic")[1] == "NEEDS_APPROVAL"
        s.approve("l02_mask_verification", 1, APPROVER, "full masks reviewed (synthetic fixture)")


def _level3(root):
    from aakriti_pipeline.stages import level3 as L3
    with Session(root, pipeline_config()) as s:
        for fn in (L3.run_pairing_inputs, L3.run_foreground_similarity, L3.run_candidates, L3.run_graph):
            assert fn(s, execution_class="synthetic")[1] == "PASSED", fn.__name__


def template(level):
    """Path of a finished synthetic project at the requested level ('l1', 'l2', 'l3')."""
    if level in _BUILT:
        return _BUILT[level]
    root = _TMP / level / "proj"
    if level == "l1":
        build_project_root = ProjectCase  # noqa: F841 (documentation only)
        from _fixtures import build_project
        build_project(root)
        make_incoming(root, PipelineCase.COUNTS)
        _level1(root)
    else:
        previous = {"l2": "l1", "l3": "l2"}[level]
        shutil.copytree(template(previous), root)
        {"l2": _level2, "l3": _level3}[level](root)
    _BUILT[level] = root
    return root


class ChainCase(ProjectCase):
    """Fresh copy of a finished synthetic project per test. Set LEVEL = 'l1' | 'l2' | 'l3'."""
    LEVEL = "l1"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve() / "proj"
        shutil.copytree(template(self.LEVEL), self.root)
        self.config = pipeline_config()
        self.script = "scripts/stage_script.py"

    read = PipelineCase.read
    out_path = PipelineCase.out_path

    def record(self, session, stage, attempt=None):
        import json
        a = (session.state.attempt(stage, attempt) if attempt
             else session.state.latest(session.state.load(), stage))
        rec = next(o for o in a["outputs"] if o["role"] == "research_record")
        return json.loads(session.guard.resolve(rec["path"]).read_text(encoding="utf-8"))
