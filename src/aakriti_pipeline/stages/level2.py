"""Level 2 - background segmentation (generalized). The selected workflow is preserved: Rembg
U2-Net, CPU provider, grayscale score threshold 128, scores never treated as probabilities.
No GrabCut or SAM experiment is repeated; the pilot is an explicit operator-supplied manifest.

Stages: l02_pilot (human approval) -> l02_full_masks -> l02_mask_verification (human approval).
"""
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from ..capture import require_supplementary_approval, supplementary_groups
from ..errors import ConfigError, IntegrityError, UnsupportedPilotDesign
from ..fileio import read_csv, sha256_file
from ..methodology import SCORE_MAP_NOTE, SEGMENTATION
from ..research import stage_run
from .common import Inputs, require, ring_counts, script_path
from .level1_catalog import S_CATALOG, S_CATALOG_VERIFY

S_PILOT, S_FULL, S_MASKVERIFY = "l02_pilot", "l02_full_masks", "l02_mask_verification"
SCRIPT = script_path(__file__)
WORKER = Path(__file__).resolve().parents[1] / "rembg_worker.py"
SRC_ROOT = Path(__file__).resolve().parents[2]
L1_UPSTREAM = [S_CATALOG, S_CATALOG_VERIFY]
OPERATOR_PILOT_MANIFEST = "data/objects/{object}/{session}/operator_inputs/pilot_manifest.csv"
WORKER_ENV_KEYS = ("model", "threshold", "cpu_threads", "providers", "checkpoint_sha256", "rembg_version",
                   "onnxruntime_version", "numpy_version", "module_sha256", "worker_sha256", "inference",
                   "weights_unchanged")


def read_mask(path, size, expected_sha):
    """Original read_mask semantics: hash, PNG grayscale grid, strictly binary 0/255 values."""
    require(sha256_file(path) == expected_sha, f"mask digest mismatch: {path}")
    with Image.open(path) as im:
        require(im.format == "PNG" and im.mode == "L" and im.size == tuple(size), f"mask grid mismatch: {path}")
        arr = np.array(im)
    require(bool(np.all((arr == 0) | (arr == 255))), f"non-binary mask: {path}")
    return arr


def _catalog_images(session, inputs):
    from aakriti.mask_dataset import load_catalog_images
    catalog = inputs.path(S_CATALOG, "catalog_db")
    expected = inputs.record(S_CATALOG, "catalog_db")["sha256"]
    return load_catalog_images(session.guard.root, catalog, session.data_root, session.config.object_id,
                               expected, None), catalog


def check_worker_provenance(state, mock):
    """Worker/checkpoint provenance gates shared by the pilot and the full run."""
    require(state["model"] == SEGMENTATION["model"] and int(state["threshold"]) == SEGMENTATION["threshold"],
            "worker model/threshold differ from the locked methodology")
    require(state["inference"] == ("mock" if mock else "actual"), "worker inference kind mismatch")
    require(state.get("worker_sha256") == sha256_file(WORKER), "worker script hash differs from the installed worker")
    if not mock:
        require(state["providers"] == ["CPUExecutionProvider"], "unexpected inference providers")
        require(list(state["checkpoint_sha256"].values()) == [SEGMENTATION["checkpoint_sha256"]],
                "checkpoint differs from the checkpoint executed for Buddha; methodology change needs approval")
        require(state.get("checkpoint_verified_before_init") is True, "checkpoint was not verified before initialisation")
        require(state.get("weights_unchanged") is True, "weights folder was modified or supplemented")
        require(state.get("module_sha256") == sha256_file(SRC_ROOT / "aakriti" / "segmentation_rembg.py"),
                "segmentation_rembg module differs from the frozen module")


def _register_partial(session, run, rec, cwd, rows):
    """After a worker failure keep what can be safely validated: logs (already registered), worker state,
    and masks/score maps that exist, match their recorded hash and have the right grid. Anything else is
    left in place but listed as an unvalidated partial file (never hashed as an output)."""
    for name, role in (("worker_run.json", "worker_run"), ("worker_results.csv", "worker_results_partial"),
                       ("rembg_requirements_snapshot.txt", "worker_requirements")):
        if (cwd / name).is_file():
            run.register_output(cwd / name, role)
    produced = {}
    try:
        produced = {r["image_id"]: r for r in read_csv(cwd / "worker_results.csv")}
    except (OSError, KeyError, ValueError):
        pass
    by_id = {r["image_id"]: r for r in rows}
    for uid, w in produced.items():
        r = by_id.get(uid)
        if r is None:
            continue
        size = (int(r["width"]), int(r["height"]))
        rel = "/".join(Path(r["png_path"]).parts[-2:])
        for kind, role, digest_key in (("masks", "partial_mask", "mask_sha256"), ("scores", "partial_score_map", "score_sha256")):
            path = (cwd / kind / (rel + ".png")).resolve()
            try:
                ok = (path.is_file() and cwd in path.parents and sha256_file(path) == w[digest_key])
                if ok:
                    with Image.open(path) as im:
                        ok = im.format == "PNG" and im.mode == "L" and im.size == size
            except (OSError, KeyError, ValueError):
                ok = False
            if ok:
                run.register_output(path, role)
    registered = {session.guard.resolve(r["path"]) for r in run._outputs.values()}
    strays = [p.relative_to(cwd).as_posix() for p in cwd.rglob("*") if p.is_file() and p not in registered]
    if strays:
        rec.warn(f"unvalidated partial worker files left unregistered: {strays[:20]}")
    rec.observe(f"worker failed after {len(produced)} produced image(s); validated partial outputs registered")


def _run_worker(session, run, rec, rows, *, mock, mock_overrides=None):
    """Run the isolated worker for ``rows``; verify and register everything it wrote."""
    seg = session.config.segmentation
    if mock:
        python = Path(sys.executable)
    else:
        if not seg.get("worker_python"):
            raise ConfigError("segmentation.worker_python must name the separate Rembg environment's Python")
        python = Path(seg["worker_python"]).resolve()
        if not python.is_file() or python == Path(sys.executable).resolve():
            raise ConfigError("use the separate Rembg environment's Python executable")
    images = [{"image_id": r["image_id"], "preview_id": r["preview_id"], "sha256": r["sha256"],
               "width": r["width"], "height": r["height"],
               "path": str(session.guard.resolve(r["png_path"])),
               "rel": "/".join(Path(r["png_path"]).parts[-2:])} for r in rows]
    job = {"model": SEGMENTATION["model"], "threshold": SEGMENTATION["threshold"],
           "cpu_threads": seg["cpu_threads"], "mock": mock, "mock_overrides": mock_overrides or {},
           "src_root": str(SRC_ROOT), "weights_dir": str(session.guard.resolve(seg["weights_dir"])),
           "expected_checkpoint_sha256": SEGMENTATION["checkpoint_sha256"],
           "output_dir": str(run.run_dir), "images": images}
    run.write_json("worker_request.json", job, "worker_request")
    cwd = session.guard.resolve(run.run_dir)  # validated working directory: this attempt's directory
    started = time.perf_counter()
    proc = subprocess.run([str(python), str(WORKER), "--request", str(cwd / "worker_request.json")],
                          cwd=str(cwd), capture_output=True, text=True)
    rec.measure("worker_wall_seconds", time.perf_counter() - started, "s")
    run.write_text("worker_stdout.txt", proc.stdout, "worker_log")
    run.write_text("worker_stderr.txt", proc.stderr, "worker_log")
    try:
        if proc.returncode != 0:
            raise IntegrityError(f"Rembg worker failed (exit code {proc.returncode}): {proc.stderr.strip()[-400:]}")
        state_path = cwd / "worker_run.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        run.register_output(state_path, "worker_run")
        run.register_output(cwd / "worker_results.csv", "worker_results")
        if (cwd / "rembg_requirements_snapshot.txt").exists():
            run.register_output(cwd / "rembg_requirements_snapshot.txt", "worker_requirements")
        produced = {r["image_id"]: r for r in read_csv(cwd / "worker_results.csv")}
        require(state["status"] == "generated" and state["completed_images"] == len(rows)
                and produced.keys() == {r["image_id"] for r in rows}, "worker output incomplete or duplicated")
        check_worker_provenance(state, mock)
    except (IntegrityError, OSError, KeyError, ValueError):
        _register_partial(session, run, rec, cwd, rows)
        raise
    if mock:
        rec.warn("MOCK inference: masks are synthetic stand-ins, not U2-Net output")
    rec.measure("worker_environment", {k: state.get(k) for k in WORKER_ENV_KEYS}, None)
    return state, produced, cwd


def _check_output(run, cwd, w, r, threshold):
    """Verify one worker output pair against the working image; register it; return arrays."""
    size = (int(r["width"]), int(r["height"]))
    require(w["source_sha256"] == r["sha256"], f"worker source hash differs: {r['preview_id']}")
    rel = "/".join(Path(r["png_path"]).parts[-2:])
    mp, sp = (cwd / w["mask_path"]).resolve(), (cwd / w["score_path"]).resolve()
    require(mp == (cwd / "masks" / (rel + ".png")).resolve() and sp == (cwd / "scores" / (rel + ".png")).resolve(),
            f"incorrect mirrored output path: {r['preview_id']}")
    mask = read_mask(mp, size, w["mask_sha256"])
    require(sha256_file(sp) == w["score_sha256"], f"score file hash mismatch: {r['preview_id']}")
    with Image.open(sp) as im:
        require(im.format == "PNG" and im.mode == "L" and im.size == size, f"score grid mismatch: {r['preview_id']}")
        scores = np.array(im)
    require(np.array_equal((scores >= threshold).astype(np.uint8) * 255, mask),
            f"binary mask does not match stored score threshold: {r['preview_id']}")
    run.register_output(mp, "mask")
    run.register_output(sp, "score_map")
    return mask, scores, mp, sp


def _overlay(session, run, r, mask):
    from aakriti.segmentation_grabcut import overlay_background
    with Image.open(session.guard.resolve(r["png_path"])) as im:
        require(im.format == "PNG" and im.mode == "RGB" and im.size == mask.shape[::-1], "working PNG grid mismatch")
        rgb = np.array(im)
    out = run.path(f"overlays/{r['preview_id']}.jpg")
    Image.fromarray(overlay_background(rgb, mask)).save(out, quality=95)
    run.register_output(out, "overlay")
    return out


def _sweep(session, run):
    """Every file the worker left in the attempt directory must be registered (no stray outputs)."""
    registered = {session.guard.resolve(r["path"]) for r in run._outputs.values()}
    stray = [p for p in run.run_dir.rglob("*") if p.is_file() and p not in registered]
    require(not stray, f"unexpected files in attempt directory: {[p.name for p in stray][:5]}")


# --------------------------------------------------------------------------------------
# Pilot
# --------------------------------------------------------------------------------------
def load_pilot_manifest(session, path, catalog_rows, rec):
    rows = read_csv(path)
    require(rows and {"image_id", "preview_id", "ring"} <= set(rows[0]), "pilot manifest needs image_id, preview_id, ring")
    ids = [r["image_id"] for r in rows]
    require(len(ids) == len(set(ids)), "duplicate pilot identities")
    by_id = {r["image_id"]: r for r in catalog_rows}
    for r in rows:
        c = by_id.get(r["image_id"])
        require(c is not None, f"pilot image not in catalog: {r['image_id']}")
        require(c["preview_id"] == r["preview_id"] and c["ring"] == r["ring"], f"pilot row disagrees with catalog: {r['preview_id']}")
    per_ring = ring_counts(rows)
    available = ring_counts(catalog_rows)
    expected = {ring: min(SEGMENTATION["pilot_images_per_ring"], n) for ring, n in available.items()}
    design_ok = per_ring == expected
    rec.measure("pilot_images_per_ring", per_ring, "images")
    rec.measure("pilot_design_expected_per_ring", expected, "images")
    rec.validate("pilot manifest matches the original design (4 per ring, all rings)", design_ok,
                 f"{per_ring} vs {expected}")
    if not design_ok:
        approval = session.config.segmentation.get("pilot_deviation_approval")
        if not approval:
            raise UnsupportedPilotDesign(
                f"pilot manifest has {per_ring} but the preserved design needs {expected}; a different design "
                f"changes the methodology and needs explicit approval (segmentation.pilot_deviation_approval)")
        rec.warn(f"pilot design deviates from the original and was approved by reference: {approval}")
    return [by_id[r["image_id"]] for r in rows]


def run_pilot(session, *, execution_class, mock=False, mock_overrides=None, pilot_manifest=None):
    from aakriti.segmentation_grabcut import describe_mask
    cfg = session.config
    manifest_rel = pilot_manifest or OPERATOR_PILOT_MANIFEST.format(object=cfg.object_id, session=cfg.session_id)
    with stage_run(session, S_PILOT, script=SCRIPT, upstream=L1_UPSTREAM, external_inputs=[manifest_rel],
                   execution_class=execution_class, inference="mock" if mock else "actual", requires_approval=True,
                   parameters={"method": SEGMENTATION["method"], "model": SEGMENTATION["model"],
                               "threshold": SEGMENTATION["threshold"], "cpu_threads": cfg.segmentation["cpu_threads"],
                               "pilot_manifest": manifest_rel}) as (run, rec):
        inputs = Inputs(session, run)
        require_supplementary_approval(cfg, "pilot sampling")
        rec.measure("supplementary_groups", supplementary_groups(cfg), "rings")
        catalog_rows, _ = _catalog_images(session, inputs)
        pilot = load_pilot_manifest(session, session.guard.resolve(manifest_rel), catalog_rows, rec)
        run.write_rows("pilot_manifest_used.csv", [{k: r[k] for k in ("image_id", "preview_id", "ring", "png_path",
                                                                       "width", "height", "sha256")} for r in pilot],
                       "pilot_manifest_used")
        state, produced, cwd = _run_worker(session, run, rec, pilot, mock=mock, mock_overrides=mock_overrides)
        run.makedirs("overlays")
        results = []
        for r in pilot:
            w = produced[r["image_id"]]
            mask, scores, mp, sp = _check_output(run, cwd, w, r, SEGMENTATION["threshold"])
            op = _overlay(session, run, r, mask)
            results.append({**{k: r[k] for k in ("image_id", "preview_id", "ring", "png_path", "width", "height", "sha256")},
                            **describe_mask(mask), "seconds": float(w["seconds"]),
                            "mask_path": w["mask_path"], "mask_sha256": w["mask_sha256"],
                            "score_path": w["score_path"], "score_sha256": w["score_sha256"],
                            "overlay_path": op.relative_to(cwd).as_posix(), "review_status": "PENDING"})
        run.write_rows("results.csv", results, "pilot_results")
        coverage = [r["foreground_percent"] for r in results]
        bounds = [min(coverage), max(coverage)]
        degenerate = [r["preview_id"] for r in results if r["degenerate"]]
        summary = {"object": cfg.object_id, "session": cfg.session_id, "model": SEGMENTATION["model"],
                   "threshold": SEGMENTATION["threshold"], "pilot_images": len(results),
                   "ring_counts": ring_counts(results), "coverage_bounds_percent": bounds,
                   "degenerate_masks": degenerate, "inference": state["inference"],
                   "mean_inference_seconds": float(np.mean([r["seconds"] for r in results])),
                   "visual_review": "PENDING", "automatic_rejection": False,
                   "bounds_derivation": "min/max foreground percent over this object's pilot masks (original method)"}
        run.write_json("pilot_summary.json", summary, "pilot_summary")
        _sweep(session, run)
        rec.measure("pilot_images", len(results), "images")
        rec.measure("coverage_bounds_percent", bounds, "percent of image pixels")
        rec.measure("degenerate_masks", len(degenerate), "masks")
        rec.measure("mean_inference_seconds", summary["mean_inference_seconds"], "s/image")
        if degenerate:
            rec.warn(f"degenerate pilot masks need review: {degenerate}")
        rec.limit(SCORE_MAP_NOTE)
        rec.limit("The pilot approval is a human visual decision recorded in pipeline_state.json; it does not "
                  "establish mask accuracy for downstream reconstruction.")
    return run.attempt, session.state.status(S_PILOT)


# --------------------------------------------------------------------------------------
# Full dataset
# --------------------------------------------------------------------------------------
def _pilot_context(session, inputs, catalog_rows):
    pilot_rows = read_csv(inputs.path(S_PILOT, "pilot_results"))
    pilot_dir = inputs.path(S_PILOT, "pilot_results").parent
    pilot_state = json.loads(inputs.path(S_PILOT, "worker_run").read_text(encoding="utf-8"))
    by_id = {r["image_id"]: r for r in catalog_rows}
    for r in pilot_rows:
        c = by_id.get(r["image_id"])
        require(c is not None and c["sha256"] == r["sha256"] and c["png_path"] == r["png_path"],
                "pilot image differs from catalog")
        read_mask(pilot_dir / r["mask_path"], (int(r["width"]), int(r["height"])), r["mask_sha256"])
    cover = [float(r["foreground_percent"]) for r in pilot_rows]
    return {r["image_id"]: r for r in pilot_rows}, pilot_dir, pilot_state, [min(cover), max(cover)]


def run_full_masks(session, *, execution_class, mock=False, mock_overrides=None):
    from aakriti.mask_dataset import flag_counts, mask_quality_metrics
    from aakriti.segmentation_sam import mask_agreement
    cfg = session.config
    with stage_run(session, S_FULL, script=SCRIPT, upstream=L1_UPSTREAM + [S_PILOT], execution_class=execution_class,
                   inference="mock" if mock else "actual",
                   parameters={"method": SEGMENTATION["method"], "model": SEGMENTATION["model"],
                               "threshold": SEGMENTATION["threshold"],
                               "cpu_threads": cfg.segmentation["cpu_threads"],
                               "automatic_rejection": False}) as (run, rec):
        inputs = Inputs(session, run)
        rows, catalog = _catalog_images(session, inputs)
        pilot_by_id, pilot_dir, pilot_state, bounds = _pilot_context(session, inputs, rows)
        run.write_rows("input_manifest.csv", rows, "input_manifest")
        state, produced, cwd = _run_worker(session, run, rec, rows, mock=mock, mock_overrides=mock_overrides)
        for key in WORKER_ENV_KEYS:
            require(state.get(key) == pilot_state.get(key),
                    f"full run differs from the approved pilot in {key}; review the environmental change")
        run.makedirs("overlays")
        results, repeat_ious, identical = [], [], 0
        with open(run.path("foreground_quality.jsonl"), "x", encoding="utf-8") as qfile:
            for r in rows:
                w = produced[r["image_id"]]
                mask, scores, mp, sp = _check_output(run, cwd, w, r, SEGMENTATION["threshold"])
                info, quality = mask_quality_metrics(session.guard.resolve(r["png_path"]), mask, scores, bounds)
                op = _overlay(session, run, r, mask)
                repeat = None
                if r["image_id"] in pilot_by_id:
                    p = pilot_by_id[r["image_id"]]
                    p_mask = read_mask(pilot_dir / p["mask_path"], (int(p["width"]), int(p["height"])), p["mask_sha256"])
                    repeat = mask_agreement(p_mask, mask)["mask_agreement_iou"]
                    if repeat is not None:
                        repeat_ious.append(repeat)
                    identical += int(np.array_equal(p_mask, mask))
                results.append({**r, **info, "seconds": float(w["seconds"]), "mask_path": w["mask_path"],
                                "mask_sha256": w["mask_sha256"], "score_path": w["score_path"],
                                "score_sha256": w["score_sha256"], "overlay_path": op.relative_to(cwd).as_posix(),
                                "repeat_pilot_mask_iou": repeat, "method": SEGMENTATION["model"],
                                "threshold": SEGMENTATION["threshold"]})
                qfile.write(json.dumps({"image_id": r["image_id"], "preview_id": r["preview_id"],
                                        "source_sha256": r["sha256"], "mask_sha256": w["mask_sha256"],
                                        "quality": quality}, allow_nan=False) + "\n")
        run.register_output(run.run_dir / "foreground_quality.jsonl", "foreground_quality")
        run.write_rows("mask_manifest.csv", results, "mask_manifest")
        flagged = [r for r in results if r["review_flags"]]
        run.write_rows("review_queue.csv", flagged, "review_queue", columns=list(results[0].keys()))
        sharp = [r["foreground_sharpness"] for r in results if r["foreground_sharpness"] is not None]
        cover = [r["foreground_percent"] for r in results]
        summary = {"object": cfg.object_id, "session": cfg.session_id, "generated": len(results),
                   "ring_counts": ring_counts(rows), "degenerate_masks": sum(bool(r["degenerate"]) for r in results),
                   "flagged_images": len(flagged), "flag_counts": flag_counts(results),
                   "coverage_min_median_max": [float(np.min(cover)), float(np.median(cover)), float(np.max(cover))],
                   "pilot_coverage_bounds_percent": bounds,
                   "foreground_sharpness_min_median_max": [float(np.min(sharp)), float(np.median(sharp)),
                                                           float(np.max(sharp))] if sharp else None,
                   "foreground_quality_records": len(sharp), "pilot_retested": len(pilot_by_id),
                   "pilot_pixel_identical": identical,
                   "pilot_min_agreement_iou": min(repeat_ious) if repeat_ious else None,
                   "mean_inference_seconds": float(np.mean([r["seconds"] for r in results])),
                   "inference": state["inference"], "visual_review": "PENDING", "automatically_rejected": 0}
        run.write_json("summary.json", summary, "mask_summary")
        require(sha256_file(catalog) == inputs.record(S_CATALOG, "catalog_db")["sha256"],
                "Level 1 catalog changed during the experiment")
        _sweep(session, run)
        rec.measure("masks_generated", len(results), "masks")
        rec.measure("flagged_images", len(flagged), "images")
        rec.measure("flag_counts", summary["flag_counts"], "images")
        rec.measure("degenerate_masks", summary["degenerate_masks"], "masks")
        rec.measure("coverage_min_median_max_percent", summary["coverage_min_median_max"], "percent of image pixels")
        rec.measure("pilot_coverage_bounds_percent", bounds, "percent of image pixels")
        rec.measure("repeated_pilot_agreement", {"images": len(pilot_by_id), "pixel_identical": identical,
                                                 "min_iou": summary["pilot_min_agreement_iou"]}, "IoU")
        rec.measure("mean_inference_seconds", summary["mean_inference_seconds"], "s/image")
        rec.limit(SCORE_MAP_NOTE)
        rec.limit("Review flags are diagnostics, not rejections; no image was discarded.")
        rec.limit("Coverage bounds come from this object's pilot only and are not validated elsewhere.")
    return run.attempt, session.state.status(S_FULL)


# --------------------------------------------------------------------------------------
# Independent verification of the full mask set (human approval follows)
# --------------------------------------------------------------------------------------
def recompute_flags(info, bounds):
    flags = []
    if info["degenerate"]:
        flags.append("degenerate")
    if info["components"] > 1:
        flags.append("multiple_components")
    if info["components"] > 1 and info["largest_component_percent_of_foreground"] < 99.0:
        flags.append("secondary_components_over_1pct")
    if any(info[k] for k in ("touches_top", "touches_bottom", "touches_left", "touches_right")):
        flags.append("foreground_touches_image_border")
    if not bounds[0] <= info["foreground_percent"] <= bounds[1]:
        flags.append("coverage_outside_observed_pilot_range")
    return flags


def run_mask_verification(session, *, execution_class):
    import sqlite3
    from contextlib import closing
    from aakriti.segmentation_grabcut import describe_mask
    cfg = session.config
    with stage_run(session, S_MASKVERIFY, script=SCRIPT, upstream=L1_UPSTREAM + [S_PILOT, S_FULL],
                   execution_class=execution_class, requires_approval=True,
                   parameters={"threshold": SEGMENTATION["threshold"], "independent": True}) as (run, rec):
        inputs = Inputs(session, run)
        manifest = inputs.rows(S_FULL, "mask_manifest")
        summary = inputs.json(S_FULL, "mask_summary")
        full_dir = inputs.path(S_FULL, "mask_manifest").parent
        _, _, _, bounds = _pilot_context(session, inputs, _catalog_images(session, inputs)[0])
        with closing(sqlite3.connect(inputs.path(S_CATALOG, "catalog_db").as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            catalog = {r["image_id"]: dict(r) for r in db.execute(
                "SELECT w.image_id,w.preview_id,w.ring,w.png_path,w.width,w.height,p.sha256 "
                "FROM working_images w JOIN processed p USING(image_id)")}
        ids = {r["image_id"] for r in manifest}
        rec.validate("mask manifest ids equal catalog ids", ids == catalog.keys() and len(manifest) == len(ids),
                     f"{len(manifest)} vs {len(catalog)}")
        rec.validate("ring counts equal catalog ring counts",
                     ring_counts(manifest) == dict(sorted(Counter(c["ring"] for c in catalog.values()).items())))
        rows, flagged, flag_total = [], 0, Counter()
        problems = {"identity": [], "hash": [], "grid": [], "binary": [], "threshold": [], "degenerate": [], "flags": []}
        for r in manifest:
            ref = catalog.get(r["image_id"])
            row = {"image_id": r["image_id"], "preview_id": r["preview_id"], "ring": r["ring"], "status": "PASS"}
            try:
                for key in ("preview_id", "ring", "png_path", "width", "height", "sha256"):
                    if ref is None or str(ref[key]) != str(r[key]):
                        problems["identity"].append(r["preview_id"])
                        raise ValueError("identity")
                size = (int(r["width"]), int(r["height"]))
                image = session.guard.resolve(r["png_path"])
                if sha256_file(image) != r["sha256"]:
                    problems["hash"].append(r["preview_id"])
                    raise ValueError("image hash")
                mask_path, score_path = full_dir / r["mask_path"], full_dir / r["score_path"]
                if sha256_file(mask_path) != r["mask_sha256"] or sha256_file(score_path) != r["score_sha256"]:
                    problems["hash"].append(r["preview_id"])
                    raise ValueError("mask/score hash")
                with Image.open(image) as im:
                    if not (im.format == "PNG" and im.mode == "RGB" and im.size == size):
                        problems["grid"].append(r["preview_id"])
                        raise ValueError("image grid")
                with Image.open(mask_path) as im:
                    mask = np.array(im)
                    if not (im.format == "PNG" and im.mode == "L" and im.size == size):
                        problems["grid"].append(r["preview_id"])
                        raise ValueError("mask grid")
                if not np.all((mask == 0) | (mask == 255)):
                    problems["binary"].append(r["preview_id"])
                    raise ValueError("non-binary")
                with Image.open(score_path) as im:
                    scores = np.array(im)
                if scores.shape != mask.shape or not np.array_equal(
                        (scores >= SEGMENTATION["threshold"]).astype(np.uint8) * 255, mask):
                    problems["threshold"].append(r["preview_id"])
                    raise ValueError("score threshold")
                info = describe_mask(mask)
                if info["degenerate"]:
                    problems["degenerate"].append(r["preview_id"])
                    raise ValueError("degenerate")
                mine = recompute_flags(info, bounds)
                theirs = [f for f in r["review_flags"].split(";") if f and f != "foreground_quality_unavailable"]
                if sorted(mine) != sorted(theirs):
                    problems["flags"].append(r["preview_id"])
                    raise ValueError("review flags differ")
                row.update(foreground_percent=info["foreground_percent"], components=info["components"],
                           recomputed_flags=";".join(mine))
                flagged += bool(mine)
                flag_total.update(mine)
            except ValueError as exc:
                row["status"] = f"FAIL: {exc}"
            rows.append(row)
        run.write_rows("mask_verification.csv", rows, "mask_verification",
                       columns=["image_id", "preview_id", "ring", "status", "foreground_percent", "components",
                                "recomputed_flags"])
        for name, items in problems.items():
            rec.validate(f"no {name} problems", not items, items[:5])
        rec.validate("summary flagged count equals manifest", summary["flagged_images"]
                     == sum(bool(r["review_flags"]) for r in manifest))
        rec.validate("summary degenerate count is zero", summary["degenerate_masks"] == 0)
        failed = [c for c in rec.validation if not c["passed"]]
        run.write_json("mask_verification.json", {"status": "FAIL" if failed else "PASS", "checks": rec.validation,
                                                  "flag_counts": dict(flag_total), "bounds": bounds,
                                                  "images": len(manifest), "human_review": "PENDING"},
                       "mask_verification_summary")
        rec.measure("masks_verified", len(manifest), "masks")
        rec.measure("recomputed_flag_counts", dict(flag_total), "images")
        if failed:
            rec.mark_failed("MaskVerificationFailed", f"{len(failed)} check(s) failed", [c["check"] for c in failed])
        else:
            rec.observe("Technical checks passed; flagged images remain in review_queue.csv for human review.")
        rec.limit("Passing technical checks does not establish mask accuracy; human approval is separate.")
    return run.attempt, session.state.status(S_MASKVERIFY)
