"""Object-scoped SIFT and SuperPoint extraction and archive audits."""
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from zipfile import BadZipFile

import cv2
import numpy as np

from .common import Inputs, require
from .level1 import S_PREPROC
from .level2 import S_FULL
from .level3 import S_GRAPH, S_PAIR_INPUTS
from .phase3_original import check_pilot_provenance, inference_environment, load_original, stage_run
from ..errors import IntegrityError
from ..fileio import read_csv, sha256_file

SIFT = "l04_sift"
SUPERPOINT_PILOT = "l05_superpoint_pilot"
SUPERPOINT = "l05_superpoint"
IMAGE_INPUTS = (S_PAIR_INPUTS, S_GRAPH, S_PREPROC, S_FULL)
SP_REVISION = "5a650c444718caffc2669dc0094cde908f42dd73"
SP_HASH = "52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e"
SP_CONFIGURATION = dict(origin="center", descriptor_dim=256, nms_radius=4, max_num_keypoints=None,
                        detection_threshold=.0005, remove_borders=4)
SIFT_SETTINGS = dict(nfeatures=0, nOctaveLayers=3, contrastThreshold=.04, edgeThreshold=10, sigma=1.6)


def unique(rows, key):
    indexed = {key(row): row for row in rows}
    require(len(rows) == len(indexed), "Duplicate manifest rows")
    return indexed


def pinned(inputs, stage, role, path, digest):
    require(any(r["path"] == path and r["sha256"] == digest for r in inputs.find(stage, role)),
            f"Path or digest not registered as {stage}/{role}: {path}")
    return inputs.session.guard.resolve(path)


def decode(path, flags):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flags)
    require(image is not None, f"Cannot decode: {path}")
    return image


def load_view(inputs, row):
    image = decode(pinned(inputs, S_PREPROC, "working_image", row["png_path"], row["sha256"]),
                   cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    mask = decode(pinned(inputs, S_FULL, "mask", row["mask_path"], row["mask_sha256"]),
                  cv2.IMREAD_UNCHANGED)
    require(mask.dtype == np.uint8 and mask.shape == image.shape[:2] ==
            (int(row["height"]), int(row["width"])) and set(np.unique(mask)) == {0, 255},
            "Invalid image/mask grid or mask values")
    return image, mask


def archive(path):
    try:
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    except (ValueError, OSError, EOFError, BadZipFile) as exc:
        raise IntegrityError(f"Cannot read archive {path}: {exc}") from exc


def save_archive(run, name, arrays, role):
    path = run.path(name)
    with path.open("xb") as output:
        np.savez_compressed(output, **arrays)
    run.register_output(path, role)
    return run.session.guard.to_rel(path), sha256_file(path)


def audit_arrays(data, mask, sift):
    xy = data["xy"]
    n = len(xy)
    h, w = mask.shape
    require(xy.dtype == np.float32 and xy.shape == (n, 2) and n <= 4096
            and np.isfinite(xy).all() and ((0 <= xy) & (xy < [w, h])).all()
            and np.array_equal(data["image_size_wh"], [w, h]), "Invalid feature coordinates")
    x, y = np.floor(xy + .5).astype(int).T
    require(((x < w) & (y < h)).all() and (mask[y, x] == 255).all(), "Feature outside mask")
    descriptors = data["descriptors"]
    require(descriptors.dtype == np.float32 and descriptors.shape == (n, 128 if sift else 256)
            and np.isfinite(descriptors).all(), "Invalid descriptors")
    ordering = data["response" if sift else "keypoint_scores"]
    require(ordering.shape == (n,) and np.isfinite(ordering).all()
            and (ordering[1:] <= ordering[:-1]).all(), "Invalid feature order")
    if sift:
        require((descriptors >= 0).all() and (np.linalg.norm(descriptors, axis=1) > 0).all(),
                "Invalid SIFT descriptor values")
        for key in ("size", "angle", "octave", "class_id"):
            require(data[key].shape == (n,) and np.isfinite(data[key]).all(), f"Invalid {key}")
        require((data["size"] > 0).all(), "Invalid keypoint scale")
    else:
        require(((0 <= ordering) & (ordering <= 1)).all()
                and np.allclose(np.linalg.norm(descriptors, axis=1), 1, atol=1e-3), "Invalid SuperPoint values")
    dist = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1][y, x]
    risk = dist <= (5.3 * data["size"] + 1 if sift else 32)
    require(data["boundary_distance_px"].shape == (n,)
            and np.allclose(data["boundary_distance_px"], dist, atol=1e-4)
            and data["boundary_risk"].dtype == np.bool_
            and np.array_equal(data["boundary_risk"], risk), "Invalid boundary diagnostics")
    gx, gy = (x, y) if sift else xy.T
    cells = [((gx >= xmin) & (gx < xmax) & (gy >= ymin) & (gy < ymax)).any()
             for ymin, ymax in zip(np.arange(9)*h//8, (np.arange(9)*h//8)[1:])
             for xmin, xmax in zip(np.arange(9)*w//8, (np.arange(9)*w//8)[1:])
             if mask[ymin:ymax, xmin:xmax].any()]
    return n, int(risk.sum()), sum(cells) / len(cells)


def unavailable_download(*args, **kwargs):
    raise IntegrityError("Model downloads are disabled")


def mock_features(mask):
    y, x = np.where(mask == 255)
    step = max(1, len(x) // 128)
    xy = np.column_stack((x[::step], y[::step])).astype(np.float32)
    n = len(xy)
    rng = np.random.default_rng(42)
    desc = rng.standard_normal((n, 256)).astype(np.float32)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True)
    dist = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    distance = dist[y[::step], x[::step]]
    return dict(xy=xy, descriptors=desc, keypoint_scores=np.linspace(1, .1, n, dtype=np.float32),
                image_size_wh=np.array(mask.shape[::-1], dtype=np.int32),
                boundary_distance_px=distance, boundary_risk=distance <= 32)


def pilot_views(path, views, session):
    manifest = unique(read_csv(path), lambda row: row["image_id"])
    expected = Counter(row["ring"] for row in views.values())
    require(all(uid in views and all(row[k] == views[uid][k] for k in ("ring", "preview_id"))
                and row["object"] == session.config.object_id and row["session"] == session.config.session_id
                for uid, row in manifest.items()), "Pilot manifest identity mismatch")
    require(Counter(row["ring"] for row in manifest.values()) == dict.fromkeys(expected, 1),
            "SuperPoint pilot requires one explicit view per populated capture group")
    return [views[uid] for uid in manifest]


def _run(session, stage, execution_class, *, mock=False, manifest=None):
    sift, pilot = stage == SIFT, stage == SUPERPOINT_PILOT
    mode = "not_applicable" if sift else ("mock" if mock else "actual")
    dependencies = list(IMAGE_INPUTS)
    if not (sift or pilot):
        dependencies.append(SUPERPOINT_PILOT + "_verify")
    with stage_run(session, stage, script=Path(__file__), upstream=dependencies,
                   external_inputs=[manifest] if pilot else (), execution_class=execution_class,
                   inference=mode) as (run, rec):
        inputs = Inputs(session, run)
        views = unique(inputs.rows(S_PAIR_INPUTS, "input_manifest"), lambda row: row["image_id"])
        selected = pilot_views(session.guard.resolve(manifest), views, session) if pilot else list(views.values())
        require(selected, "No feature inputs")
        rec.parameters.update(max_features=4096, weak_threshold=100, grid=[8, 8],
                              coordinates="Working PNG, zero-based x/y", opencv=cv2.__version__)
        old_threads, old_opencl = cv2.getNumThreads(), cv2.ocl.useOpenCL()
        torch_state = None
        cv2.setNumThreads(4)
        cv2.ocl.setUseOpenCL(False)
        try:
            algorithm = None if mock else load_original(session.guard.root,
                                                         "sift_features" if sift else "superpoint_features", rec)
            if sift:
                rec.parameters.update(sift=SIFT_SETTINGS, boundary_radius_multiplier=5.3, cv_threads=4)
                require(algorithm.PARAMS == SIFT_SETTINGS, "SIFT parameters changed")
                model = cv2.SIFT_create(**SIFT_SETTINGS)
            elif not mock:
                torch = algorithm.torch
                checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / "superpoint_v1.pth"
                require(checkpoint.is_file() and sha256_file(checkpoint) == SP_HASH, "SuperPoint weight mismatch")
                require(torch.cuda.is_available(), "SuperPoint requires CUDA")
                torch_state = (torch.get_rng_state(), torch.cuda.get_rng_state_all(),
                               torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
                               torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
                rec.parameters.update(weights_sha256=SP_HASH, lightglue_revision=SP_REVISION, seed=42,
                                      resize=None, cv_threads=4, tf32=False, cudnn_deterministic=True,
                                      torch=str(torch.__version__), cuda=torch.version.cuda,
                                      boundary_threshold_px=32, numpy=np.__version__)
                with patch.object(torch.hub, "download_url_to_file", unavailable_download):
                    model = algorithm.initialize_model()
                rec.parameters.update(model_configuration=vars(model.conf), device=torch.cuda.get_device_name(0))
                require(vars(model.conf) == SP_CONFIGURATION, "Effective SuperPoint settings changed")
            if not sift:
                provenance = dict(
                    inference=mode, configuration={"implementation": "mock_features"} if mock else vars(model.conf),
                    checkpoint_sha256=None if mock else rec.parameters["weights_sha256"],
                    source_revision=None if mock else rec.parameters["lightglue_revision"],
                    source_sha256=sha256_file(__file__) if mock else
                    rec.parameters["frozen_sources"]["scripts/run_superpoint_features.py"],
                    environment=inference_environment(numpy=np.__version__, opencv=cv2.__version__,
                                                      torch=None if mock else torch, device=0),
                )
                rec.parameters["learned_provenance"] = provenance
                if not pilot:
                    approved = inputs.json(SUPERPOINT_PILOT + "_verify", "feature_audit")
                    check_pilot_provenance("SuperPoint", provenance, approved.get("learned_provenance"))
            run.makedirs("features")
            run.makedirs("overlays")
            rows = []
            for index, view in enumerate(sorted(selected, key=lambda r: r["preview_id"])):
                started = time.perf_counter()
                row = {**view, "status": "FAILED", "error": ""}
                try:
                    image, mask = load_view(inputs, view)
                    if sift:
                        data, detected, eligible = algorithm.extract_features(image, mask, model)
                        stats = dict(detected=detected, foreground=eligible)
                    elif mock:
                        data = mock_features(mask)
                        stats = dict(detected=len(data["xy"]), foreground=len(data["xy"]))
                    else:
                        data, stats = algorithm.extract_features(image, mask, model)
                    n, risk, coverage = audit_arrays(data, mask, sift)
                    row.update(stats, retained=n, weak=n < 100, boundary_risk_count=risk,
                               boundary_risk_ratio=risk / n if n else 0., grid_coverage=coverage,
                               background_removed=stats["detected"]-stats["foreground"],
                               cap_removed=stats["foreground"]-n)
                    if not sift:
                        scores = data["keypoint_scores"]
                        row.update(mean_detection_score=float(scores.mean()) if n else None,
                                   median_detection_score=float(np.median(scores)) if n else None)
                    row["feature_path"], row["feature_sha256"] = save_archive(
                        run, f"features/{index}.npz", data, "feature_archive")
                    overlay = run.path(f"overlays/{index}.jpg")
                    if sift:
                        algorithm.save_overlay(image, mask, data, overlay)
                    elif mock:
                        require(cv2.imwrite(str(overlay), image), "Mock overlay write failed")
                    else:
                        require(cv2.imwrite(str(overlay), algorithm.make_overlay(image, mask, data),
                                            [cv2.IMWRITE_JPEG_QUALITY, 90]), "Overlay write failed")
                    run.register_output(overlay, "feature_overlay")
                    row.update(status="PASS", feature_overlay_path=session.guard.to_rel(overlay),
                               feature_overlay_sha256=sha256_file(overlay))
                except (RuntimeError, ValueError, KeyError, OSError, IntegrityError) as exc:
                    row["error"] = str(exc)
                    rec.warn(f"{view['preview_id']}: {exc}")
                row["feature_seconds"] = time.perf_counter() - started
                rows.append(row)
            run.write_rows("feature_manifest.csv", rows, "feature_manifest",
                           columns=list(dict.fromkeys(k for row in rows for k in row)))
            rec.measure("images", len(rows), "images")
            rec.measure("retained", sum(row.get("retained", 0) for row in rows), "features")
            rec.measure("weak_views", sum(row.get("weak", False) for row in rows), "images")
            rec.measure("peak_gpu_mib", max((row.get("peak_gpu_mib", 0) for row in rows), default=0)
                        if mode == "actual" else None, "MiB")
            if any(row["status"] == "FAILED" for row in rows):
                rec.mark_failed("FeatureExtractionFailure", "One or more feature rows failed")
        finally:
            cv2.setNumThreads(old_threads)
            cv2.ocl.setUseOpenCL(old_opencl)
            if torch_state is not None:
                (cpu_rng, cuda_rng, torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
                 torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) = torch_state
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state_all(cuda_rng)
    return run.attempt, session.state.status(stage)


def run_sift(session, *, execution_class):
    return _run(session, SIFT, execution_class)


def run_superpoint(session, *, execution_class, mock=False, pilot_manifest=None):
    stage = SUPERPOINT_PILOT if pilot_manifest is not None else SUPERPOINT
    return _run(session, stage, execution_class, mock=mock, manifest=pilot_manifest)


def verify_features(session, *, source, execution_class):
    require(source in (SIFT, SUPERPOINT_PILOT, SUPERPOINT), "Unknown feature source")
    stage = source + "_verify"
    parents = [*IMAGE_INPUTS, source]
    if source == SUPERPOINT:
        parents.append(SUPERPOINT_PILOT)
    with stage_run(session, stage, script=Path(__file__), upstream=parents,
                   execution_class=execution_class, requires_approval=source == SUPERPOINT_PILOT) as (run, rec):
        inputs = Inputs(session, run)
        views = unique(inputs.rows(S_PAIR_INPUTS, "input_manifest"), lambda row: row["image_id"])
        rows = unique(inputs.rows(source, "feature_manifest"), lambda row: row["image_id"])
        if source == SUPERPOINT_PILOT:
            require(Counter(views[uid]["ring"] for uid in rows) == dict.fromkeys(
                {r["ring"] for r in views.values()}, 1), "Incomplete pilot groups")
        else:
            require(rows.keys() == views.keys(), "Incomplete feature coverage")
        paths = set()
        pilot_rows = (unique(inputs.rows(SUPERPOINT_PILOT, "feature_manifest"), lambda r: r["image_id"])
                      if source == SUPERPOINT else {})
        repeatability = []
        for uid, row in rows.items():
            view = views[uid]
            require(row["status"] == "PASS" and all(row[k] == v for k, v in view.items()),
                    "Incorrect feature manifest identity or source metadata")
            image, mask = load_view(inputs, view)
            path = pinned(inputs, source, "feature_archive", row["feature_path"], row["feature_sha256"])
            require(path not in paths, "Reused feature archive")
            paths.add(path)
            data = archive(path)
            n, risk, cov = audit_arrays(data, mask, source == SIFT)
            require(n == int(row["retained"]) and risk == int(row["boundary_risk_count"])
                    and np.isclose(cov, float(row["grid_coverage"]))
                    and (n < 100) == (row["weak"] == "True"), "Incorrect feature metrics")
            overlay = pinned(inputs, source, "feature_overlay", row["feature_overlay_path"],
                             row["feature_overlay_sha256"])
            expected = image.shape[:2]
            if source == SIFT:
                scale = min(1., 1100 / max(expected))
                expected = tuple(round(side * scale) for side in expected)
            require(decode(overlay, cv2.IMREAD_COLOR).shape[:2] == expected, "Incorrect overlay dimensions")
            if uid in pilot_rows:
                p = pilot_rows[uid]
                previous = archive(pinned(inputs, SUPERPOINT_PILOT, "feature_archive", p["feature_path"],
                                          p["feature_sha256"]))
                repeatability.append({"image_id": uid, "different_arrays":
                                      sorted(k for k in data if not np.array_equal(data[k], previous[k]))})
        research = inputs.json(source, "research_record")
        provenance = research["parameters"].get("learned_provenance")
        if source != SIFT:
            require(bool(provenance) and provenance["inference"] == research["inference"],
                    "Missing or inconsistent SuperPoint provenance")
        if source == SUPERPOINT:
            pilot_provenance = inputs.json(SUPERPOINT_PILOT, "research_record")["parameters"].get("learned_provenance")
            check_pilot_provenance("SuperPoint", provenance, pilot_provenance)
        run.write_json("feature_audit.json", {"images": len(rows), "inference": research["inference"],
                       "learned_provenance": provenance, "pilot_comparison": repeatability}, "feature_audit")
        rec.measure("verified_images", len(rows), "images")
    return run.attempt, session.state.status(stage)
