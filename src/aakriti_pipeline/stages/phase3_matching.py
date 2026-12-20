"""Common candidate coverage for the classical and learned matching branches."""
import hashlib
import json
import time
from functools import lru_cache
from importlib.metadata import distribution
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from .common import Inputs, require
from .level3 import S_CANDIDATES, S_PAIR_INPUTS, _validate_pairs
from .phase3_features import (IMAGE_INPUTS, SIFT, SUPERPOINT, SP_REVISION, archive, decode, load_view,
                              pinned, save_archive, unique, unavailable_download)
from .phase3_original import check_pilot_provenance, inference_environment, load_original, stage_run
from ..fileio import sha256_file

PILOT = "l06_matching_pilot"
FULL = "l06_matching"
FEATURE_STAGES = {"sift": SIFT, "lightglue": SUPERPOINT}
FEATURE_INPUTS = tuple(s for source in FEATURE_STAGES.values() for s in (source, source + "_verify"))
UPSTREAM = (*IMAGE_INPUTS, S_CANDIDATES, *FEATURE_INPUTS)
BASE = {"matches", "scores", "xy_a", "xy_b", "image_id_a", "image_id_b"}
KEYS = {
    "sift": BASE | {"distance", "second_distance", "ratio", "knn_indices", "knn_distances",
                   "knn_ratios", "ratio_pass_count"},
    "lightglue": BASE | {"matches0", "matches1", "matching_scores0", "matching_scores1", "stop"},
}
WEIGHTS_SHA = "6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a"
LIGHTGLUE = dict(name="lightglue", input_dim=256, descriptor_dim=256, add_scale_ori=False,
                 n_layers=9, num_heads=4, flash=True, mp=False, depth_confidence=.95,
                 width_confidence=.99, filter_threshold=.1, weights="superpoint_lightglue")


def pair(row):
    return row["image_id_a"], row["image_id_b"]


def pid(key):
    return hashlib.sha256("|".join(key).encode()).hexdigest()


def candidates(inputs):
    views = unique(inputs.rows(S_PAIR_INPUTS, "input_manifest"), lambda r: r["image_id"])
    c = inputs.rows(S_CANDIDATES, "candidate_pairs")
    r = inputs.rows(S_CANDIDATES, "recovery_pairs")
    summary = inputs.json(S_CANDIDATES, "candidate_summary")
    keys, recovery = _validate_pairs(c, views, True), _validate_pairs(r, views, False)
    require(keys and not keys & recovery and keys | recovery == set(combinations(sorted(views), 2))
            and len(keys) == summary["candidate_pairs"] and len(recovery) == summary["recovery_pairs"],
            "Invalid candidate/recovery partition")
    return views, c, r


def choose_pairs(rows):
    selected = []
    for group in sorted({r["ring_pair"] for r in rows}):
        ranked = sorted((r for r in rows if r["ring_pair"] == group),
                        key=lambda r: (float(r["combined_similarity"]), *pair(r)))
        selected.extend([ranked[0], ranked[-1]] if len(ranked) > 1 else ranked)
    return selected


def features(inputs):
    manifests = {branch: unique(inputs.rows(source, "feature_manifest"), lambda r: r["image_id"])
                 for branch, source in FEATURE_STAGES.items()}

    @lru_cache(maxsize=16)
    def load(branch, uid):
        row = manifests[branch][uid]
        return archive(pinned(inputs, FEATURE_STAGES[branch], "feature_archive",
                              row["feature_path"], row["feature_sha256"]))

    return manifests, load


def initialize_lightglue(original, record):
    torch, cls = original.torch, original.LightGlue
    require(torch.cuda.is_available(), "LightGlue requires CUDA")
    dist = distribution("lightglue")
    revision = json.loads(dist.read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
    require(revision == SP_REVISION, "Unexpected LightGlue revision")
    name = f"superpoint_lightglue_{cls.version.replace('.', '-')}.pth"
    weights = Path(torch.hub.get_dir()) / "checkpoints" / name
    require(weights.is_file() and sha256_file(weights) == WEIGHTS_SHA, "LightGlue weight mismatch")
    record.parameters.update(weights_sha256=WEIGHTS_SHA, lightglue_revision=revision,
                             torch=str(torch.__version__), cuda=torch.version.cuda,
                             gpu=torch.cuda.get_device_name(0))
    with patch.object(torch.hub, "download_url_to_file", unavailable_download):
        model = cls(features="superpoint", filter_threshold=.1).eval().cuda()
    require(vars(model.conf) == LIGHTGLUE, "Effective LightGlue parameters changed")
    return model


def empty_lightglue(a, b, *, mock=False):
    n, m = len(a["xy"]), len(b["xy"])
    k = min(n, m) if mock else 0
    ids = np.arange(k, dtype=np.int32)
    maps = [np.full(size, -1, dtype=np.int64) for size in (n, m)]
    scores = [np.zeros(size, dtype=np.float32) for size in (n, m)]
    for index, values in zip(maps, scores):
        index[:k], values[:k] = ids, .5
    return dict(matches=np.column_stack((ids, ids)), scores=scores[0][:k].copy(),
                matches0=maps[0], matches1=maps[1], matching_scores0=scores[0],
                matching_scores1=scores[1], stop=np.array(0))


def audit_matches(d, branch, key, a, b):
    require(set(d) == KEYS[branch], "Wrong match archive fields")
    m, scores = d["matches"], d["scores"]
    require(m.ndim == 2 and m.shape[1] == 2 and m.dtype.kind in "iu" and scores.shape == (len(m),)
            and np.isfinite(scores).all() and ((0 <= scores) & (scores <= 1)).all(), "Invalid matches/scores")
    for j, (side, feat, uid) in enumerate(zip("ab", (a, b), key)):
        ids = m[:, j]
        require(((0 <= ids) & (ids < len(feat["xy"]))).all()
                and len(np.unique(ids)) == len(ids) and d["image_id_" + side].item() == uid
                and np.array_equal(d["xy_" + side], feat["xy"][ids]), "Invalid match indices or coordinates")
    if branch == "sift":
        knn, distances, ratios = d["knn_indices"], d["knn_distances"], d["knn_ratios"]
        require(knn.ndim == 2 and knn.shape[1] == 3 and knn.dtype.kind in "iu"
                and len(knn) == (len(a["xy"]) if len(b["xy"]) >= 2 else 0)
                and len(np.unique(knn[:, 0])) == len(knn) and (knn[:, 1] != knn[:, 2]).all()
                and distances.shape == (len(knn), 2) and ratios.shape == (len(knn),)
                and ((knn >= 0) & (knn < [len(a["xy"]), len(b["xy"]), len(b["xy"])])).all()
                and np.isfinite(distances).all() and (distances >= 0).all()
                and (distances[:, 0] <= distances[:, 1]).all(), "Invalid KNN archive")
        exact = np.divide(distances[:, 0].astype(float), distances[:, 1],
                          out=np.ones(len(knn)), where=distances[:, 1] > 0)
        good = np.flatnonzero((distances[:, 1] > 0) & (exact < .75))
        require(np.allclose(exact, ratios) and int(d["ratio_pass_count"]) == len(good),
                "Invalid Lowe ratio evidence")
        winners = {}
        for i in sorted(good, key=lambda i: (exact[i], distances[i, 0], knn[i, 0])):
            winners.setdefault(knn[i, 1], i)
        ids = np.array(sorted(winners.values()), dtype=int)
        require(np.array_equal(knn[ids, :2], m) and np.allclose(1 - exact[ids], scores)
                and np.allclose(d["ratio"], exact[ids]) and np.array_equal(d["distance"], distances[ids, 0])
                and np.array_equal(d["second_distance"], distances[ids, 1]), "Incorrect SIFT match filtering")
    else:
        stop = d["stop"]
        require(stop.shape == () and stop.dtype.kind in "iu" and 0 <= int(stop) <= 9
                and (scores >= .1 - 2e-6).all(), "Invalid LightGlue filter or stopping layer")
        for j, feat in enumerate((a, b)):
            mapping, confidence = d[f"matches{j}"], d[f"matching_scores{j}"]
            require(mapping.shape == confidence.shape == (len(feat["xy"]),)
                    and mapping.dtype.kind == "i" and np.isfinite(confidence).all()
                    and ((0 <= confidence) & (confidence <= 1)).all()
                    and (mapping >= -1).all() and (mapping < len((b, a)[j]["xy"])).all()
                    and (mapping >= 0).sum() == len(m)
                    and np.array_equal(mapping[m[:, j]], m[:, 1-j])
                    and np.allclose(confidence[m[:, j]], scores), "Invalid LightGlue assignment evidence")


def overlay(path, images, a, b, mask=None):
    left, right = images
    offset = left.shape[1]
    canvas = np.zeros((max(left.shape[0], right.shape[0]), offset + right.shape[1], 3), np.uint8)
    for im, x in zip(images, (0, offset)):
        canvas[:im.shape[0], x:x+im.shape[1]] = im
    layers = [(np.arange(len(a)), (50, 220, 80), 100)] if mask is None else [
        (np.flatnonzero(mask == flag), color, 80)
        for flag, color in ((False, (30, 30, 230)), (True, (40, 220, 40)))]
    for ids, color, limit in layers:
        for i in ids[np.linspace(0, len(ids)-1, min(limit, len(ids)), dtype=int)]:
            cv2.line(canvas, tuple(np.rint(a[i]).astype(int)), tuple(np.rint(b[i]).astype(int) + [offset, 0]),
                     color, 1, cv2.LINE_AA)
    scale = min(1, 1600 / canvas.shape[1])
    require(cv2.imwrite(str(path), cv2.resize(canvas, None, fx=scale, fy=scale)), "Overlay write failed")


def branch_counts(rows):
    counts = {branch: dict(success=0, empty=0, failure=0) for branch in FEATURE_STAGES}
    for row in rows:
        count = counts[row["branch"]]
        if row["status"] == "PASS":
            count["success"] += 1
            count["empty"] += int(row["match_count"]) == 0
        else:
            count["failure"] += 1
    return counts


def require_successful_matching(rows):
    require(bool(rows) and all(row["status"] == "PASS" and not row["error"]
                              and row["archive"] and row["archive_sha256"]
                              and str(row["match_count"]).isdigit() for row in rows),
            "Matching contains failed execution or missing correspondence evidence")


def _match_pair(run, rec, original, model, load, inputs, views, candidate, branch, pilot, mock, setup_failure):
    key = pair(candidate)
    pair_id = pid(key)
    row = dict(candidate, pair_id=pair_id, branch=branch, status="FAILED", error="", error_type="",
               failure_step="", features_a=None, features_b=None, match_count=None,
               observed_match_count=None, archive="", archive_sha256="", overlay="", overlay_sha256="",
               partial_archive="", partial_archive_sha256="", partial_overlay="", partial_overlay_sha256="",
               peak_gpu_mib=None, score_mean=None, score_median=None, matching_seconds=None)
    part = f"{branch}/{pair_id}"
    raw_path = run.path(part + ".npz")
    overlay_path = run.path(part + ".jpg") if pilot else None
    started = time.perf_counter()
    step, data = "feature_load", None
    gpu = branch == "lightglue" and not mock and setup_failure is None
    try:
        a = load(branch, key[0])
        row["features_a"] = len(a["xy"])
        b = load(branch, key[1])
        row["features_b"] = len(b["xy"])
        if setup_failure is not None:
            step = "branch_initialization"
            raise setup_failure.with_traceback(None)
        step = "match_execution"
        match_started = time.perf_counter()
        if gpu:
            original.torch.cuda.synchronize()
            original.torch.cuda.reset_peak_memory_stats()
        if branch == "sift":
            data = original.classical(a, b)
        elif mock or not (len(a["xy"]) and len(b["xy"])):
            data = empty_lightglue(a, b, mock=mock)
        else:
            data = original.learned(model, a, b)
        if gpu:
            original.torch.cuda.synchronize()
            row["peak_gpu_mib"] = original.torch.cuda.max_memory_allocated() / 2**20
        row["matching_seconds"] = time.perf_counter() - match_started
        step = "validation"
        matches = data["matches"]
        row["observed_match_count"] = len(matches)
        data.update(xy_a=a["xy"][matches[:, 0]], xy_b=b["xy"][matches[:, 1]],
                    image_id_a=np.array(key[0]), image_id_b=np.array(key[1]))
        audit_matches(data, branch, key, a, b)
        step = "archive_write"
        row["archive"], row["archive_sha256"] = save_archive(run, part + ".npz", data, "match_archive")
        if pilot:
            step = "overlay_write"
            overlay(overlay_path, [load_view(inputs, views[uid])[0] for uid in key], data["xy_a"], data["xy_b"])
            ref = run.register_output(overlay_path, "match_overlay")
            row.update(overlay=ref["path"], overlay_sha256=ref["sha256"])
        row.update(status="PASS", match_count=len(matches), seconds=row["matching_seconds"])
        if len(matches):
            row.update(score_mean=float(data["scores"].mean()), score_median=float(np.median(data["scores"])))
    except Exception as exc:
        # Preserve pair failures from execution, validation, and evidence writes while the other pairs run.
        row.update(status="FAILED", error=str(exc) or type(exc).__name__, error_type=type(exc).__name__,
                   failure_step=step, match_count=None, archive="", archive_sha256="", overlay="",
                   overlay_sha256="", score_mean=None, score_median=None)
        rec.warn(f"{branch}/{pair_id} {step}: {row['error']}")
        if data is not None and not raw_path.is_file():
            try:
                save_archive(run, part + ".npz", data, "partial_match_archive")
            except Exception as preservation_error:
                rec.warn(f"{branch}/{pair_id} partial archive write: {preservation_error}")
        for label, path in (("archive", raw_path), ("overlay", overlay_path)):
            if path is not None and path.is_file():
                try:
                    ref = run.register_output(path, "partial_match_" + label)
                    row["partial_" + label] = ref["path"]
                    row["partial_" + label + "_sha256"] = ref["sha256"]
                except Exception as preservation_error:
                    rec.warn(f"{branch}/{pair_id} partial {label} registration: {preservation_error}")
        if gpu:
            try:
                original.torch.cuda.empty_cache()
            except RuntimeError as cleanup_error:
                rec.warn(f"{branch}/{pair_id} CUDA cleanup: {cleanup_error}")
        row["seconds"] = time.perf_counter() - started
    return row


def run_matching(session, *, execution_class, pilot=True, mock=False):
    stage, inference = (PILOT if pilot else FULL), ("mock" if mock else "actual")
    parents = UPSTREAM if pilot else (*UPSTREAM, PILOT + "_verify")
    with stage_run(session, stage, script=Path(__file__), upstream=parents,
                   execution_class=execution_class, inference=inference) as (run, rec):
        inputs = Inputs(session, run)
        require(inputs.json(SUPERPOINT + "_verify", "feature_audit")["inference"] == inference,
                "Matching and SuperPoint inference mismatch")
        views, pool, recovery = candidates(inputs)
        selected = choose_pairs(pool) if pilot else pool
        run.write_rows("selected_pairs.csv", selected, "selected_pairs")
        run.write_rows("recovery_pairs.csv", recovery, "recovery_pairs", columns=list(pool[0]))
        rec.parameters.update(ratio=.75, lightglue=LIGHTGLUE if not mock else None, opencv=cv2.__version__)
        original = model = None
        setup_failures = {}
        try:
            original = load_original(session.guard.root, "level6_matching", rec)
        except (ImportError, OSError, RuntimeError) as exc:
            setup_failures = dict.fromkeys(FEATURE_STAGES, exc)
        if not mock and original is not None:
            try:
                model = initialize_lightglue(original, rec)
            except Exception as exc:
                setup_failures["lightglue"] = exc
        if not setup_failures:
            torch = None if mock else original.torch
            provenance = dict(
                inference=inference, configuration={"implementation": "empty_lightglue/mock"} if mock else vars(model.conf),
                checkpoint_sha256=None if mock else rec.parameters["weights_sha256"],
                source_revision=None if mock else rec.parameters["lightglue_revision"],
                source_sha256=sha256_file(__file__) if mock else
                rec.parameters["frozen_sources"]["scripts/run_level6_matching.py"],
                environment=inference_environment(numpy=np.__version__, opencv=cv2.__version__,
                                                  torch=torch, device=None if mock else torch.cuda.current_device()),
            )
            rec.parameters["learned_provenance"] = provenance
            if not pilot:
                approved = inputs.json(PILOT + "_verify", "matching_audit")
                check_pilot_provenance("LightGlue", provenance, approved.get("learned_provenance"))
        _, load = features(inputs)
        rows = []
        for branch in FEATURE_STAGES:
            run.makedirs(branch)
            for candidate in selected:
                rows.append(_match_pair(run, rec, original, model, load, inputs, views, candidate, branch,
                                        pilot, mock, setup_failures.get(branch)))
        run.write_rows("match_manifest.csv", rows, "match_manifest",
                       columns=list(dict.fromkeys(k for row in rows for k in row)))
        counts = branch_counts(rows)
        run.write_json("matching_summary.json", {"branches": counts}, "matching_summary")
        rec.measure("branch_counts", counts, "pairs")
        rec.measure("recovery_pairs", len(recovery), "pairs")
        rec.measure("peak_gpu_mib", max((r["peak_gpu_mib"] for r in rows if r["peak_gpu_mib"] is not None),
                                       default=None), "MiB")
        if any(count["failure"] for count in counts.values()):
            rec.mark_failed("MatchingExecutionFailure", "One or more matching executions failed", counts)
    return run.attempt, session.state.status(stage)


def verify_matching(session, *, execution_class, pilot=True):
    source = PILOT if pilot else FULL
    stage = source + "_verify"
    parents = (*UPSTREAM, source) if pilot else (*UPSTREAM, PILOT, source)
    with stage_run(session, stage, script=Path(__file__), upstream=parents,
                   execution_class=execution_class, requires_approval=pilot) as (run, rec):
        _, pool, recovery = candidates(inputs := Inputs(session, run))
        selected = choose_pairs(pool) if pilot else pool
        require(selected == inputs.rows(source, "selected_pairs") and recovery == inputs.rows(source, "recovery_pairs"),
                "Incorrect selected or recovery pairs")
        _, load = features(inputs)
        rows = unique(inputs.rows(source, "match_manifest"), lambda row: (row["branch"], pair(row)))
        prior = (unique(inputs.rows(PILOT, "match_manifest"), lambda row: (row["branch"], pair(row)))
                 if not pilot else {})
        research = inputs.json(source, "research_record")
        inference = research["inference"]
        comparisons = []
        require(set(rows) == {(branch, pair(row)) for branch in FEATURE_STAGES for row in selected},
                "Branches must cover identical pairs")
        require_successful_matching(rows.values())
        counts = branch_counts(rows.values())
        require(inputs.json(source, "matching_summary")["branches"] == counts, "Incorrect matching summary counts")
        provenance = research["parameters"].get("learned_provenance")
        require(bool(provenance) and provenance["inference"] == inference, "Missing or inconsistent LightGlue provenance")
        if not pilot:
            approved = inputs.json(PILOT, "research_record")["parameters"].get("learned_provenance")
            check_pilot_provenance("LightGlue", provenance, approved)
            require_successful_matching(prior.values())
        for candidate in selected:
            key = pair(candidate)
            for branch in FEATURE_STAGES:
                row = rows[branch, key]
                require(row["pair_id"] == pid(key) and all(row[k] == value for k, value in candidate.items()),
                        "Incorrect match manifest identity")
                if row["archive"]:
                    data = archive(pinned(inputs, source, "match_archive", row["archive"], row["archive_sha256"]))
                    a, b = (load(branch, uid) for uid in key)
                    audit_matches(data, branch, key, a, b)
                    require(int(row["match_count"]) == len(data["matches"]) and
                            (int(row["features_a"]), int(row["features_b"])) == (len(a["xy"]), len(b["xy"])),
                            "Wrong match or feature counts")
                    if branch == "lightglue" and inference == "actual" and len(a["xy"]) and len(b["xy"]):
                        require(int(data["stop"]) >= 1, "Unexpected LightGlue stopping layer")
                    if len(data["scores"]):
                        require(np.isclose(float(row["score_mean"]), data["scores"].mean()) and
                                np.isclose(float(row["score_median"]), np.median(data["scores"])),
                                "Wrong score aggregates")
                    else:
                        require(not row["score_mean"] and not row["score_median"], "Wrong empty score aggregates")
                    if pilot and row["status"] == "PASS":
                        decode(pinned(inputs, source, "match_overlay", row["overlay"], row["overlay_sha256"]),
                               cv2.IMREAD_COLOR)
                    old = prior.get((branch, key))
                    if old is not None and old["archive"]:
                        prev = archive(pinned(inputs, PILOT, "match_archive", old["archive"], old["archive_sha256"]))
                        comparisons.append(dict(branch=branch, pair_id=pid(key),
                                                exact_indices=np.array_equal(data["matches"], prev["matches"]),
                                                exact_scores=np.array_equal(data["scores"], prev["scores"])))
                require(np.isfinite(float(row["seconds"])) and float(row["seconds"]) >= 0, "Invalid match runtime")
        run.write_json("matching_audit.json", {"pairs": len(selected), "recovery_pairs": len(recovery),
                       "inference": inference, "learned_provenance": provenance,
                       "branches": counts, "pilot_comparison": comparisons}, "matching_audit")
    return run.attempt, session.state.status(stage)
