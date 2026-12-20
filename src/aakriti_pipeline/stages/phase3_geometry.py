"""Geometric verification on the verified raw correspondence archives."""
from collections import Counter
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from .common import Inputs, require
from .level3 import S_PAIR_INPUTS
from .phase3_features import archive, decode, load_view, pinned, save_archive, unique
from .phase3_matching import (BASE, FULL as MATCH, PILOT as MATCH_PILOT, UPSTREAM, FEATURE_STAGES,
                              pair, pid, overlay, require_successful_matching)
from .phase3_original import load_original, stage_run
from ..fileio import read_csv

PILOT = "l07_geometry_pilot"
FULL = "l07_geometry"
PARENTS = (*UPSTREAM, MATCH, MATCH + "_verify", MATCH_PILOT)
PILOT_SETTINGS = tuple(product(("FM_RANSAC", "USAC_MAGSAC"), (1., 1.5, 2., 3.)))
FULL_SETTINGS = (("USAC_MAGSAC", 2.),)
GEOMETRY_KEYS = BASE | {"F", "H", "estimation_indices", "native_inlier_mask", "inlier_mask",
                       "sampson_px", "homography_mask"}


def geometry_selection(inputs, diagnostic_path=None):
    for stage in (MATCH_PILOT, MATCH):
        require_successful_matching(inputs.rows(stage, "match_manifest"))
    full = inputs.rows(MATCH, "selected_pairs")
    by_key = unique(full, pair)
    if diagnostic_path is None:
        return by_key
    selected = unique(inputs.rows(MATCH_PILOT, "selected_pairs"), pair)
    diagnostic = unique(read_csv(diagnostic_path), pair)
    cfg = inputs.session.config
    require(len(diagnostic) == 1 and all(key in by_key and row["object"] == cfg.object_id
            and row["session"] == cfg.session_id and row["reason"].strip()
            for key, row in diagnostic.items()), "Specify one documented diagnostic candidate pair for this session")
    for key in diagnostic:
        selected[key] = by_key[key]
    return selected


def matching_data(inputs, row):
    return archive(pinned(inputs, MATCH, "match_archive", row["archive"], row["archive_sha256"]))


def _estimate(algorithm, data, method, threshold, views):
    a, b = (data["xy_" + side].astype(float) for side in "ab")
    matrices, stats = algorithm.fit(a, b, data["scores"], method, threshold)
    for j, (xy, view) in enumerate(zip((a, b), views)):
        points = xy[matrices["inlier_mask"]]
        wh = [int(view["width"]), int(view["height"])]
        stats[f"grid_coverage_{j}"] = len(np.unique(np.clip((points / wh * 8).astype(int), 0, 7), axis=0)) / 64
    return {**{k: data[k] for k in BASE}, **matrices}, stats


def run_geometry(session, *, execution_class, diagnostic_manifest=None):
    pilot = diagnostic_manifest is not None
    stage, settings = (PILOT, PILOT_SETTINGS) if pilot else (FULL, FULL_SETTINGS)
    parents = PARENTS if pilot else (*PARENTS, PILOT + "_verify")
    parameters = dict(configurations=settings, seed=42, threads=1, confidence=.999, max_iterations=10000,
                      units="working-image pixels", opencv=cv2.__version__)
    with stage_run(session, stage, script=Path(__file__), upstream=parents, parameters=parameters,
                   execution_class=execution_class, external_inputs=[diagnostic_manifest] if pilot else ()) as (run, rec):
        inputs = Inputs(session, run)
        diag_path = session.guard.resolve(diagnostic_manifest) if pilot else None
        selected = geometry_selection(inputs, diag_path)
        if pilot:
            run.write_rows("diagnostic_pair.csv", read_csv(diag_path), "diagnostic_pair")
        run.write_rows("selected_pairs.csv", list(selected.values()), "selected_pairs")
        matches = unique(inputs.rows(MATCH, "match_manifest"), lambda row: (row["branch"], pair(row)))
        views = unique(inputs.rows(S_PAIR_INPUTS, "input_manifest"), lambda row: row["image_id"])
        original = load_original(session.guard.root, "level7_geometry", rec)
        old_threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
        rows = []
        try:
            for branch in FEATURE_STAGES:
                for method, threshold in settings:
                    run.makedirs(f"{branch}/{method}-{threshold:g}")
                for key, candidate in selected.items():
                    match = matches[branch, key]
                    data = matching_data(inputs, match) if match["archive"] else None
                    endpoints = [views[uid] for uid in key]
                    for method, threshold in settings:
                        part = f"{branch}/{method}-{threshold:g}/{pid(key)}"
                        row = dict(branch=branch, pair_id=pid(key), image_id_a=key[0], image_id_b=key[1],
                                   label="/".join(candidate[f"preview_id_{side}"] for side in "ab"),
                                   method=method, threshold_px=threshold, archive="", archive_sha256="",
                                   source_sha256=match["archive_sha256"], error="")
                        if data is None:
                            row.update(status="MATCH_FAILED", error=match["error"], acceptance="NOT_ASSESSED")
                        else:
                            arrays, stats = _estimate(original, data, method, threshold, endpoints)
                            row.update(stats)
                            row["archive"], row["archive_sha256"] = save_archive(
                                run, part + ".npz", arrays, "geometry_archive")
                            if pilot:
                                dest = run.path(part + ".jpg")
                                overlay(dest, [load_view(inputs, v)[0] for v in endpoints],
                                        arrays["xy_a"], arrays["xy_b"], arrays["inlier_mask"])
                                overlay_ref = run.register_output(dest, "geometry_overlay")
                                row.update(overlay=overlay_ref["path"], overlay_sha256=overlay_ref["sha256"])
                        rows.append(row)
        finally:
            cv2.setNumThreads(old_threads)
        run.write_rows("geometry_manifest.csv", rows, "geometry_manifest",
                       columns=list(dict.fromkeys(k for row in rows for k in row)))
        rec.measure("estimation_statuses", dict(Counter(r["status"] for r in rows)), "branch-pair-configurations")
        rec.measure("homography_errors", sum(r.get("homography_error", False) for r in rows), "pairs")
        rec.limit("Model estimation and degeneracy diagnostics do not assess pair acceptance.")
    return run.attempt, session.state.status(stage)


def audit_geometry(data, match, row, threshold, dimensions=None):
    require(set(data) == GEOMETRY_KEYS and all(np.array_equal(match[k], data[k]) for k in BASE),
            "Geometry correspondence evidence differs from matching")
    a, b, scores = data["xy_a"].astype(float), data["xy_b"].astype(float), data["scores"]
    keep, seen_a, seen_b = [], set(), set()
    for i in np.argsort(-scores, kind="stable"):
        u, v = tuple(a[i]), tuple(b[i])
        if u not in seen_a and v not in seen_b:
            seen_a.add(u)
            seen_b.add(v)
            keep.append(i)
    k = data["estimation_indices"]
    require(k.dtype.kind in "iu" and np.array_equal(k, sorted(keep)), "Wrong estimation subset")
    native, common, homography = (data[field] for field in ("native_inlier_mask", "inlier_mask", "homography_mask"))
    n = len(a)
    require(all(mask.dtype == np.bool_ and mask.shape == (n,) for mask in (native, common, homography))
            and set(np.flatnonzero(native)) <= set(k), "Wrong geometry mask support")
    f, h, residuals = data["F"], data["H"], data["sampson_px"]
    require(f.shape == h.shape == (3, 3) and residuals.shape == (n,), "Wrong geometry dimensions")
    require(row["status"] in {"ESTIMATED", "INSUFFICIENT", "NO_MODEL", "F_ESTIMATION_ERROR",
                              "INSUFFICIENT_RANSAC"}, "Unknown geometry status")
    x, y = np.c_[a, np.ones(n)], np.c_[b, np.ones(n)]
    if row["status"] == "ESTIMATED":
        sv = np.linalg.svd(f, compute_uv=False)
        require(np.isclose(np.linalg.norm(f), 1.) and sv[1] > 0 and sv[2]/sv[1] < 1e-6
                and sv[1]/sv[0] > 1e-12, "Invalid normalized F")
        require(np.isclose(float(row["rank_ratio"]), sv[2]/sv[1]), "Wrong rank ratio")
        fx, fty = (f @ x.T).T, (f.T @ y.T).T
        denom = (fx[:, :2]**2 + fty[:, :2]**2).sum(axis=1)
        residual = np.sqrt(np.divide(np.einsum("ij,ij->i", y, fx)**2, denom,
                                     out=np.full(n, np.inf), where=denom > 1e-30))
        require(np.allclose(residuals, residual) and np.array_equal(common, np.isfinite(residuals)
                                                                   & (residuals <= threshold)),
                "Invalid Sampson residuals or recomputed inliers")
    else:
        require(np.isnan(f).all() and np.isnan(residuals).all() and not common.any() and not native.any(),
                "Unexpected F support after unsuccessful estimation")
    if np.isfinite(h).all():
        projected = x @ h.T
        valid = np.abs(projected[:, 2]) > 1e-12
        errors = np.full(n, np.inf)
        errors[valid] = np.linalg.norm(projected[valid, :2] / projected[valid, 2, None] - b[valid], axis=1)
        require(not np.any((homography != (errors <= threshold))
                           & ~np.isclose(errors, threshold, rtol=0, atol=1e-9)), "Wrong homography inliers")
    else:
        require(np.isnan(h).all() and not homography.any(), "Invalid unsuccessful homography")
    expected = dict(raw=n, unique=len(k), inliers=int(common.sum()), unique_inliers=int(common[k].sum()),
                    homography_unique_inliers=int(homography[k].sum()))
    require(all(int(row[key]) == value for key, value in expected.items()), "Geometry counts differ")
    counts = common[k].sum(), homography[k].sum()
    require(str(row["homography_dominant"]) == str(bool(counts[0] and counts[1] >= .9 * counts[0])),
            "Incorrect homography dominance flag")
    require(row["acceptance"] == "NOT_ASSESSED" and np.isfinite(float(row["seconds"]))
            and float(row["seconds"]) >= 0, "Invalid runtime or acceptance")
    v = residuals[common]
    diagnostics = {
        "ratio": len(v)/n if n else 0.,
        "unique_ratio": counts[0]/len(k) if len(k) else 0.,
        "median_px": np.median(v) if len(v) else None,
        "mean_px": v.mean() if len(v) else None,
        "rmse_px": np.sqrt(np.mean(v*v)) if len(v) else None,
        "p95_px": np.percentile(v, 95) if len(v) else None,
    }
    if dimensions is not None:
        for index, (xy, wh) in enumerate(zip((a, b), dimensions)):
            occupied = np.unique(np.clip((xy[common] / wh * 8).astype(int), 0, 7), axis=0)
            diagnostics[f"grid_coverage_{index}"] = len(occupied) / 64
    for field, value in diagnostics.items():
        require(row[field] in ("", None) if value is None else np.isclose(float(row[field]), value),
                f"Wrong geometry statistic: {field}")


def verify_geometry(session, *, execution_class, pilot=True):
    source, configurations = (PILOT, PILOT_SETTINGS) if pilot else (FULL, FULL_SETTINGS)
    stage = source + "_verify"
    with stage_run(session, stage, script=Path(__file__), upstream=(*PARENTS, source),
                   execution_class=execution_class, requires_approval=pilot) as (run, rec):
        inputs = Inputs(session, run)
        selected = geometry_selection(inputs, inputs.path(source, "diagnostic_pair") if pilot else None)
        views = unique(inputs.rows(S_PAIR_INPUTS, "input_manifest"), lambda row: row["image_id"])
        require(list(selected.values()) == inputs.rows(source, "selected_pairs"), "Wrong geometry selection")
        matches = unique(inputs.rows(MATCH, "match_manifest"), lambda r: (r["branch"], pair(r)))
        rows = unique(inputs.rows(source, "geometry_manifest"),
                      lambda r: (r["branch"], pair(r), r["method"], float(r["threshold_px"])))
        require(set(rows) == {(branch, key, method, t) for branch in FEATURE_STAGES for key in selected
                             for method, t in configurations}, "Incomplete geometry coverage")
        for (branch, key, _, threshold), row in rows.items():
            m = matches[branch, key]
            require(row["pair_id"] == pid(key) and row["source_sha256"] == m["archive_sha256"],
                    "Geometry provenance differs")
            if not m["archive"]:
                require(row["status"] == "MATCH_FAILED" and not row["archive"], "Missing match not preserved")
                continue
            data = archive(pinned(inputs, source, "geometry_archive", row["archive"], row["archive_sha256"]))
            dimensions = [[int(views[uid]["width"]), int(views[uid]["height"])] for uid in key]
            audit_geometry(data, matching_data(inputs, m), row, threshold, dimensions)
            if pilot:
                decode(pinned(inputs, source, "geometry_overlay", row["overlay"], row["overlay_sha256"]),
                       cv2.IMREAD_COLOR)
        run.write_json("geometry_audit.json", {"configurations": configurations, "pairs": len(selected),
                       "branch_config_records": len(rows)}, "geometry_audit")
    return run.attempt, session.state.status(stage)
