"""Aakriti Level 7.5: independent, read-only audit of saved geometry.
Run from scripts/ with the existing project venv. No model fitting or GPU.
Only a new audit summary is written under runs/.
"""
import csv
import hashlib
import itertools
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
GEOM = RUNS / "geometry-full-20261218-190218-811376"
MATCH = RUNS / "matching-full-20261218-181657-630627"
CAND = RUNS / "candidate-pairs-20261218-162353-574359"
INPUT = RUNS / "pairing-inputs-20261218-161151-801359/input_manifest.csv"
PINS = {
    "sift": "17213bb650f909c158fc49c833019c1c507f5226c5249af362e4fe459cb3fee4",
    "lightglue": "c27d893dc69bb59b71afb97bf01f7c845fe693da10d547197f445c9606e45ae1",
}
RUNNER_SHA = "cc602a5740f29582d6a57a47d1c9e932e4bf73ab362c24fe7ada2e1dbde471da"
T = 2.0

def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def js(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def index(data, key):
    result = {key(r): r for r in data}
    check(len(result) == len(data), "Duplicate manifest entry")
    return result

def pair(r):
    return r["image_id_a"], r["image_id_b"]

def pid(p):
    return hashlib.sha256("|".join(p).encode()).hexdigest()

def close(actual, expected, context):
    check(np.allclose(actual, expected, rtol=1e-7, atol=1e-10, equal_nan=True), context)

def number(r, field, expected):
    if expected is None:
        check(r[field] == "", "Unexpected " + field)
    else:
        close(float(r[field]), expected, "Mismatch: " + field)

def boolean(r, field):
    check(r[field] in ("True", "False"), "Invalid boolean " + field)
    return r[field] == "True"

def path_under(base, relative):
    p = (base / relative).resolve()
    check(p.is_relative_to(base.resolve()), "Archive outside run directory")
    return p

def graph(ids, edges):
    adj = {i: set() for i in ids}
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    unseen = set(ids)
    sizes = []
    while unseen:
        stack = [unseen.pop()]
        count = 0
        while stack:
            item = stack.pop()
            count += 1
            new = adj[item] & unseen
            unseen -= new
            stack.extend(new)
        sizes.append(count)
    return {"edges": len(edges), "components": len(sizes),
            "largest_component": max(sizes), "isolated_images": sum(not v for v in adj.values())}

def audit_model(z, source, r, dimensions):
    for field in ("matches", "xy_a", "xy_b", "scores", "image_id_a", "image_id_b"):
        check(np.array_equal(z[field], source[field]), "Original array changed: " + field)
    a, b = (z[f"xy_{side}"].astype(np.float64) for side in ("a", "b"))
    n = len(a)
    check(a.shape == b.shape == (n, 2) and np.isfinite(a).all() and np.isfinite(b).all(),
          "Invalid coordinates")
    scores = z["scores"]
    check(scores.shape == (n,) and np.isfinite(scores).all(), "Invalid scores")
    k = z["estimation_indices"]
    seen_a, seen_b, kept = set(), set(), []
    for i in np.argsort(-scores, kind="stable"):
        aa, bb = tuple(a[i]), tuple(b[i])
        if aa not in seen_a and bb not in seen_b:
            kept.append(i)
            seen_a.add(aa)
            seen_b.add(bb)
    check(np.issubdtype(k.dtype, np.integer) and np.array_equal(k, sorted(kept)),
          "Estimation index mismatch")
    mask, native, hm = (z[field] for field in
                        ("inlier_mask", "native_inlier_mask", "homography_mask"))
    for v in (mask, native, hm):
        check(v.shape == (n,) and v.dtype == np.bool_, "Invalid mask")
    residual = z["sampson_px"]
    check(residual.shape == (n,), "Residual shape mismatch")
    F, H = z["F"], z["H"]
    check(F.shape == H.shape == (3, 3), "Model shape mismatch")
    x, y = np.column_stack((a, np.ones(n))), np.column_stack((b, np.ones(n)))
    estimated = r["status"] == "ESTIMATED"
    check(r["status"] in ("ESTIMATED", "INSUFFICIENT", "NO_MODEL", "F_ESTIMATION_ERROR",
                           "INSUFFICIENT_RANSAC"), "Unknown geometry status")
    if estimated:
        check(np.isfinite(F).all(), "Invalid F")
        sv = np.linalg.svd(F, compute_uv=False)
        check(sv[1] > 0 and sv[2] / sv[1] < 1e-6 and sv[1] / sv[0] > 1e-12,
              "F rank criterion failed")
        number(r, "rank_ratio", sv[2] / sv[1])
        close(np.linalg.norm(F), 1.0, "F normalization")
        u, v = (F @ x.T).T, (F.T @ y.T).T
        denom = (u[:, 0]**2 + u[:, 1]**2) + (v[:, 0]**2 + v[:, 1]**2)
        numerator = np.einsum("ij,ij->i", y, u)**2
        recomputed = np.sqrt(np.divide(numerator, denom, out=np.full(n, np.inf),
                                       where=denom > 1e-30))
        close(residual, recomputed, "Sampson residual mismatch")
        expected = np.isfinite(recomputed) & (recomputed <= T)
        # Allow numerical rounding only for independently recomputed values exactly at threshold.
        check(not np.any((expected != mask) & ~np.isclose(recomputed, T, rtol=0, atol=1e-9)),
              "Independent Sampson classification mismatch")
        check(np.array_equal(mask, np.isfinite(residual) & (residual <= T)),
              "Saved residual/mask mismatch")
        check(np.setdiff1d(np.flatnonzero(native), k).size == 0, "Native mask outside estimation set")
    else:
        check(np.isnan(F).all() and np.isnan(residual).all() and not mask.any() and not native.any(),
              "Failed model contains F support")
    if np.isfinite(H).all():
        q = (H @ x.T).T
        valid = np.abs(q[:, 2]) > 1e-12
        error = np.full(n, np.inf)
        error[valid] = np.linalg.norm(q[valid, :2] / q[valid, 2, None] - b[valid], axis=1)
        check(not np.any(((error <= T) != hm) & ~np.isclose(error, T, rtol=0, atol=1e-9)),
              "Homography mask mismatch")
    else:
        check(np.isnan(H).all() and not hm.any(), "Invalid absent H")
    ni, nu, nh = int(mask.sum()), int(mask[k].sum()), int(hm[k].sum())
    for f, v in (("raw", n), ("unique", len(k)), ("inliers", ni), ("unique_inliers", nu),
                 ("homography_unique_inliers", nh), ("ratio", ni/n if n else 0),
                 ("unique_ratio", nu/len(k) if len(k) else 0)):
        number(r, f, v)
    v = residual[mask]
    for f, value in (("median_px", np.median(v) if ni else None),
                     ("mean_px", np.mean(v) if ni else None),
                     ("rmse_px", np.sqrt(np.mean(v*v)) if ni else None),
                     ("p95_px", np.percentile(v, 95) if ni else None)):
        number(r, f, value)
    check(boolean(r, "homography_dominant") == bool(nu and nh >= .9*nu), "H flag mismatch")
    check(float(r["seconds"]) >= 0 and np.isfinite(float(r["seconds"])), "Invalid runtime")
    check(r["acceptance"] == "NOT_ASSESSED", "Unexpected pair selection")
    for j, xy in enumerate((a, b)):
        wh = np.asarray(dimensions[j])
        q = xy[mask]
        number(r, "grid_coverage_" + str(j),
               len(np.unique(np.clip((q/wh*8).astype(int), 0, 7), axis=0))/64)
    return {"raw": n, "unique": len(k), "inliers": ni, "unique_inliers": nu,
            "model": estimated, "native_common_disagreements": int((native[k] != mask[k]).sum()),
            "homography_available": bool(np.isfinite(H).all()), "unique_residuals": residual[k][mask[k]]}

def main():
    summary = js(GEOM / "summary.json")
    check(summary["status"] == "PASS" and summary["mode"] == "full", "Incomplete run")
    check(summary["script_sha256"] == RUNNER_SHA, "Unexpected geometry runner provenance")
    check(sha(ROOT / "scripts/run_level7_geometry.py") == RUNNER_SHA, "Geometry runner changed")
    check((summary["opencv"], summary["seed"], summary["threads"], summary["confidence"],
           summary["max_iterations"]) == ("4.11.0", 42, 1, .999, 10000), "Settings mismatch")
    input_audit = js(RUNS / "geometry-inputs-20261218-185154-987453/summary.json")
    check(input_audit["status"] == "PASS", "Missing Level 7.1 checkpoint")
    audit6 = js(RUNS / "matching-inputs-20261218-181030-166443/summary.json")
    check(audit6["status"] == "PASS", "Missing matching input audit")
    for rel, digest in audit6["pinned_hashes"].items():
        check(sha(ROOT / rel) == digest, "Changed pinned input: " + rel)
    inputs = index(rows(INPUT), lambda r: r["image_id"])
    ids = set(inputs)
    candidates = index(rows(CAND / "candidate_pairs.csv"), pair)
    recovery = index(rows(CAND / "recovery_pairs.csv"), pair)
    c, rec = {frozenset(p) for p in candidates}, {frozenset(p) for p in recovery}
    all_pairs = {frozenset(p) for p in itertools.combinations(ids, 2)}
    check(len(ids) == 96 and len(candidates) == len(c) == 934 and
          len(recovery) == len(rec) == 3626 and not c & rec and c | rec == all_pairs,
          "Candidate/recovery partition changed")
    geom = index(rows(GEOM / "geometry_manifest.csv"), lambda r: (r["branch"], r["pair_id"]))
    check(set(geom) == {(b, pid(p)) for b in PINS for p in candidates}, "Geometry coverage mismatch")
    report, model_edges, support_edges = {}, {}, {}
    for branch, digest in PINS.items():
        manifest = MATCH / branch / "match_manifest.csv"
        check(sha(manifest) == digest, "Changed matching manifest: " + branch)
        source_rows = index(rows(manifest), pair)
        check(set(source_rows) == set(candidates), "Matching pair coverage mismatch")
        raw = unique = inliers = unique_inliers = h_available = h_errors = disagreement = 0
        statuses = Counter()
        low = near_zero = h_dominant = 0
        medians, ratios, residuals, times = [], [], [], []
        model_edges[branch], support_edges[branch] = set(), set()
        paths = set()
        for i, p in enumerate(candidates, 1):
            s, r = source_rows[p], geom[branch, pid(p)]
            try:
                check(s["status"] == "PASS" and s["pair_id"] == pid(p), "Invalid matching row")
                check(r["method"] == "USAC_MAGSAC" and float(r["threshold_px"]) == T,
                      "Wrong estimator or threshold")
                check(r["label"] == s["preview_id_a"] + "/" + s["preview_id_b"], "Label mismatch")
                src, dst = path_under(MATCH, s["archive"]), path_under(GEOM, r["archive"])
                check(dst not in paths, "Duplicate output path")
                paths.add(dst)
                check(sha(src) == s["archive_sha256"] == r["source_sha256"], "Source archive hash mismatch")
                check(sha(dst) == r["archive_sha256"], "Geometry archive hash mismatch")
                wh = [(int(inputs[j]["width"]), int(inputs[j]["height"])) for j in p]
                with np.load(src, allow_pickle=False) as original, np.load(dst, allow_pickle=False) as z:
                    check(tuple(str(z["image_id_"+side].item()) for side in ("a","b")) == p,
                          "Pair identity mismatch")
                    stats = audit_model(z, original, r, wh)
                check(int(s["match_count"]) == stats["raw"], "Raw match count mismatch")
            except Exception as exc:
                raise RuntimeError(f"{branch} {r['label']} {pid(p)}: {exc}") from exc
            statuses[r["status"]] += 1
            raw += stats["raw"]
            unique += stats["unique"]
            inliers += stats["inliers"]
            unique_inliers += stats["unique_inliers"]
            h_available += stats["homography_available"]
            h_errors += boolean(r, "homography_error")
            h_dominant += boolean(r, "homography_dominant")
            disagreement += stats["native_common_disagreements"]
            ratios.append(float(r["unique_ratio"]))
            times.append(float(r["seconds"]))
            if stats["model"]:
                model_edges[branch].add(p)
                low += stats["unique_inliers"] < 15
                if stats["unique_inliers"] >= 15:
                    support_edges[branch].add(p)
                if r["median_px"]:
                    m = float(r["median_px"])
                    medians.append(m)
                    near_zero += m < 1e-6
                residuals.append(stats["unique_residuals"])
            if i % 200 == 0 or i == 934:
                print(f"Audited {branch}: {i}/934", flush=True)
        pooled = np.concatenate(residuals) if residuals else np.array([])
        expected = next(v for v in summary["summary"] if v["branch"] == branch)
        for f, val in (("pairs", 934), ("estimated", statuses["ESTIMATED"]),
                       ("unique_inliers", unique_inliers), ("homography_dominant", h_dominant),
                       ("median_unique_ratio", np.median(ratios)),
                       ("median_residual_px", np.median(medians)),
                       ("seconds", sum(times))):
            close(expected[f], val, "Full summary mismatch: " + f)
        check(raw == {"sift":34608, "lightglue":717917}[branch], "Raw total changed")
        report[branch] = dict(status_counts=dict(statuses), raw_matches=raw, unique_matches=unique,
           raw_inliers=inliers, unique_inliers=unique_inliers,
           pooled_unique_inlier_median_px=float(np.median(pooled)) if len(pooled) else None,
           estimated_models_below_15_unique_inliers=low, estimated_pairs_median_below_1e_6_px=near_zero,
           homography_models=h_available, homography_errors=h_errors, homography_dominant=h_dominant,
           native_common_disagreements=disagreement, estimated_model_graph=graph(ids, model_edges[branch]),
           diagnostic_15_inlier_graph=graph(ids, support_edges[branch]))
    union = model_edges["sift"] | model_edges["lightglue"]
    both = model_edges["sift"] & model_edges["lightglue"]
    errors = sum(v["status_counts"].get("F_ESTIMATION_ERROR", 0)+v["homography_errors"] for v in report.values())
    result = dict(status="PASS" if not errors else "REVIEW_REQUIRED", archive_integrity="PASS",
        geometry_run=GEOM.relative_to(ROOT).as_posix(), candidate_pairs=934, recovery_pairs=3626,
        geometry_archives_audited=1868, matching_archives_audited=1868, images=96,
        geometry_manifest_sha256=sha(GEOM / "geometry_manifest.csv"), verifier_sha256=sha(Path(__file__)),
        branches=report, model_overlap=dict(both=len(both),
            sift_only=len(model_edges["sift"]-both), lightglue_only=len(model_edges["lightglue"]-both),
            neither=934-len(union)), union_model_graph=graph(ids, union),
        union_diagnostic_15_inlier_graph=graph(ids, support_edges["sift"] | support_edges["lightglue"]),
        mask_review="PENDING", pair_acceptance="NOT_ASSESSED", pose_verified=False,
        note="15 unique inliers is an exploratory graph-support cutoff, not a pair acceptance rule.")
    out = RUNS / ("geometry-audit-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(exist_ok=False)
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("===== LEVEL 7.5:", result["status"], "=====")
    print(json.dumps(result, indent=2, allow_nan=False))
    print("Run:", out)
    raise SystemExit(0 if result["status"] == "PASS" else 1)

if __name__ == "__main__":
    main()
