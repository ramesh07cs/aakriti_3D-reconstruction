"""Audit the existing Level 4 result without re-extracting features."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from verify_level2_checkpoint import check, child, sha

ROOT = Path(__file__).resolve().parents[1]
INPUT = "runs/pairing-inputs-20261218-161151-801359/input_manifest.csv"
INPUT_SHA = "d14ed10555199daf32aea96e2eebf64a804aee3e05cd24506ee34c9a359b2204"
MANIFEST_SHA = "ca579d365fdcf5bcfc4f421bd42fe2d132f29124e4eefdc5e4b5604c8d4099f5"
PARAM_SHA = "10e6543f6c4aced713190177992740ff9f6dc68b06185bc48256fc15042a8ad1"
RINGS = {"bottom": 35, "mid": 33, "top": 28}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def decode(path, flags):
    result = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flags)
    check(result is not None, f"Cannot decode {path}")
    return result


def audit_arrays(data, mask, cap, radius, grid):
    xy = data["xy"]
    n = len(xy)
    check(0 < n <= cap and xy.shape == (n, 2), "Invalid feature count/shape")
    d = data["descriptors"]
    check(d.shape == (n, 128) and d.dtype == np.float32,
          "Invalid SIFT descriptors")
    check(np.isfinite(d).all() and np.all(d >= 0) and
          np.all(np.linalg.norm(d, axis=1) > 0), "Invalid descriptor values")
    for key in ("size", "angle", "response", "octave", "class_id",
                "boundary_distance_px", "boundary_risk"):
        a = data[key]
        check(a.shape == (n,) and np.isfinite(a).all(), f"Invalid {key}")
    check(np.isfinite(xy).all() and np.all(data["size"] > 0), "Invalid keypoints")
    h, w = mask.shape
    check(np.array_equal(data["image_size_wh"], [w, h]), "Wrong working dimensions")
    check(np.all((xy[:, 0] >= 0) & (xy[:, 0] < w) &
                 (xy[:, 1] >= 0) & (xy[:, 1] < h)), "Coordinates outside image")
    x, y = np.floor(xy + 0.5).astype(np.int32).T
    check(np.all(x < w) and np.all(y < h), "Rounded coordinate outside image")
    check(np.all(mask[y, x] == 255), "Keypoint outside foreground")
    dist = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2,
                                 cv2.DIST_MASK_PRECISE)[1:-1, 1:-1][y, x]
    check(np.allclose(dist, data["boundary_distance_px"], atol=1e-4),
          "Boundary distances differ")
    risk = data["boundary_distance_px"] <= radius * data["size"] + 1
    check(np.array_equal(risk, data["boundary_risk"]), "Boundary flags differ")
    x_edges = np.linspace(0, w, grid + 1, dtype=int)
    y_edges = np.linspace(0, h, grid + 1, dtype=int)

    eligible = 0
    occupied = 0

    for r in range(grid):
        for c in range(grid):
            x1, x2 = x_edges[c:c + 2]
            y1, y2 = y_edges[r:r + 2]

            region = mask[y1:y2, x1:x2]

            if not np.any(region):
                continue

            eligible += 1

            inside = (
                (x >= x1)
                & (x < x2)
                & (y >= y1)
                & (y < y2)
            )

            if np.any(inside):
                occupied += 1

    check(eligible > 0 and occupied <= eligible,
          "Grid inconsistency")

    return n, int(risk.sum()), occupied / eligible


def main():
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    candidates = []
    for run in (ROOT / "runs").glob("sift-features-*"):
        m, p = run / "feature_manifest.csv", run / "parameters.json"
        if m.is_file() and p.is_file() and sha(m) == MANIFEST_SHA and sha(p) == PARAM_SHA:
            candidates.append(run.resolve())
    check(len(candidates) == 1, f"Expected exactly one matching SIFT run, found {len(candidates)}")
    run = candidates[0]
    p = load_json(child(run, "parameters.json"))
    s = load_json(child(run, "summary.json"))
    check(s["status"] == "PASS" and s["images_expected"] == s["images_passed"] == 96
          and s["images_failed"] == 0, "Run summary not PASS")
    check(s["feature_manifest_sha256"] == MANIFEST_SHA and s["parameters_sha256"] == PARAM_SHA,
          "Summary provenance differs")
    check(s["mask_review"] == "PENDING" and s["geometric_verification"] == "NOT_RUN",
          "Unexpected review/geometry state")
    check(p["input_manifest"] == INPUT and p["input_manifest_sha256"] == INPUT_SHA,
          "Parameters point to different inputs")
    source = child(ROOT, "scripts/run_sift_features.py")
    check(sha(source) == p["script_sha256"], "Local extractor differs from recorded run source")
    check(p["opencv"] == cv2.__version__ == "4.11.0", "OpenCV version differs from run")
    cap = int(p["max_features"])
    weak = int(p["weak_threshold"])

    # Constants from the hash-verified extraction source.
    radius = 5.3
    grid = 8
    check((cap, weak, radius, grid) == (4096, 100, 5.3, 8), "Unexpected extraction settings")
    inp = child(ROOT, INPUT)
    check(sha(inp) == INPUT_SHA, "Input manifest digest mismatch")
    original = rows(inp)
    features = rows(child(run, "feature_manifest.csv"))
    by_id = {r["image_id"]: r for r in original}
    check(len(original) == len(by_id) == len(features) == len({r["image_id"] for r in features}) == 96
          and set(by_id) == {r["image_id"] for r in features}, "Image ID mismatch")
    check(Counter(r["ring"] for r in original) == RINGS and
          sum(bool(r["review_flags"]) for r in original) == 46, "Unexpected inputs/review flags")
    counts, risks, coverage = [], [], []
    used_files = set()
    for i, f in enumerate(features, 1):
        v = by_id[f["image_id"]]
        view = v["preview_id"]
        check(f["status"] == "PASS" and f["preview_id"] == view and f["ring"] == v["ring"],
              f"{view}: bad feature record")
        check(f["mask_review_flags"] == v["review_flags"],
              f"{view}: mask review flags differ")
        image, mp = child(ROOT, v["png_path"]), child(ROOT, v["mask_path"])
        check(sha(image) == v["sha256"] and sha(mp) == v["mask_sha256"], f"{view}: input changed")
        mask = decode(mp, cv2.IMREAD_UNCHANGED)
        im = decode(image, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        check(mask.shape == im.shape[:2] == (int(v["height"]), int(v["width"])) and
              mask.dtype == np.uint8 and np.all((mask == 0) | (mask == 255)) and
              np.any(mask == 255) and np.any(mask == 0), f"{view}: invalid image/mask")
        feature = child(run, f["feature_file"])
        check(feature not in used_files and sha(feature) == f["feature_sha256"],
              f"{view}: duplicated or altered NPZ")
        used_files.add(feature)
        with np.load(feature, allow_pickle=False) as data:
            n, risk, cov = audit_arrays(data, mask, cap, radius, grid)
        check(n == int(f["retained"]) and risk == int(f["boundary_risk_count"]) and
              np.isclose(cov, float(f["grid_coverage"]), atol=1e-6), f"{view}: statistics differ")
        overlays = [run / "overlays" / (view + ext) for ext in (".jpg", ".png", ".jpeg")]
        overlays = [o for o in overlays if o.is_file()]
        check(len(overlays) == 1, f"{view}: missing or ambiguous overlay")
        decode(overlays[0], cv2.IMREAD_COLOR)  # readability, NOT human approval
        counts.append(n)
        risks.append(risk)
        coverage.append(cov)
        if i % 12 == 0:
            print(f"Audited {i}/96", flush=True)

    total = sum(counts)
    mm = [min(counts), float(np.median(counts)), max(counts)]
    risk_percent = 100 * sum(risks) / total
    cov = float(np.median(coverage))
    check(total == 371946 and mm == [2034, 4096, 4096] and min(counts) >= weak,
          "Reported feature aggregate differs")
    check(abs(risk_percent - 8.18) <= 0.00501 and np.isclose(cov, 0.9480431848852902),
          "Reported coverage/risk differs")
    check(s.get("total_keypoints", s.get("keypoints_total")) == total and
          s.get("keypoints_min_median_max", s.get("count_min_median_max")) == mm and
          not s["weak_views"] and not s["zero_feature_views"], "Local summary differs")
    summary_risk = s.get("boundary_risk_percent")
    if summary_risk is None:
        summary_risk = 100 * s["boundary_risk_fraction"]
    check(abs(summary_risk-risk_percent) <= 0.00501 and
          np.isclose(s["median_grid_coverage"], cov), "Local summary diagnostics differ")
    check(s.get("automatic_exclusions", s.get("automatic_image_exclusions")) == 0,
          "Unexpected exclusions")
    report = f"""# Level 4 — local checkpoint

Technical output integrity: PASS
Run: `{run.relative_to(ROOT).as_posix()}`
Images/NPZ/decodable overlays audited: 96 / 96 / 96
Keypoints: {total}; min/median/max: {mm}
Boundary risk: {risk_percent:.6f}%
Median grid coverage: {cov:.9f}
Input SHA-256: `{INPUT_SHA}`
Feature manifest SHA-256: `{MANIFEST_SHA}`
Parameters SHA-256: `{PARAM_SHA}`
Extractor SHA-256: `{sha(source)}`
Mask review: PENDING
Overlay visual approval: NOT VERIFIED
Geometric verification: NOT_RUN

Recorded parameters:
```json
{json.dumps(p, indent=2)}
```

This verifies saved extraction integrity, not cross-view matching or 3D quality.
"""
    out = ROOT / "docs" / "LEVEL_4_RUN.md"
    if out.exists():
        check(out.read_text(encoding="utf-8") == report, "Existing checkpoint differs; preserve it")
    else:
        with out.open("x", encoding="utf-8") as f:
            f.write(report)
    print("\n===== LEVEL 4 CHECKPOINT: PASS =====")
    print(report)


if __name__ == "__main__":
    main()
