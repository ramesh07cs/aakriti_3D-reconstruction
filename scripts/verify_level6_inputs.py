"""Level 6.1: read-only audit of pinned inputs and local matcher compatibility."""
from __future__ import annotations

import csv
import hashlib
import inspect
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime
from importlib.metadata import distribution
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch
from lightglue import LightGlue

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "runs/pairing-inputs-20261218-161151-801359/input_manifest.csv"
PAIRS = ROOT / "runs/candidate-pairs-20261218-162353-574359"
SIFT = ROOT / "runs/sift-features-20261218-170559-065929"
SP = ROOT / "runs/superpoint-features-20261218-173738-896445"
REVISION = "5a650c444718caffc2669dc0094cde908f42dd73"
WEIGHTS_SHA = "6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a"
PINS = {
    INPUT: "d14ed10555199daf32aea96e2eebf64a804aee3e05cd24506ee34c9a359b2204",
    PAIRS / "candidate_pairs.csv": "fd540e10a0a7dd83765f8588e4f4cf6765f9995b5ac59bbc8f4c5131c4edb2ee",
    PAIRS / "recovery_pairs.csv": "589044c5828b9b406262cf762669c1bb5976aaaa1d1363dce8e85bf1b440c0f1",
    SIFT / "feature_manifest.csv": "ca579d365fdcf5bcfc4f421bd42fe2d132f29124e4eefdc5e4b5604c8d4099f5",
    SIFT / "parameters.json": "10e6543f6c4aced713190177992740ff9f6dc68b06185bc48256fc15042a8ad1",
    SP / "feature_manifest.csv": "6b16a04324d67989adda75c18008157daac0167125b0da0f64e73d056a6db037",
    SP / "parameters.json": "5ab9e99e18a1073047190c9cc2feee04f8417579381d8eec1af14e29db1d0533",
}
EXPECTED_RINGS = {"bottom": 35, "mid": 33, "top": 28}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified_file(path, expected, parent=ROOT):
    path = path.resolve()
    require(path.is_relative_to(parent.resolve()), f"Path outside expected root: {path}")
    require(path.is_file(), f"Missing file: {path}")
    require(sha(path) == expected.lower(), f"Hash mismatch: {path}")
    return path


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def image_map(records):
    result = {r["image_id"]: r for r in records}
    require(len(records) == len(result) == 96, "Missing/duplicate image IDs")
    require(len({r["preview_id"] for r in records}) == 96, "Duplicate preview IDs")
    return result


def audit_pairs(records, images, selected):
    expected_count = 934 if selected else 3626
    keys = set()
    for r in records:
        a, b = r["image_id_a"], r["image_id_b"]
        require(a < b and a in images and b in images, f"Invalid pair {a}, {b}")
        require((a, b) not in keys, f"Duplicate pair {a}, {b}")
        keys.add((a, b))
        for side, uid in (("a", a), ("b", b)):
            for key in ("preview_id", "ring"):
                require(r[f"{key}_{side}"] == images[uid][key], f"Pair metadata mismatch {uid}")
        require(r["ring_pair"] == "-".join(sorted([images[a]["ring"], images[b]["ring"]])),
                f"Bad ring pair {a}, {b}")
        require(r["selected"] == str(selected) and r["geometry_verified"] == "False",
                f"Unexpected pair selection or geometry state {a}, {b}")
        score = float(r["combined_similarity"])
        require(math.isfinite(score) and 0 <= score <= 1, "Invalid pair similarity")
    require(len(records) == len(keys) == expected_count, "Unexpected pair count")
    return keys


def audit_archive(path, original, record, dimension):
    w, h = int(original["width"]), int(original["height"])
    with np.load(path, allow_pickle=False) as data:
        expected = {"xy", "descriptors", "boundary_distance_px", "boundary_risk", "image_size_wh"}
        expected |= ({"size", "angle", "response", "octave", "class_id"} if dimension == 128
                     else {"keypoint_scores"})
        require(set(data.files) == expected, f"NPZ schema mismatch: {path}")
        xy, desc, size = data["xy"], data["descriptors"], data["image_size_wh"]
        n = len(xy)
        require(n == int(record["retained"]) and 0 < n <= 4096, f"Count mismatch: {path}")
        require(xy.shape == (n, 2) and desc.shape == (n, dimension), f"Orientation mismatch: {path}")
        require(xy.dtype == desc.dtype == np.float32, f"Invalid dtype: {path}")
        require(np.isfinite(xy).all() and np.isfinite(desc).all(), f"Nonfinite features: {path}")
        require(size.shape == (2,) and size.dtype == np.int32 and size.tolist() == [w, h],
                f"Wrong working-image dimensions: {path}")
        rounded = np.floor(xy + 0.5)
        require(np.all(xy >= 0) and np.all(xy < [w, h]) and np.all(rounded < [w, h]),
                f"Coordinates outside image: {path}")
        for key in expected - {"xy", "descriptors", "image_size_wh"}:
            ar = data[key]
            require(ar.shape == (n,) and np.isfinite(ar).all(), f"Invalid {key}: {path}")
        require(data["boundary_risk"].dtype == np.bool_ and np.all(data["boundary_distance_px"] >= 0),
                f"Invalid boundary metadata: {path}")
        norms = np.linalg.norm(desc, axis=1)
        if dimension == 128:
            require(np.all(desc >= 0) and np.all(norms > 0), f"Invalid SIFT descriptors: {path}")
        else:
            scores = data["keypoint_scores"]
            require(scores.dtype == np.float32 and np.all((scores >= 0) & (scores <= 1)),
                    f"Invalid SuperPoint scores: {path}")
            require(np.allclose(norms, 1.0, atol=1e-3), f"SuperPoint descriptor norms: {path}")
    return n


def smoke_test(sift_paths, sp_paths, candidate, report):
    a, b = candidate["image_id_a"], candidate["image_id_b"]
    # First 128 original rows only: adapter/API smoke check, not a matching experiment.
    with np.load(sift_paths[a], allow_pickle=False) as x, np.load(sift_paths[b], allow_pickle=False) as y:
        d0, d1 = x["descriptors"][:128], y["descriptors"][:128]
        knn = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False).knnMatch(d0, d1, k=2)
        require(len(knn) == len(d0) and all(len(m) == 2 for m in knn), "BFMatcher API failed")
        require(all(math.isfinite(m.distance) and m.distance >= 0
                    and 0 <= m.queryIdx < len(d0) and 0 <= m.trainIdx < len(d1)
                    for group in knn for m in group), "Invalid BFMatcher output")

    weights = Path(torch.hub.get_dir()) / "checkpoints/superpoint_lightglue_v0-1_arxiv.pth"
    require(weights.is_file(), f"Cached LightGlue weights missing: {weights}; do not reinstall automatically")
    require(sha(weights) == WEIGHTS_SHA, "LightGlue weight hash does not match docs/ENVIRONMENT.md")
    # Prevent silent weight downloads if the installed version requests another cache filename.
    original_loader = torch.hub.load_state_dict_from_url

    def cached_only(url, *args, **kwargs):
        from urllib.parse import urlparse
        name = kwargs.get("file_name") or Path(urlparse(url).path).name
        folder = Path(kwargs.get("model_dir") or (Path(torch.hub.get_dir()) / "checkpoints"))
        actual = (folder / name).resolve()
        require(actual == weights.resolve() and actual.is_file(), f"Unexpected LightGlue weight request: {actual}")
        return original_loader(url, *args, **kwargs)

    torch.hub.load_state_dict_from_url = cached_only
    try:
        model = LightGlue(features="superpoint").eval().cuda()
    finally:
        torch.hub.load_state_dict_from_url = original_loader

    def tensors(path):
        with np.load(path, allow_pickle=False) as f:
            return {
                "keypoints": torch.from_numpy(f["xy"][:128]).unsqueeze(0).cuda(),
                "descriptors": torch.from_numpy(f["descriptors"][:128]).unsqueeze(0).cuda(),
                "image_size": torch.from_numpy(f["image_size_wh"].astype(np.float32)).unsqueeze(0).cuda(),
                "keypoint_scores": torch.from_numpy(f["keypoint_scores"][:128]).unsqueeze(0).cuda(),
            }

    data = {"image0": tensors(sp_paths[a]), "image1": tensors(sp_paths[b])}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model(data)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    require("matches" in output and "scores" in output, "Unexpected LightGlue output keys")
    matches = output["matches"][0].detach().cpu().numpy()
    scores = output["scores"][0].detach().cpu().numpy()
    require(matches.ndim == 2 and matches.shape[1] == 2 and scores.shape == (len(matches),),
            "Unexpected LightGlue correspondence shapes")
    require(np.issubdtype(matches.dtype, np.integer), "Noninteger LightGlue indices")
    require(np.all(matches >= 0) and np.all(matches < 128), "LightGlue match out of bounds")
    require(all(len(np.unique(matches[:, i])) == len(matches) for i in (0, 1)),
            "LightGlue correspondence indices not one-to-one")
    require(np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1)),
            "Invalid LightGlue match scores")
    report["api_smoke_test"] = {
        "pair": [candidate["preview_id_a"], candidate["preview_id_b"]],
        "features_per_image": 128, "purpose": "compatibility only; not pilot results",
        "bf_knn_queries": len(knn), "lightglue_output_keys": sorted(output),
        "lightglue_match_shape": list(matches.shape), "lightglue_score_shape": list(scores.shape),
        "lightglue_seconds": elapsed, "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "weights_sha256": WEIGHTS_SHA,
        "model_config": vars(model.conf),
    }
    print("BFMatcher and CUDA LightGlue adapters: PASS")


def main():
    print("===== LEVEL 6.1 INPUT AND COMPATIBILITY AUDIT =====", flush=True)
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    require(sys.version_info[:3] == (3, 11, 7), "Python version differs from pinned environment")
    require(cv2.__version__ == "4.11.0" and np.__version__ == "1.26.4", "OpenCV/NumPy mismatch")
    require(torch.__version__ == "2.9.1+cu126" and torch.version.cuda == "12.6", "PyTorch/CUDA mismatch")
    require(torch.cuda.is_available(), "CUDA unavailable")
    require("RTX 4050" in torch.cuda.get_device_name(0), "Unexpected GPU")
    revision = json.loads(distribution("lightglue").read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
    require(revision == REVISION, f"Unexpected LightGlue revision: {revision}")
    report = {
        "status": "PENDING", "python": sys.version.split()[0], "opencv": cv2.__version__,
        "numpy": np.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "gpu_memory_mib": torch.cuda.get_device_properties(0).total_memory / 2**20,
        "lightglue_revision": revision, "lightglue_source": str(inspect.getfile(LightGlue)),
        "lightglue_constructor": str(inspect.signature(LightGlue)), "lightglue_forward": str(inspect.signature(LightGlue.forward)),
        "warnings": [],
    }
    print("Local environment: PASS", flush=True)
    for path, expected in PINS.items():
        verified_file(path, expected)
    report["pinned_hashes"] = {p.relative_to(ROOT).as_posix(): h for p, h in PINS.items()}
    images = image_map(rows(INPUT))
    require(Counter(r["ring"] for r in images.values()) == EXPECTED_RINGS, "Ring counts mismatch")
    require({r["session_id"] for r in images.values()} == {"Buddha-S01"}, "Session mismatch")
    candidates = rows(PAIRS / "candidate_pairs.csv")
    recovery = rows(PAIRS / "recovery_pairs.csv")
    c, r = audit_pairs(candidates, images, True), audit_pairs(recovery, images, False)
    require(not c & r and c | r == set(combinations(sorted(images), 2)), "Pair partition mismatch")
    require({uid for pair in c for uid in pair} == set(images), "Candidate image coverage mismatch")
    print("Candidate/recovery partition: 934 / 3626 — PASS", flush=True)
    paths_by_branch = {}
    totals = {}
    for branch, run, dimension, field, parent in (
        ("sift", SIFT, 128, "feature_file", SIFT),
        ("superpoint", SP, 256, "feature_path", ROOT),
    ):
        params = read_json(run / "parameters.json")
        require(params["input_manifest_sha256"] == PINS[INPUT], f"{branch}: different input manifest")
        if branch == "sift":
            require((ROOT / params["input_manifest"]).resolve() == INPUT.resolve(), "SIFT input path mismatch")
        source = ROOT / "scripts" / ("run_sift_features.py" if branch == "sift" else "run_superpoint_features.py")
        observed = sha(source)
        report[branch + "_extractor"] = {"recorded_sha256": params["script_sha256"], "current_sha256": observed}
        if observed != params["script_sha256"]:
            message = f"{branch} current extractor differs from historical run; saved archive hashes remain authoritative"
            report["warnings"].append(message)
            print("WARNING:", message, flush=True)
        records = image_map(rows(run / "feature_manifest.csv"))
        require(records.keys() == images.keys(), f"{branch}: mismatched images")
        paths = {}
        total = 0
        for i, (uid, original) in enumerate(sorted(images.items()), 1):
            record = records[uid]
            require(record["status"] == "PASS", f"{branch}: failed feature record {uid}")
            require(all(record[k] == original[k] for k in ("preview_id", "ring")), f"{branch}: identity mismatch {uid}")
            if branch == "superpoint":
                require(all(record[k] == original[k] for k in ("png_path", "mask_path", "sha256", "mask_sha256", "width", "height")),
                        f"SuperPoint provenance mismatch {uid}")
            else:
                require(record["mask_review_flags"] == original["review_flags"], f"SIFT mask flag mismatch {uid}")
                verified_file(ROOT / original["png_path"], original["sha256"])
                verified_file(ROOT / original["mask_path"], original["mask_sha256"])
            path = verified_file(parent / record[field], record["feature_sha256"], run / "features")
            require(path not in paths.values(), f"Duplicate archive {path}")
            paths[uid] = path
            total += audit_archive(path, original, record, dimension)
            if i % 24 == 0:
                print(f"{branch}: audited {i}/96", flush=True)
        require(total == (371946 if branch == "sift" else 339043), f"{branch}: wrong total feature count")
        require(set((run / "features").glob("*.npz")) == set(paths.values()), f"{branch}: unexpected archive files")
        paths_by_branch[branch] = paths
        totals[branch] = total
    report.update({"images": 96, "candidate_pairs": len(c), "recovery_pairs": len(r),
                   "archives_audited": 192, "feature_totals": totals, "mask_review": "PENDING",
                   "geometry_verified": False, "script_sha256": sha(Path(__file__))})
    smoke_test(paths_by_branch["sift"], paths_by_branch["superpoint"], candidates[0], report)
    report["status"] = "PASS"
    run = ROOT / "runs" / ("matching-inputs-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    run.mkdir(parents=True, exist_ok=False)
    (run / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False, default=str), encoding="utf-8")
    print("\n===== LEVEL 6.1: PASS =====")
    print(json.dumps(report, indent=2, default=str))
    print("Run:", run.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
