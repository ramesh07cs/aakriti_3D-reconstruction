"""Aakriti Level 15.1 - Read-only point cloud verification."""

import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d
import scipy
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]

RAW = (
    ROOT
    / "runs"
    / "dense-full-hybrid-20261219-131121-033119"
    / "fusion-geometric-20261219-134800-676818"
    / "fused.ply"
)

EXPECTED_HASH = (
    "6a98b2f6f00e6bef003d3a1b4c18169e9"
    "7c27c37940407c3981bc6dbe1db8e86"
)

EXPECTED_COUNT = 636440
SAMPLE_COUNT = 50000
SEED = 42
WORKERS = 4

NORMAL_TOLERANCE = 0.05
NN_TOLERANCE = 1e-9

EXPECTED_NN = {
    "p05": 0.0002364309,
    "median": 0.0006119945,
    "p95": 0.0012746831,
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def main():
    start = time.perf_counter()

    print("\n===== LEVEL 15.1 INPUT VERIFICATION =====")

    print("\n[1/6] Verifying pinned input")

    require(RAW.is_file(), f"Missing raw cloud: {RAW}")

    original_hash = sha256(RAW)

    require(
        original_hash == EXPECTED_HASH,
        "Raw cloud SHA-256 mismatch"
    )

    print("SHA-256: PASS")

    print("\n[2/6] Loading point cloud")

    cloud = o3d.io.read_point_cloud(str(RAW))

    points = np.asarray(cloud.points)
    colors = np.asarray(cloud.colors)
    normals = np.asarray(cloud.normals)

    count = len(points)

    require(count == EXPECTED_COUNT,
            f"Unexpected point count: {count}")

    require(points.shape == (count, 3),
            "Invalid point array shape")

    require(np.isfinite(points).all(),
            "Non-finite coordinates detected")

    require(cloud.has_colors(),
            "Missing RGB colors")

    require(cloud.has_normals(),
            "Missing normals")

    require(colors.shape == (count, 3),
            "Invalid color array shape")

    require(normals.shape == (count, 3),
            "Invalid normal array shape")

    require(np.isfinite(colors).all(),
            "Non-finite colors detected")

    require(np.isfinite(normals).all(),
            "Non-finite normals detected")

    require(np.all((colors >= 0) & (colors <= 1)),
            "Colors outside expected Open3D range")

    print(f"Points: {count:,}")
    print("Finite coordinates: PASS")
    print("RGB colors: PASS")
    print("Normals: PASS")

    print("\n[3/6] Checking exact duplicates")

    unique_count = len(np.unique(points, axis=0))
    duplicates = count - unique_count

    require(duplicates == 0,
            f"Unexpected duplicate points: {duplicates}")

    print(f"Exact duplicates: {duplicates}")

    print("\n[4/6] Checking normal lengths")

    lengths = np.linalg.norm(normals, axis=1)

    unit_pct = float(
        np.mean(
            np.abs(lengths - 1.0) <= NORMAL_TOLERANCE
        ) * 100
    )

    require(np.all(lengths > 0),
            "Zero-length normals detected")

    require(unit_pct == 100.0,
            f"Unexpected unit normal percentage: {unit_pct}")

    print(f"Approximately unit normals: {unit_pct:.6f}%")

    print("\n[5/6] Reproducing baseline NN statistics")

    rng = np.random.default_rng(SEED)

    sample_indices = rng.choice(
        count,
        size=SAMPLE_COUNT,
        replace=False
    )

    tree = cKDTree(points)

    distances, _ = tree.query(
        points[sample_indices],
        k=2,
        workers=WORKERS
    )

    nearest = distances[:, 1]

    require(np.isfinite(nearest).all(),
            "Invalid nearest-neighbor distances")

    require(np.all(nearest > 0),
            "Nonpositive nearest-neighbor distance")

    nn = {
        "p05": float(np.percentile(nearest, 5)),
        "median": float(np.median(nearest)),
        "p95": float(np.percentile(nearest, 95)),
    }

    nn_comparison = {}

    for name, expected in EXPECTED_NN.items():
        observed = nn[name]
        difference = abs(observed - expected)

        require(
            difference <= NN_TOLERANCE,
            f"NN {name} mismatch: {observed} vs {expected}"
        )

        nn_comparison[name] = {
            "expected": expected,
            "observed": observed,
            "absolute_difference": difference,
            "status": "PASS",
        }

        print(f"NN {name}: {observed:.10f} | PASS")

    lower = points.min(axis=0)
    upper = points.max(axis=0)
    extent = upper - lower

    print("\n[6/6] Verifying raw cloud preservation")

    final_hash = sha256(RAW)

    require(final_hash == original_hash,
            "Raw cloud changed during verification")

    run_name = (
        "point-cloud-inputs-"
        + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )

    output = ROOT / "runs" / run_name
    output.mkdir(parents=True, exist_ok=False)

    summary = {
        "level": "15.1",
        "object": "Buddha-S01",
        "branch": "hybrid",
        "status": "PASS",
        "created_at": datetime.now().astimezone().isoformat(),

        "input_file": RAW.relative_to(ROOT).as_posix(),
        "expected_sha256": EXPECTED_HASH,
        "sha256_before": original_hash,
        "sha256_after": final_hash,
        "raw_cloud_unchanged": True,
        "file_size_bytes": RAW.stat().st_size,

        "point_count": count,
        "points_removed": 0,
        "finite_coordinate_pct": 100.0,
        "duplicate_points": duplicates,

        "has_colors": True,
        "color_min": float(colors.min()),
        "color_max": float(colors.max()),

        "has_normals": True,
        "normal_length_min": float(lengths.min()),
        "normal_length_median": float(np.median(lengths)),
        "normal_length_max": float(lengths.max()),
        "unit_normal_pct": unit_pct,
        "normal_length_tolerance": NORMAL_TOLERANCE,

        "min_bound": lower.tolist(),
        "max_bound": upper.tolist(),
        "bounding_box_extent": extent.tolist(),
        "bounding_box_diagonal": float(np.linalg.norm(extent)),
        "centroid": points.mean(axis=0).tolist(),

        "nearest_neighbor": {
            "sample_count": SAMPLE_COUNT,
            "random_seed": SEED,
            "workers": WORKERS,
            "absolute_tolerance": NN_TOLERANCE,
            "distance_units": "normalized reconstruction units",
            "statistics": nn,
            "baseline_comparison": nn_comparison,
        },

        "visual_quality_level14": "CONDITIONAL_PASS",
        "normal_orientation": "NOT_ESTABLISHED",
        "surface_completeness": "NOT_ESTABLISHED",
        "absolute_geometric_accuracy": "NOT_ESTABLISHED",
        "foreground_mask_approval": "PENDING",

        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "open3d": o3d.__version__,
            "scipy": scipy.__version__,
        },

        "script_sha256": sha256(Path(__file__)),
        "runtime_seconds": time.perf_counter() - start,
    }

    report = output / "summary.json"

    with report.open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
        file.write("\n")

    print("\n===== BASELINE GEOMETRY =====")
    print("Min bound:", lower.tolist())
    print("Max bound:", upper.tolist())
    print("Bounding box extent:", extent.tolist())
    print("Centroid:", points.mean(axis=0).tolist())

    print("\n===== LEVEL 15.1: PASS =====")
    print(f"Points verified: {count:,}")
    print("Points removed: 0")
    print("Raw cloud preservation: PASS")
    print("Baseline agreement: PASS")
    print("Normal orientation: NOT_ESTABLISHED")
    print("Absolute accuracy: NOT_ESTABLISHED")
    print(f"Runtime: {summary['runtime_seconds']:.3f} seconds")
    print("Run:", output.relative_to(ROOT))
    print("Summary SHA256:", sha256(report))


if __name__ == "__main__":
    main()
