"""Aakriti Level 16.1 - Mesh generation input verification."""

import hashlib
import json
import platform
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d
import psutil
import scipy
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

NORMAL_RUN = (
    RUNS / "point-cloud-normals-20261219-143948-701968"
)

PRIMARY = NORMAL_RUN / "full_resolution.ply"
FALLBACK = NORMAL_RUN / "voxel_downsampled.ply"

AUDIT = (
    RUNS / "point-cloud-audit-20261219-153605-290294"
    / "summary.json"
)

PRIMARY_HASH = (
    "27948d0870989aa9fb605b94779bd8df01"
    "93d84e63a61d2751724aa5c42ae8e6"
)

FALLBACK_HASH = (
    "b0f7ab9d41bd6076a21ce16e6ca3d5647"
    "ea233c7b0d6de3150a73c46aacd2618"
)

AUDIT_HASH = (
    "7be429be607ce15aca01b09c573c8722d"
    "4bf9789fe5f9fbf951ce00ef02ffffe"
)

EXPECTED = {
    PRIMARY: PRIMARY_HASH,
    FALLBACK: FALLBACK_HASH,
    AUDIT: AUDIT_HASH,
}

NORMAL_TOLERANCE = 1e-6
NN_TOLERANCE = 1e-12
WORKERS = 4

GIB = 1024 ** 3


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def verify_cloud(path, expected_count, recorded):
    cloud = o3d.io.read_point_cloud(str(path))

    points = np.asarray(cloud.points)
    colors = np.asarray(cloud.colors)
    normals = np.asarray(cloud.normals)

    count = len(points)

    require(
        count == expected_count,
        f"Incorrect point count: {path.name}: {count}"
    )

    require(
        cloud.has_colors() and cloud.has_normals(),
        f"Missing colors or normals: {path.name}"
    )

    for name, values in [
        ("coordinates", points),
        ("colors", colors),
        ("normals", normals),
    ]:
        require(
            values.shape == (count, 3),
            f"Invalid {name} shape"
        )

        require(
            np.isfinite(values).all(),
            f"Non-finite {name}"
        )

    require(
        np.all((colors >= 0) & (colors <= 1)),
        "Colors outside normalized RGB range"
    )

    lengths = np.linalg.norm(normals, axis=1)
    errors = np.abs(lengths - 1.0)

    require(
        np.all(errors <= NORMAL_TOLERANCE),
        f"Non-unit normals: {path.name}"
    )

    lower = points.min(axis=0)
    upper = points.max(axis=0)
    extent = upper - lower

    require(
        np.all(extent > 0),
        "Invalid bounding box"
    )

    tree = cKDTree(points)

    distances, _ = tree.query(
        points,
        k=2,
        workers=WORKERS
    )

    nearest = distances[:, 1]

    require(
        np.isfinite(nearest).all(),
        "Non-finite nearest-neighbor distances"
    )

    require(
        np.all(nearest > 0),
        "Duplicate point coordinates detected"
    )

    metrics = {
        "nearest_p05": float(np.percentile(nearest, 5)),
        "nearest_median": float(np.median(nearest)),
        "nearest_p95": float(np.percentile(nearest, 95)),
        "nearest_max": float(nearest.max()),
    }

    for key, measured in metrics.items():
        require(
            np.isclose(
                measured,
                recorded[key],
                atol=NN_TOLERANCE,
                rtol=0
            ),
            f"Level 15 metric mismatch: {path.name}/{key}"
        )

    print(f"\nCandidate: {path.name}")
    print(f"Points: {count:,}")
    print("Finite coordinates: PASS")
    print("RGB colors: PASS")
    print("Unit normals: PASS")
    print("Duplicate points: 0")
    print("Bounding box extent:", extent.tolist())
    print(
        "Bounding box diagonal:",
        float(np.linalg.norm(extent))
    )
    print(
        "Median NN distance:",
        f"{metrics['nearest_median']:.12f}"
    )
    print(
        "Maximum NN distance:",
        f"{metrics['nearest_max']:.12f}"
    )
    print("Level 15 geometry agreement: PASS")

    return {
        "path": relative(path),
        "sha256": EXPECTED[path],
        "points": count,
        "file_size_bytes": path.stat().st_size,
        "finite_attributes": True,
        "has_colors": True,
        "has_normals": True,
        "duplicate_points": 0,
        "color_min": float(colors.min()),
        "color_max": float(colors.max()),
        "normal_length_min": float(lengths.min()),
        "normal_length_max": float(lengths.max()),
        "normal_max_unit_error": float(errors.max()),
        "normal_tolerance": NORMAL_TOLERANCE,
        "min_bound": lower.tolist(),
        "max_bound": upper.tolist(),
        "extent": extent.tolist(),
        "bounding_box_diagonal": float(
            np.linalg.norm(extent)
        ),
        "centroid": points.mean(axis=0).tolist(),
        "nearest_neighbor": metrics,
        "level15_geometry_agreement": "PASS",
        "distance_units": "normalized reconstruction units",
    }


def system_resources():
    memory = psutil.virtual_memory()
    disk = shutil.disk_usage(ROOT)

    logical = psutil.cpu_count(logical=True)
    physical = psutil.cpu_count(logical=False)

    resources = {
        "total_ram_gib": memory.total / GIB,
        "available_ram_gib": memory.available / GIB,
        "free_disk_gib": disk.free / GIB,
        "physical_cpu_cores": physical,
        "logical_cpu_threads": logical,
    }

    warnings = []

    if resources["available_ram_gib"] < 6:
        warnings.append(
            "Available RAM below provisional 6 GiB threshold"
        )

    if resources["free_disk_gib"] < 5:
        warnings.append(
            "Free disk space below provisional 5 GiB threshold"
        )

    if logical is None or logical < WORKERS:
        warnings.append(
            "Review proposed four-thread configuration"
        )

    resources["warnings"] = warnings
    resources["readiness"] = (
        "REVIEW_REQUIRED" if warnings else "PROVISIONAL_PASS"
    )

    return resources


def main():
    start = time.perf_counter()

    print("\n===== LEVEL 16.1 INPUT VERIFICATION =====")

    print("\n[1/6] Checking environment")

    require(
        o3d.__version__ == "0.19.0",
        f"Unexpected Open3D version: {o3d.__version__}"
    )

    require(
        callable(
            getattr(
                o3d.geometry.TriangleMesh,
                "create_from_point_cloud_poisson",
                None
            )
        ),
        "Poisson reconstruction API unavailable"
    )

    environment = {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "open3d": o3d.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "psutil": psutil.__version__,
        "poisson_api": "AVAILABLE",
    }

    print("Python:", environment["python"])
    print("Open3D:", environment["open3d"])
    print("Poisson API: AVAILABLE")

    print("\n[2/6] Verifying pinned artifacts")

    hashes_before = {}

    for path, expected in EXPECTED.items():
        require(path.is_file(), f"Missing file: {path}")

        actual = sha256(path)

        require(
            actual == expected,
            f"SHA-256 mismatch: {path}"
        )

        hashes_before[relative(path)] = actual
        print(f"SHA-256 PASS: {path.name}")

    print("\n[3/6] Checking Level 15 audit")

    with AUDIT.open("r", encoding="utf-8") as file:
        audit = json.load(file)

    for key, expected in {
        "level": "15.8",
        "object": "Buddha-S01",
        "branch": "hybrid",
        "status": "PASS",
        "visual_assessment": "CONDITIONAL_PASS",
        "selected_points": 633059,
        "voxel_points": 381259,
        "normal_flips_verified": 13,
    }.items():
        require(
            audit.get(key) == expected,
            f"Unexpected audit value: {key}"
        )

    for key, path in [
        ("selected_candidate", PRIMARY),
        ("fallback_candidate", FALLBACK),
    ]:
        candidate = audit[key]

        require(
            candidate["path"] == relative(path),
            f"Candidate path mismatch: {key}"
        )

        require(
            candidate["sha256"] == EXPECTED[path],
            f"Candidate hash mismatch: {key}"
        )

    print("Independent audit: PASS")
    print("Candidate provenance: PASS")

    print("\n[4/6] Verifying point cloud geometry")

    primary = verify_cloud(
        PRIMARY,
        633059,
        audit["selected_candidate"]["geometry"]
    )

    fallback = verify_cloud(
        FALLBACK,
        381259,
        audit["fallback_candidate"]["geometry"]
    )

    print("\n[5/6] Assessing computing resources")

    resources = system_resources()

    print(
        f"Total RAM: {resources['total_ram_gib']:.2f} GiB"
    )
    print(
        f"Available RAM: "
        f"{resources['available_ram_gib']:.2f} GiB"
    )
    print(
        f"Free disk space: "
        f"{resources['free_disk_gib']:.2f} GiB"
    )
    print(
        "Physical CPU cores:",
        resources["physical_cpu_cores"]
    )
    print(
        "Logical CPU threads:",
        resources["logical_cpu_threads"]
    )
    print("Resource readiness:", resources["readiness"])

    for warning in resources["warnings"]:
        print("WARNING:", warning)

    print("\n[6/6] Verifying input preservation")

    for path, expected in EXPECTED.items():
        require(
            sha256(path) == expected,
            f"Input changed: {path}"
        )

    timestamp = datetime.now().strftime(
        "%Y%m%d-%H%M%S-%f"
    )

    output = RUNS / f"mesh-inputs-{timestamp}"
    output.mkdir(parents=True, exist_ok=False)

    summary = {
        "level": "16.1",
        "object": "Buddha-S01",
        "branch": "hybrid",
        "status": "PASS",
        "created_at": datetime.now().astimezone().isoformat(),
        "level15_audit": {
            "path": relative(AUDIT),
            "sha256": AUDIT_HASH,
            "status": "PASS",
        },
        "primary_candidate": primary,
        "fallback_candidate": fallback,
        "input_hashes": hashes_before,
        "inputs_unchanged": True,
        "environment": environment,
        "resources": resources,
        "proposed_poisson": {
            "input": relative(PRIMARY),
            "depth": 8,
            "width": 0.0,
            "scale": 1.1,
            "linear_fit": False,
            "n_threads": 4,
            "density_trimming": False,
            "smoothing": False,
            "decimation": False,
            "status": "PROPOSED_NOT_EXECUTED",
        },
        "visual_assessment": "CONDITIONAL_PASS",
        "global_outward_orientation": "NOT_ESTABLISHED",
        "surface_completeness": "NOT_ESTABLISHED",
        "absolute_accuracy": "NOT_ESTABLISHED",
        "metric_scale": "NOT_ESTABLISHED",
        "mesh_generation": "NOT_RUN",
        "script_sha256": sha256(Path(__file__)),
        "runtime_seconds": time.perf_counter() - start,
    }

    report = output / "summary.json"

    with report.open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
        file.write("\n")

    print("\n===== LEVEL 16.1: PASS =====")
    print("Primary points: 633059")
    print("Fallback points: 381259")
    print("Candidate provenance: PASS")
    print("Geometry verification: PASS")
    print("Input preservation: PASS")
    print("Poisson API: AVAILABLE")
    print("Resource readiness:", resources["readiness"])
    print("Mesh generation: NOT_RUN")
    print("Global outward orientation: NOT_ESTABLISHED")
    print("Absolute accuracy: NOT_ESTABLISHED")
    print(f"Runtime: {summary['runtime_seconds']:.3f} seconds")
    print("Run:", relative(output))
    print("Summary SHA256:", sha256(report))


if __name__ == "__main__":
    main()
