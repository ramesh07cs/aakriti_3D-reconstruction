import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d
import psutil


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "runs/point-cloud-normals-20261219-143948-701968/full_resolution.ply"

EXPECTED_SHA256 = "27948d0870989aa9fb605b94779bd8df0193d84e63a61d2751724aa5c42ae8e6"

PARAMETERS = {
    "depth": 9,
    "width": 0,
    "scale": 1.1,
    "linear_fit": False,
    "n_threads": 4
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def available_ram():
    return psutil.virtual_memory().available / 1024**3


def main():
    start = time.perf_counter()

    print("\n[1/6] Verifying input")

    require(INPUT.is_file(), "Input file missing")
    require(
        sha256(INPUT) == EXPECTED_SHA256,
        "Input SHA256 mismatch"
    )

    ram_before = available_ram()
    print(f"Available RAM: {ram_before:.2f} GiB")

    require(
        ram_before >= 6,
        "Available RAM below provisional 6 GiB threshold"
    )

    print("\n[2/6] Loading prepared point cloud")

    cloud = o3d.io.read_point_cloud(str(INPUT))

    points = np.asarray(cloud.points)
    normals = np.asarray(cloud.normals)

    require(len(points) == 633059, "Unexpected point count")
    require(cloud.has_normals(), "Missing normals")
    require(cloud.has_colors(), "Missing colors")
    require(np.isfinite(points).all(), "Invalid coordinates")
    require(np.isfinite(normals).all(), "Invalid normals")
    require(
        np.allclose(
            np.linalg.norm(normals, axis=1),
            1.0,
            atol=1e-5
        ),
        "Non-unit normals"
    )

    run = ROOT / "runs" / (
        "mesh-poisson-depth9-" +
        datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    run.mkdir(parents=True, exist_ok=False)

    print(f"Points: {len(points):,}")
    print(f"Run: {run.relative_to(ROOT)}")

    print("\n[3/6] Running Poisson reconstruction")
    print(f"Parameters: {PARAMETERS}", flush=True)

    poisson_start = time.perf_counter()

    with o3d.utility.VerbosityContextManager(
        o3d.utility.VerbosityLevel.Debug
    ):
        mesh, densities = (
            o3d.geometry.TriangleMesh
            .create_from_point_cloud_poisson(
                cloud, **PARAMETERS
            )
        )

    poisson_runtime = time.perf_counter() - poisson_start

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    densities = np.asarray(densities)

    print("\n[4/6] Validating generated mesh")

    require(len(vertices) > 0, "Empty mesh")
    require(len(triangles) > 0, "No triangles")
    require(np.isfinite(vertices).all(), "Invalid vertices")
    require(
        len(densities) == len(vertices),
        "Density count mismatch"
    )
    require(np.isfinite(densities).all(), "Invalid densities")
    require(
        triangles.min() >= 0 and triangles.max() < len(vertices),
        "Invalid triangle indices"
    )

    print("\n[5/6] Saving raw reconstruction")

    mesh_path = run / "raw_mesh.ply"
    density_path = run / "vertex_densities.npy"

    require(
        o3d.io.write_triangle_mesh(str(mesh_path), mesh),
        "Mesh writing failed"
    )

    np.save(density_path, densities)

    loaded = o3d.io.read_triangle_mesh(str(mesh_path))

    require(
        len(loaded.vertices) == len(vertices),
        "Saved vertex count mismatch"
    )
    require(
        len(loaded.triangles) == len(triangles),
        "Saved triangle count mismatch"
    )
    require(
        np.allclose(np.asarray(loaded.vertices), vertices,
                    rtol=0, atol=1e-7),
        "Saved vertex order or coordinates changed"
    )

    print("\n[6/6] Verifying input preservation")

    require(
        sha256(INPUT) == EXPECTED_SHA256,
        "Input file changed"
    )

    memory = psutil.Process().memory_info()
    peak_memory = getattr(memory, "peak_wset", None)

    summary = {
        "object": "Buddha-S01",
        "level": "16.4",
        "technical_status": "PASS",
        "method": "Open3D Screened Poisson",
        "open3d_version": o3d.__version__,
        "input": INPUT.relative_to(ROOT).as_posix(),
        "input_sha256": EXPECTED_SHA256,
        "input_points": len(points),
        "parameters": PARAMETERS,
        "vertices": len(vertices),
        "triangles": len(triangles),
        "vertex_colors_available": mesh.has_vertex_colors(),
        "density_count": len(densities),
        "density_min": float(densities.min()),
        "density_median": float(np.median(densities)),
        "density_max": float(densities.max()),
        "density_percentiles": {
            str(q): float(np.percentile(densities, q))
            for q in [1, 5, 10, 25, 50, 75, 95, 99]
        },
        "bounding_box_extent": (
            mesh.get_axis_aligned_bounding_box()
            .get_extent().tolist()
        ),
        "poisson_runtime_seconds": poisson_runtime,
        "available_ram_before_gib": ram_before,
        "available_ram_after_gib": available_ram(),
        "peak_process_memory_gib": (
            peak_memory / 1024**3
            if peak_memory is not None else None
        ),
        "raw_mesh_sha256": sha256(mesh_path),
        "densities_sha256": sha256(density_path),
        "input_preservation": "PASS",
        "cleanup": "NOT_RUN",
        "visual_assessment": "PENDING",
        "mesh_quality": "NOT_ESTABLISHED",
        "absolute_accuracy": "NOT_ESTABLISHED",
        "total_runtime_seconds": time.perf_counter() - start
    }

    summary_path = run / "summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n===== LEVEL 16.4 DEPTH 9: PASS =====")
    print(f"Input points: {len(points):,}")
    print(f"Vertices: {len(vertices):,}")
    print(f"Triangles: {len(triangles):,}")
    print(f"Vertex colors: {mesh.has_vertex_colors()}")
    print(f"Density minimum: {densities.min():.6f}")
    print(f"Density median: {np.median(densities):.6f}")
    print(f"Density maximum: {densities.max():.6f}")
    print(f"Poisson runtime: {poisson_runtime:.3f} seconds")
    print(f"RAM before: {ram_before:.2f} GiB")
    print(f"RAM after: {available_ram():.2f} GiB")

    if peak_memory is not None:
        print(f"Peak process memory: {peak_memory / 1024**3:.2f} GiB")

    print("Input preservation: PASS")
    print("Mesh quality: NOT_ESTABLISHED")
    print(f"Run: {run.relative_to(ROOT)}")
    print(f"Summary SHA256: {sha256(summary_path)}")


if __name__ == "__main__":
    main()

