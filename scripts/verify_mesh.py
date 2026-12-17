"""
Aakriti - Mesh Environment Verification
Step 0.15.3

Synthetic point cloud generation, normal estimation,
Poisson reconstruction and mesh quality assessment.
"""

import json
import sys
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "runs"
    / "mesh_test"
    / RUN_ID
)

NUM_POINTS = 5000
RADIUS = 1.0
RANDOM_SEED = 42
POISSON_DEPTH = 6
THREADS = 4


# ============================================================
# 2. VERIFY ENVIRONMENT
# ============================================================

def verify_environment():

    print("\n===== ENVIRONMENT =====")

    print("Python:", sys.version.split()[0])
    print("NumPy:", np.__version__)
    print("Open3D:", o3d.__version__)
    print("Trimesh:", trimesh.__version__)

    expected_env = (PROJECT_ROOT / ".venv").resolve()

    if Path(sys.prefix).resolve() != expected_env:
        raise RuntimeError(
            "Please use the Aakriti virtual environment."
        )

    print("[PASS] Required libraries imported.")


# ============================================================
# 3. GENERATE SYNTHETIC POINT CLOUD
# ============================================================

def generate_point_cloud():

    print("\n===== POINT CLOUD GENERATION =====")

    rng = np.random.default_rng(RANDOM_SEED)

    # Generate random vectors in 3D space.
    points = rng.normal(size=(NUM_POINTS, 3))

    # Normalize each vector to unit length.
    lengths = np.linalg.norm(
        points,
        axis=1,
        keepdims=True
    )

    points = RADIUS * points / lengths

    # Convert NumPy array into Open3D point cloud.
    cloud = o3d.geometry.PointCloud()

    cloud.points = o3d.utility.Vector3dVector(points)

    cloud.paint_uniform_color([0.10, 0.55, 0.90])

    print("Number of points:", len(cloud.points))
    print("Point cloud shape:", points.shape)
    print("Reference radius:", RADIUS)

    if not np.isfinite(points).all():
        raise RuntimeError("Invalid point coordinates.")

    print("[PASS] Point cloud generated.")

    return cloud


# ============================================================
# 4. ESTIMATE AND ORIENT NORMALS
# ============================================================

def estimate_normals(cloud):

    print("\n===== NORMAL ESTIMATION =====")

    cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamKNN(
            knn=30
        )
    )

    points = np.asarray(cloud.points)
    normals = np.asarray(cloud.normals).copy()

    # Sphere-specific orientation.
    # The center of this synthetic sphere is the origin.
    dot_products = np.sum(
        points * normals,
        axis=1
    )

    # Reverse inward-facing normals.
    normals[dot_products < 0] *= -1

    cloud.normals = o3d.utility.Vector3dVector(normals)

    cloud.normalize_normals()

    normals = np.asarray(cloud.normals)

    outward = np.sum(
        points * normals,
        axis=1
    ) > 0

    print("Normals shape:", normals.shape)
    print("Outward-facing normals:", int(outward.sum()))

    if not np.isfinite(normals).all():
        raise RuntimeError("Invalid surface normals.")

    if not outward.all():
        raise RuntimeError("Normal orientation failed.")

    output_path = OUTPUT_DIR / "sphere_point_cloud.ply"

    success = o3d.io.write_point_cloud(
        str(output_path),
        cloud
    )

    if not success:
        raise RuntimeError("Could not save point cloud.")

    print("[PASS] Surface normals verified.")

    return cloud


# ============================================================
# 5. POISSON SURFACE RECONSTRUCTION
# ============================================================

def reconstruct_mesh(cloud):

    print("\n===== POISSON RECONSTRUCTION =====")

    start = time.perf_counter()

    mesh, densities = (
        o3d.geometry.TriangleMesh
        .create_from_point_cloud_poisson(
            cloud,
            depth=POISSON_DEPTH,
            scale=1.1,
            n_threads=THREADS
        )
    )

    elapsed = time.perf_counter() - start

    if mesh.is_empty() or not mesh.has_triangles():
        raise RuntimeError("Mesh reconstruction failed.")

    mesh.compute_vertex_normals()

    mesh.paint_uniform_color([0.80, 0.65, 0.25])

    densities = np.asarray(densities)

    print("Vertices:", len(mesh.vertices))
    print("Triangles:", len(mesh.triangles))
    print("Poisson depth:", POISSON_DEPTH)
    print("Reconstruction time:", round(elapsed, 3), "seconds")

    success = o3d.io.write_triangle_mesh(
        str(OUTPUT_DIR / "sphere_mesh_raw.ply"),
        mesh
    )

    if not success:
        raise RuntimeError("Could not save raw mesh.")

    np.save(
        OUTPUT_DIR / "vertex_densities.npy",
        densities
    )

    print("[PASS] Candidate mesh generated.")

    return mesh, elapsed


# ============================================================
# 6. MESH QUALITY ASSESSMENT
# ============================================================

def assess_mesh(mesh, elapsed):

    print("\n===== MESH QUALITY ASSESSMENT =====")

    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)

    # Disable automatic processing to assess the raw mesh.
    tm = trimesh.Trimesh(
        vertices=vertices.copy(),
        faces=faces.copy(),
        process=False
    )

    # Count how many triangles share each edge.
    edge_counts = np.bincount(
        tm.edges_unique_inverse
    )

    boundary_edges = int(
        np.count_nonzero(edge_counts == 1)
    )

    non_manifold_edges = int(
        np.count_nonzero(edge_counts > 2)
    )

    # Count connected triangle components.
    _, component_sizes, _ = (
        mesh.cluster_connected_triangles()
    )

    connected_components = len(component_sizes)

    # Detect duplicate and degenerate faces.
    sorted_faces = np.sort(faces, axis=1)

    unique_faces = np.unique(
        sorted_faces,
        axis=0
    )

    duplicate_faces = len(faces) - len(unique_faces)

    degenerate_faces = int(
        np.count_nonzero(tm.area_faces <= 1e-12)
    )

    # Reference geometry calculations.
    theoretical_area = 4 * np.pi * RADIUS**2

    theoretical_volume = (
        (4 / 3) * np.pi * RADIUS**3
    )

    actual_area = float(tm.area)

    area_error = (
        abs(actual_area - theoretical_area)
        / theoretical_area
    ) * 100

    # Radial distance from reconstructed vertices
    # to the known reference sphere.
    vertex_radii = np.linalg.norm(
        vertices,
        axis=1
    )

    radial_errors = np.abs(
        vertex_radii - RADIUS
    )

    watertight = bool(tm.is_watertight)

    winding_consistent = bool(
        tm.is_winding_consistent
    )

    volume = None
    volume_error = None

    if watertight and winding_consistent:

        volume = abs(float(tm.volume))

        volume_error = (
            abs(volume - theoretical_volume)
            / theoretical_volume
        ) * 100

    report = {
        "project": "Aakriti",
        "experiment": "Synthetic sphere reconstruction",
        "run_id": RUN_ID,
        "input_points": NUM_POINTS,
        "reference_radius": RADIUS,
        "random_seed": RANDOM_SEED,
        "poisson_depth": POISSON_DEPTH,
        "threads": THREADS,
        "reconstruction_seconds": round(elapsed, 4),
        "vertices": len(vertices),
        "triangles": len(faces),
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "duplicate_faces": int(duplicate_faces),
        "degenerate_faces": degenerate_faces,
        "connected_components": connected_components,
        "watertight": watertight,
        "winding_consistent": winding_consistent,
        "self_intersecting": bool(
            mesh.is_self_intersecting()
        ),
        "surface_area": actual_area,
        "reference_surface_area": theoretical_area,
        "area_error_percent": area_error,
        "volume": volume,
        "reference_volume": theoretical_volume,
        "volume_error_percent": volume_error,
        "mean_radial_error": float(
            np.mean(radial_errors)
        ),
        "maximum_radial_error": float(
            np.max(radial_errors)
        ),
        "radial_rmse": float(
            np.sqrt(np.mean(radial_errors**2))
        ),
        "versions": {
            "numpy": np.__version__,
            "open3d": o3d.__version__,
            "trimesh": trimesh.__version__
        }
    }

    for name, value in report.items():

        if isinstance(value, float):
            print(f"{name}: {value:.6f}")
        else:
            print(f"{name}: {value}")

    report_path = OUTPUT_DIR / "mesh_quality_report.json"

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n[PASS] Quality report saved.")

    return report


# ============================================================
# 7. INTERACTIVE VISUALIZATION
# ============================================================

def visualize(cloud, mesh):

    print("\n===== INTERACTIVE VISUALIZATION =====")

    print("Close the first window to view the mesh.")

    o3d.visualization.draw_geometries(
        [cloud],
        window_name="Aakriti - Synthetic Point Cloud",
        width=1000,
        height=750
    )

    o3d.visualization.draw_geometries(
        [mesh],
        window_name="Aakriti - Poisson Mesh",
        width=1000,
        height=750
    )


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 60)
    print("AAKRITI - MESH ENVIRONMENT VERIFICATION")
    print("=" * 60)

    verify_environment()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    cloud = generate_point_cloud()

    cloud = estimate_normals(cloud)

    mesh, elapsed = reconstruct_mesh(cloud)

    report = assess_mesh(mesh, elapsed)

    print("\n" + "=" * 60)
    print("MESH GENERATION AND ASSESSMENT COMPLETED")
    print("=" * 60)

    print("\nResults saved inside:")
    print(OUTPUT_DIR)

    if (
        report["watertight"]
        and report["winding_consistent"]
        and report["connected_components"] == 1
        and report["non_manifold_edges"] == 0
        and report["duplicate_faces"] == 0
        and report["degenerate_faces"] == 0
        and not report["self_intersecting"]
    ):
        print("\n[PASS] Basic topology checks passed.")

    else:
        print("\n[REVIEW] Mesh defects require inspection.")

    visualize(cloud, mesh)


if __name__ == "__main__":
    main()