import hashlib
import json
import copy
from pathlib import Path

import numpy as np
import open3d as o3d
from matplotlib import colormaps

ROOT = Path(__file__).resolve().parents[1]

RUN = ROOT / "runs/mesh-poisson-depth9-20261219-161137-938825"

EXPECTED_SUMMARY = (
    "49994efa26914b70dca1c0586bbce40fda4035353d3c310d254691e8330d4785"
)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)

    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


summary_path = RUN / "summary.json"

require(
    sha256(summary_path) == EXPECTED_SUMMARY,
    "Summary hash mismatch"
)

summary = json.loads(
    summary_path.read_text(encoding="utf-8")
)

mesh_path = RUN / "raw_mesh.ply"
density_path = RUN / "vertex_densities.npy"

require(
    sha256(mesh_path) == summary["raw_mesh_sha256"],
    "Mesh hash mismatch"
)

require(
    sha256(density_path) == summary["densities_sha256"],
    "Density hash mismatch"
)

mesh = o3d.io.read_triangle_mesh(str(mesh_path))
densities = np.load(density_path, allow_pickle=False)

require(
    len(mesh.vertices) == len(densities),
    "Density alignment mismatch"
)

require(
    np.isfinite(densities).all(),
    "Invalid densities"
)

require(mesh.has_vertex_colors(), "Missing vertex colors")

mesh.compute_vertex_normals()

# View 1: Original vertex colors

print("\nVIEW 1: Original colored mesh")
print("Close the window to proceed.")

o3d.visualization.draw_geometries(
    [mesh],
    window_name="Aakriti - Depth 9 Colored Mesh",
    width=1200,
    height=850,
    mesh_show_back_face=True
)

# View 2: Geometry-only representation

gray_mesh = copy.deepcopy(mesh)
gray_mesh.paint_uniform_color([0.72, 0.72, 0.72])

print("\nVIEW 2: Geometry-only mesh")
print("Close the window to proceed.")

o3d.visualization.draw_geometries(
    [gray_mesh],
    window_name="Aakriti - Depth 9 Geometry",
    width=1200,
    height=850,
    mesh_show_back_face=True
)

# View 3: Density support

density_mesh = copy.deepcopy(mesh)

low = float(densities.min())
high = float(densities.max())

normalized = np.clip(
    (densities - low) / max(high - low, 1e-12),
    0.0,
    1.0
)

colors = colormaps["turbo"](normalized)[:, :3]

density_mesh.vertex_colors = (
    o3d.utility.Vector3dVector(colors)
)

print("\nVIEW 3: Density support")
print("Blue/purple = lower density")
print("Red = higher density")
print(f"Density range: {low:.6f} to {high:.6f}")

o3d.visualization.draw_geometries(
    [density_mesh],
    window_name="Aakriti - Depth 9 Density",
    width=1200,
    height=850,
    mesh_show_back_face=True
)

require(
    sha256(mesh_path) == summary["raw_mesh_sha256"],
    "Original mesh changed"
)

require(
    sha256(density_path) == summary["densities_sha256"],
    "Original densities changed"
)

print("\n===== VISUALIZATION COMPLETED =====")
print("Original mesh preservation: PASS")
print("Original density preservation: PASS")
print("Visual assessment: USER REVIEW REQUIRED")

