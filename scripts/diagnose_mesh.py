"""
Aakriti - Synthetic Mesh Defect Diagnosis
Step 0.15.4

Inspect the existing raw mesh without modifying it.
"""

import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUN_DIR = (
    PROJECT_ROOT
    / "runs"
    / "mesh_test"
    / "20261217_092438_781689"
)

MESH_PATH = RUN_DIR / "sphere_mesh_raw.ply"

AREA_THRESHOLD = 1e-12


# ============================================================
# 2. LOAD ORIGINAL MESH
# ============================================================

if not MESH_PATH.is_file():
    raise FileNotFoundError(MESH_PATH)

mesh = o3d.io.read_triangle_mesh(str(MESH_PATH))

if mesh.is_empty() or not mesh.has_triangles():
    raise RuntimeError("Unable to load mesh.")

vertices = np.asarray(mesh.vertices)
faces = np.asarray(mesh.triangles)

tm = trimesh.Trimesh(
    vertices=vertices.copy(),
    faces=faces.copy(),
    process=False
)

print("=" * 60)
print("AAKRITI - MESH DEFECT DIAGNOSIS")
print("=" * 60)

print("\n===== ORIGINAL MESH =====")
print("Vertices:", len(vertices))
print("Triangles:", len(faces))


# ============================================================
# 3. DEGENERATE FACE DETECTION
# ============================================================

areas = tm.area_faces

degenerate_ids = np.where(
    areas <= AREA_THRESHOLD
)[0]

print("\n===== DEGENERATE FACES =====")

print("Count:", len(degenerate_ids))
print("Face IDs:", degenerate_ids)
print("Minimum triangle area:", np.min(areas))

for face_id in degenerate_ids[:10]:

    triangle = faces[face_id]

    print("\nFace ID:", face_id)
    print("Vertex indices:", triangle)
    print("Triangle area:", areas[face_id])
    print("Vertex coordinates:")
    print(vertices[triangle])


# ============================================================
# 4. SELF-INTERSECTION DETECTION
# ============================================================

pairs = np.asarray(
    mesh.get_self_intersecting_triangles(),
    dtype=np.int64
).reshape(-1, 2)

intersecting_ids = np.unique(pairs)

print("\n===== SELF-INTERSECTIONS =====")

print("Intersecting triangle pairs:", len(pairs))
print("Unique affected triangles:", len(intersecting_ids))

print("\nFirst 20 intersecting pairs:")
print(pairs[:20])


# ============================================================
# 5. RELATIONSHIP BETWEEN DEFECTS
# ============================================================

common_ids = np.intersect1d(
    degenerate_ids,
    intersecting_ids
)

affected_pairs = np.any(
    np.isin(pairs, degenerate_ids),
    axis=1
)

independent_pairs = pairs[~affected_pairs]

print("\n===== DEFECT RELATIONSHIP =====")

print(
    "Degenerate faces involved in intersections:",
    common_ids
)

print(
    "Intersection pairs involving degenerate faces:",
    int(affected_pairs.sum())
)

print(
    "Intersection pairs without degenerate faces:",
    len(independent_pairs)
)


# ============================================================
# 6. ADDITIONAL TOPOLOGY CHECKS
# ============================================================

print("\n===== TOPOLOGY CHECKS =====")

print(
    "Trimesh watertight:",
    tm.is_watertight
)

print(
    "Open3D watertight:",
    mesh.is_watertight()
)

print(
    "Edge manifold without boundaries:",
    mesh.is_edge_manifold(
        allow_boundary_edges=False
    )
)

print(
    "Vertex manifold:",
    mesh.is_vertex_manifold()
)

print(
    "Orientable:",
    mesh.is_orientable()
)

print(
    "Euler characteristic:",
    tm.euler_number
)


# ============================================================
# 7. SAVE DIAGNOSTIC REPORT
# ============================================================

report = {
    "source_mesh": MESH_PATH.name,
    "vertices": len(vertices),
    "triangles": len(faces),
    "area_threshold": AREA_THRESHOLD,
    "minimum_triangle_area": float(np.min(areas)),
    "degenerate_face_ids": degenerate_ids.tolist(),
    "intersection_pairs": pairs.tolist(),
    "unique_intersecting_faces": intersecting_ids.tolist(),
    "common_face_ids": common_ids.tolist(),
    "independent_intersection_pairs": independent_pairs.tolist(),
    "trimesh_watertight": bool(tm.is_watertight),
    "open3d_watertight": bool(mesh.is_watertight()),
    "vertex_manifold": bool(mesh.is_vertex_manifold()),
    "orientable": bool(mesh.is_orientable()),
    "euler_characteristic": int(tm.euler_number)
}

report_path = RUN_DIR / "mesh_defect_diagnosis.json"

with report_path.open("w", encoding="utf-8") as file:

    json.dump(
        report,
        file,
        indent=4,
        allow_nan=False
    )

print("\nDiagnostic report saved:")
print(report_path)


# ============================================================
# 8. VISUALIZE AFFECTED REGIONS
# ============================================================

colors = np.full(
    (len(vertices), 3),
    [0.75, 0.75, 0.75]
)

# Red: vertices belonging to intersecting triangles
if len(intersecting_ids) > 0:

    affected_vertices = np.unique(
        faces[intersecting_ids]
    )

    colors[affected_vertices] = [1.0, 0.0, 0.0]

# Blue: vertices belonging to degenerate triangles
if len(degenerate_ids) > 0:

    degenerate_vertices = np.unique(
        faces[degenerate_ids]
    )

    colors[degenerate_vertices] = [0.0, 0.2, 1.0]

mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

mesh.compute_vertex_normals()

print("\nRed = intersection region")
print("Blue = degenerate triangle region")
print("Grey = remaining surface")

print("\nOriginal mesh file remains unchanged.")

o3d.visualization.draw_geometries(
    [mesh],
    window_name="Aakriti - Mesh Defect Diagnosis",
    width=1000,
    height=750
)