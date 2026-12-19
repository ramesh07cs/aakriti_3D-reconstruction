import csv
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aakriti.mesh_optimization import (
    require,
    topology_metrics,
    evaluate_geometry
)

RUN = ROOT / (
    "runs/mesh-optimization-20261219-164231-398766"
)

EXPECTED_HASH = (
    "bf03571473d7e6a70908cda0f54514ec34ff2320614a0e67d4c864ee9e20f9af"
)

PILOT = ROOT / (
    "runs/mesh-poisson-depth9-20261219-161137-938825/summary.json"
)

PILOT_HASH = (
    "49994efa26914b70dca1c0586bbce40fda4035353d3c310d254691e8330d4785"
)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)

    return h.hexdigest()


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )


def main():
    start = time.perf_counter()

    print("\n[1/6] Verifying pinned M4 candidate")

    summary_path = RUN / "summary.json"

    require(
        sha256(summary_path) == EXPECTED_HASH,
        "Optimization summary hash mismatch"
    )

    summary = json.loads(
        summary_path.read_text(encoding="utf-8")
    )

    parent = next(
        x for x in summary["results"]
        if x["candidate"] == "M4_joint_support"
    )

    require(
        sha256(PILOT) == PILOT_HASH,
        "Pilot summary hash mismatch"
    )

    pilot = json.loads(
        PILOT.read_text(encoding="utf-8")
    )

    mesh_path = ROOT / parent["mesh_path"]
    cloud_path = ROOT / pilot["input"]

    config_path = ROOT / (
        "configs/level16_mesh_optimization_v1.json"
    )

    pinned = {
        summary_path: EXPECTED_HASH,
        PILOT: PILOT_HASH,
        mesh_path: parent["mesh_sha256"],
        cloud_path: pilot["input_sha256"],
        config_path: summary["config_sha256"]
    }

    for path, expected in pinned.items():
        require(
            sha256(path) == expected,
            f"Hash mismatch: {path}"
        )

    config = json.loads(
        config_path.read_text(encoding="utf-8-sig")
    )

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    cloud = o3d.io.read_point_cloud(str(cloud_path))

    v = np.asarray(mesh.vertices).copy()
    t = np.asarray(mesh.triangles).copy()
    colors = np.asarray(mesh.vertex_colors).copy()
    points = np.asarray(cloud.points)

    require(len(v) == 347981, "Unexpected vertex count")
    require(len(t) == 694456, "Unexpected triangle count")
    require(len(points) == 633059, "Unexpected point count")
    require(mesh.has_vertex_colors(), "Missing vertex colors")
    require(np.isfinite(v).all(), "Invalid vertices")
    require(np.isfinite(colors).all(), "Invalid colors")
    require(
        t.min() >= 0 and t.max() < len(v),
        "Invalid triangle indices"
    )

    output = ROOT / "runs" / (
        "mesh-topology-repair-" +
        datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )

    output.mkdir(parents=True, exist_ok=False)

    print("\n[2/6] Merging exact duplicate vertices")

    _, first_ids, inverse = np.unique(
        v,
        axis=0,
        return_index=True,
        return_inverse=True
    )

    order = np.argsort(first_ids)

    unique_ids = first_ids[order]

    remap = np.empty(len(order), dtype=np.int64)
    remap[order] = np.arange(len(order))

    old_to_unique = remap[inverse]

    new_v = v[unique_ids]
    new_colors = colors[unique_ids]

    color_conflicts = int(
        np.count_nonzero(
            np.any(
                colors != new_colors[old_to_unique],
                axis=1
            )
        )
    )

    new_t = old_to_unique[t]

    merged_vertices = len(v) - len(new_v)

    print(f"Exact duplicate vertices merged: {merged_vertices}")
    print(f"Merged color conflicts: {color_conflicts}")

    print("\n[3/6] Removing invalid and duplicate faces")

    a = new_v[new_t[:, 0]]
    b = new_v[new_t[:, 1]]
    c = new_v[new_t[:, 2]]

    areas = 0.5 * np.linalg.norm(
        np.cross(b - a, c - a),
        axis=1
    )

    valid_ids = np.flatnonzero(areas > 0)

    zero_removed = len(new_t) - len(valid_ids)
    valid_t = new_t[valid_ids]

    _, first_faces = np.unique(
        np.sort(valid_t, axis=1),
        axis=0,
        return_index=True
    )

    first_faces = np.sort(first_faces)

    retained_face_ids = valid_ids[first_faces]
    retained_t = valid_t[first_faces]

    duplicate_removed = (
        len(valid_t) - len(retained_t)
    )

    require(len(retained_t) > 0, "No valid triangles")

    referenced = np.unique(retained_t)

    compact_map = np.full(
        len(new_v), -1, dtype=np.int64
    )

    compact_map[referenced] = np.arange(
        len(referenced)
    )

    repaired = o3d.geometry.TriangleMesh()

    repaired.vertices = o3d.utility.Vector3dVector(
        new_v[referenced]
    )

    repaired.triangles = o3d.utility.Vector3iVector(
        compact_map[retained_t]
    )

    repaired.vertex_colors = (
        o3d.utility.Vector3dVector(
            new_colors[referenced]
        )
    )

    repaired.compute_vertex_normals()

    rv = np.asarray(repaired.vertices)
    rt = np.asarray(repaired.triangles)

    print(f"Zero-area faces removed: {zero_removed}")
    print(f"Duplicate faces removed: {duplicate_removed}")

    print("\n[4/6] Evaluating repaired mesh")

    tree = cKDTree(points)

    topology = topology_metrics(
        repaired,
        config["near_zero_area_threshold"]
    )

    require(
        topology["duplicate_vertices"] == 0,
        "Duplicate vertices remain"
    )

    require(
        topology["duplicate_triangles"] == 0,
        "Duplicate triangles remain"
    )

    require(
        topology["zero_area_triangles"] == 0,
        "Zero-area triangles remain"
    )

    geometry = evaluate_geometry(
        repaired, points, tree, config
    )

    before = parent["geometry"]

    rmse_change = 100 * (
        geometry["cloud_to_mesh"]["rmse"]
        / before["cloud_to_mesh"]["rmse"] - 1
    )

    area_retention = 100 * (
        topology["surface_area"]
        / parent["topology"]["surface_area"]
    )

    print("\n[5/6] Analyzing connected components")

    labels, counts, component_areas = (
        repaired.cluster_connected_triangles()
    )

    labels = np.asarray(labels)
    counts = np.asarray(counts)
    component_areas = np.asarray(component_areas)

    distances, _ = tree.query(
        rv, workers=config["cpu_threads"]
    )

    support_threshold = (
        config["reference_point_spacing"]
        * config["joint_distance_multiplier"]
    )

    component_rows = []

    face_order = np.argsort(labels, kind="stable")
    offsets = np.concatenate([
        [0], np.cumsum(counts)
    ])

    for component_id in np.argsort(counts)[::-1]:

        face_ids = face_order[
            offsets[component_id]:
            offsets[component_id + 1]
        ]

        vertex_ids = np.unique(rt[face_ids])
        component_vertices = rv[vertex_ids]
        component_distances = distances[vertex_ids]

        extent = np.ptp(component_vertices, axis=0)
        center = component_vertices.mean(axis=0)

        row = {
            "component_id": int(component_id),
            "triangles": int(counts[component_id]),
            "vertices": len(vertex_ids),
            "surface_area": float(
                component_areas[component_id]
            ),
            "surface_area_percent": float(
                100 * component_areas[component_id]
                / component_areas.sum()
            ),
            "median_vertex_distance": float(
                np.median(component_distances)
            ),
            "p95_vertex_distance": float(
                np.percentile(component_distances, 95)
            ),
            "unsupported_vertices_percent": float(
                100 * np.mean(
                    component_distances > support_threshold
                )
            ),
            "center_x": float(center[0]),
            "center_y": float(center[1]),
            "center_z": float(center[2]),
            "extent_x": float(extent[0]),
            "extent_y": float(extent[1]),
            "extent_z": float(extent[2]),
            "extent_diagonal": float(
                np.linalg.norm(extent)
            )
        }

        component_rows.append(row)

    component_csv = output / "component_analysis.csv"

    with component_csv.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(component_rows[0])
        )

        writer.writeheader()
        writer.writerows(component_rows)

    print("\n[6/6] Saving candidate and verification")

    candidate_path = output / "M5_exact_repair.ply"

    require(
        o3d.io.write_triangle_mesh(
            str(candidate_path), repaired
        ),
        "Mesh writing failed"
    )

    loaded = o3d.io.read_triangle_mesh(
        str(candidate_path)
    )

    require(
        np.allclose(
            np.asarray(loaded.vertices), rv,
            rtol=0, atol=1e-7
        ),
        "Saved vertex coordinates changed"
    )

    require(
        np.array_equal(
            np.asarray(loaded.triangles), rt
        ),
        "Saved triangle indices changed"
    )

    require(
        loaded.has_vertex_colors(),
        "Saved vertex colors missing"
    )

    mapping_path = output / "repair_mapping.npz"

    np.savez_compressed(
        mapping_path,
        retained_original_vertex_ids=unique_ids[referenced],
        retained_original_triangle_ids=retained_face_ids,
        original_vertex_to_repaired=compact_map[old_to_unique],
        triangle_component_labels=labels
    )

    for path, expected in pinned.items():
        require(
            sha256(path) == expected,
            f"Original artifact changed: {path}"
        )

    result = {
        "level": "16.5.4",
        "candidate": "M5_exact_repair",
        "parent": "M4_joint_support",
        "parent_summary_sha256": EXPECTED_HASH,
        "technical_status": "PASS",
        "duplicate_vertices_merged": int(merged_vertices),
        "merged_color_conflicts": color_conflicts,
        "zero_area_faces_removed": int(zero_removed),
        "duplicate_faces_removed": int(duplicate_removed),
        "topology": topology,
        "geometry": geometry,
        "cloud_rmse_change_from_m4_percent": rmse_change,
        "area_retention_from_m4_percent": area_retention,
        "component_count": len(component_rows),
        "component_removal": "NOT_RUN",
        "non_manifold_repair": "NOT_RUN",
        "self_intersection_check": "DEFERRED",
        "mesh_path": candidate_path.relative_to(ROOT).as_posix(),
        "mesh_sha256": sha256(candidate_path),
        "mapping_sha256": sha256(mapping_path),
        "component_csv_sha256": sha256(component_csv),
        "input_preservation": "PASS",
        "runtime_seconds": time.perf_counter() - start
    }

    result_path = output / "summary.json"

    write_json(result_path, result)

    print("\n===== LEVEL 16.5.4: PASS =====")
    print(f"Duplicate vertices merged: {merged_vertices}")
    print(f"Color conflicts: {color_conflicts}")
    print(f"Zero-area faces removed: {zero_removed}")
    print(f"Duplicate faces removed: {duplicate_removed}")

    print("\n===== TOPOLOGY =====")
    print(json.dumps(topology, indent=2))

    print("\n===== GEOMETRY =====")
    print(json.dumps(geometry, indent=2))

    print(f"RMSE change from M4: {rmse_change:+.6f}%")
    print(f"Area retention from M4: {area_retention:.6f}%")

    print("\n===== TOP 12 COMPONENTS =====")

    for row in component_rows[:12]:
        print(json.dumps(row))

    print(f"\nTotal components: {len(component_rows)}")
    print("Input preservation: PASS")
    print(f"Runtime: {result['runtime_seconds']:.3f} seconds")
    print(f"Run: {output.relative_to(ROOT)}")
    print(f"Summary SHA256: {sha256(result_path)}")


if __name__ == "__main__":
    main()
