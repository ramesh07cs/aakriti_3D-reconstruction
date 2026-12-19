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

PARENT = ROOT / (
    "runs/mesh-topology-repair-20261219-165345-601015/summary.json"
)

PARENT_HASH = (
    "036c89c9a9e40de4b26f6968899378997640ff0ff45015d0d9ed517107d0291c"
)

OPTIMIZATION = ROOT / (
    "runs/mesh-optimization-20261219-164231-398766/summary.json"
)

OPTIMIZATION_HASH = (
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


def extract_faces(mesh, mask):
    v = np.asarray(mesh.vertices)
    t = np.asarray(mesh.triangles)
    colors = np.asarray(mesh.vertex_colors)

    retained = t[mask]

    require(len(retained) > 0, "Empty candidate")

    vertex_ids = np.unique(retained)

    mapping = np.full(
        len(v), -1, dtype=np.int64
    )

    mapping[vertex_ids] = np.arange(len(vertex_ids))

    result = o3d.geometry.TriangleMesh()

    result.vertices = o3d.utility.Vector3dVector(
        v[vertex_ids]
    )

    result.triangles = o3d.utility.Vector3iVector(
        mapping[retained]
    )

    result.vertex_colors = (
        o3d.utility.Vector3dVector(colors[vertex_ids])
    )

    result.compute_vertex_normals()

    return result, vertex_ids


def repair_edges(mesh):
    v = np.asarray(mesh.vertices)
    t = np.asarray(mesh.triangles)

    areas = 0.5 * np.linalg.norm(
        np.cross(
            v[t[:, 1]] - v[t[:, 0]],
            v[t[:, 2]] - v[t[:, 0]]
        ),
        axis=1
    )

    edges = np.concatenate([
        t[:, [0, 1]],
        t[:, [1, 2]],
        t[:, [2, 0]]
    ])

    face_ids = np.tile(
        np.arange(len(t)), 3
    )

    edges = np.sort(edges, axis=1)

    _, inverse, counts = np.unique(
        edges,
        axis=0,
        return_inverse=True,
        return_counts=True
    )

    order = np.argsort(inverse, kind="stable")

    offsets = np.concatenate([
        [0], np.cumsum(counts)
    ])

    keep = np.ones(len(t), dtype=bool)

    for edge_id in np.flatnonzero(counts > 2):

        incident = face_ids[
            order[
                offsets[edge_id]:
                offsets[edge_id + 1]
            ]
        ]

        incident = np.unique(incident)
        active = incident[keep[incident]]

        if len(active) > 2:

            ranked = active[
                np.lexsort((active, areas[active]))
            ]

            rejected = ranked[:len(active) - 2]
            keep[rejected] = False

    repaired, vertex_ids = extract_faces(mesh, keep)

    return repaired, keep, vertex_ids


def main():
    start = time.perf_counter()

    print("\n[1/5] Verifying pinned inputs")

    pinned = {
        PARENT: PARENT_HASH,
        OPTIMIZATION: OPTIMIZATION_HASH,
        PILOT: PILOT_HASH
    }

    for path, expected in pinned.items():
        require(
            sha256(path) == expected,
            f"Summary hash mismatch: {path}"
        )

    parent = json.loads(
        PARENT.read_text(encoding="utf-8")
    )

    optimization = json.loads(
        OPTIMIZATION.read_text(encoding="utf-8")
    )

    pilot = json.loads(
        PILOT.read_text(encoding="utf-8")
    )

    raw = next(
        x for x in optimization["results"]
        if x["candidate"] == "M0_raw"
    )

    mesh_path = ROOT / parent["mesh_path"]
    cloud_path = ROOT / pilot["input"]

    config_path = ROOT / (
        "configs/level16_mesh_optimization_v1.json"
    )

    pinned.update({
        mesh_path: parent["mesh_sha256"],
        cloud_path: pilot["input_sha256"],
        config_path: optimization["config_sha256"]
    })

    for path, expected in pinned.items():
        require(
            sha256(path) == expected,
            f"Input hash mismatch: {path}"
        )

    config = json.loads(
        config_path.read_text(encoding="utf-8-sig")
    )

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    cloud = o3d.io.read_point_cloud(str(cloud_path))

    require(len(mesh.vertices) == 347979, "Vertex mismatch")
    require(len(mesh.triangles) == 694440, "Triangle mismatch")
    require(mesh.has_vertex_colors(), "Colors missing")

    points = np.asarray(cloud.points)

    require(len(points) == 633059, "Point count mismatch")

    tree = cKDTree(points)

    run = ROOT / "runs" / (
        "mesh-component-repair-" +
        datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )

    run.mkdir(parents=True, exist_ok=False)

    print("\n[2/5] Repairing non-manifold edges")

    m6a, keep_a, ids_a = repair_edges(mesh)

    print(
        f"Faces removed: {np.count_nonzero(~keep_a)}"
    )

    print("\n[3/5] Creating dominant-component candidate")

    labels, counts, areas = (
        m6a.cluster_connected_triangles()
    )

    labels = np.asarray(labels)
    counts = np.asarray(counts)

    largest = int(np.argmax(counts))

    keep_b = labels == largest

    m6b, ids_b = extract_faces(m6a, keep_b)

    parent_faces_a = np.flatnonzero(keep_a)

    print(
        f"Additional faces removed: "
        f"{np.count_nonzero(~keep_b)}"
    )

    candidates = [
        (
            "M6A_edge_repair",
            m6a,
            ids_a,
            parent_faces_a
        ),
        (
            "M6B_dominant_component",
            m6b,
            ids_a[ids_b],
            parent_faces_a[keep_b]
        )
    ]

    print("\n[4/5] Evaluating candidates")

    results = []

    raw_supported_area = (
        raw["topology"]["surface_area"]
        * (
            1 - raw["geometry"][
                "unsupported_surface_percent"
            ] / 100
        )
    )

    for name, candidate, vertex_ids, face_ids in candidates:

        print(f"\n===== {name} =====", flush=True)

        topology = topology_metrics(
            candidate,
            config["near_zero_area_threshold"]
        )

        require(
            topology["non_manifold_edges"] == 0,
            f"Non-manifold edges remain: {name}"
        )

        require(
            topology["duplicate_vertices"] == 0
            and topology["duplicate_triangles"] == 0
            and topology["zero_area_triangles"] == 0,
            f"Previously repaired defects reappeared: {name}"
        )

        topology["vertex_manifold"] = (
            candidate.is_vertex_manifold()
        )

        topology["orientable"] = (
            candidate.is_orientable()
        )

        topology["edge_manifold_allow_boundary"] = (
            topology["non_manifold_edges"] == 0
        )

        topology["watertight"] = (
            False
            if topology["boundary_edges"] > 0
            or not topology["vertex_manifold"]
            else "NOT_ESTABLISHED"
        )

        geometry = evaluate_geometry(
            candidate, points, tree, config
        )

        area = topology["surface_area"]

        unsupported_area = (
            area * geometry["unsupported_surface_percent"]
            / 100
        )

        supported_retention = (
            100 * (area - unsupported_area)
            / raw_supported_area
        )

        rmse_change = 100 * (
            geometry["cloud_to_mesh"]["rmse"]
            / parent["geometry"]["cloud_to_mesh"]["rmse"]
            - 1
        )

        p95_change = 100 * (
            geometry["cloud_to_mesh"]["p95"]
            / parent["geometry"]["cloud_to_mesh"]["p95"]
            - 1
        )

        coverage_change = (
            geometry["cloud_coverage_percent"]
            - parent["geometry"]["cloud_coverage_percent"]
        )

        output = run / f"{name}.ply"

        require(
            o3d.io.write_triangle_mesh(
                str(output), candidate
            ),
            f"Mesh writing failed: {name}"
        )

        loaded = o3d.io.read_triangle_mesh(str(output))

        require(
            np.allclose(
                np.asarray(loaded.vertices),
                np.asarray(candidate.vertices),
                rtol=0, atol=1e-7
            ),
            "Saved vertices changed"
        )

        require(
            np.array_equal(
                np.asarray(loaded.triangles),
                np.asarray(candidate.triangles)
            ),
            "Saved triangles changed"
        )

        require(
            loaded.has_vertex_colors(),
            "Saved colors missing"
        )

        mapping_path = run / f"{name}_mapping.npz"

        np.savez_compressed(
            mapping_path,
            retained_m5_vertex_ids=vertex_ids,
            retained_m5_triangle_ids=face_ids
        )

        result = {
            "candidate": name,
            "topology": topology,
            "geometry": geometry,
            "removed_triangles_from_m5": int(
                len(mesh.triangles) - len(candidate.triangles)
            ),
            "area_retention_from_m5_percent": (
                100 * area / parent["topology"]["surface_area"]
            ),
            "cloud_rmse_change_from_m5_percent": rmse_change,
            "cloud_p95_change_from_m5_percent": p95_change,
            "coverage_change_percentage_points": coverage_change,
            "estimated_unsupported_area": unsupported_area,
            "estimated_supported_area_retention_from_raw_percent": (
                supported_retention
            ),
            "mesh_path": output.relative_to(ROOT).as_posix(),
            "mesh_sha256": sha256(output),
            "mapping_sha256": sha256(mapping_path),
            "visual_assessment": "PENDING"
        }

        write_json(run / f"{name}.json", result)
        results.append(result)

        print(json.dumps(result, indent=2), flush=True)

    print("\n[5/5] Verifying input preservation")

    for path, expected in pinned.items():
        require(
            sha256(path) == expected,
            f"Original artifact changed: {path}"
        )

    summary = {
        "level": "16.5.5",
        "technical_status": "PASS",
        "parent_summary_sha256": PARENT_HASH,
        "optimization_summary_sha256": OPTIMIZATION_HASH,
        "results": results,
        "input_preservation": "PASS",
        "self_intersection_check": "NOT_EVALUATED",
        "global_outward_orientation": "NOT_ESTABLISHED",
        "final_candidate": "NOT_SELECTED",
        "runtime_seconds": time.perf_counter() - start
    }

    summary_path = run / "summary.json"

    write_json(summary_path, summary)

    print("\n===== LEVEL 16.5.5: PASS =====")

    for result in results:
        print(json.dumps(result, indent=2))

    print("Input preservation: PASS")
    print(f"Runtime: {summary['runtime_seconds']:.3f} seconds")
    print(f"Run: {run.relative_to(ROOT)}")
    print(f"Summary SHA256: {sha256(summary_path)}")


if __name__ == "__main__":
    main()
