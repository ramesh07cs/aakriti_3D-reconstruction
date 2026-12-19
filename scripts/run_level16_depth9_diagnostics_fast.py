import hashlib
import json
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]

PILOT = ROOT / "runs/mesh-poisson-depth9-20261219-161137-938825"

EXPECTED_SUMMARY = "49994efa26914b70dca1c0586bbce40fda4035353d3c310d254691e8330d4785"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def statistics(values):
    values = np.asarray(values)
    return {
        "min": float(values.min()),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "rmse": float(np.sqrt(np.mean(values ** 2))),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max())
    }


def main():
    start = time.perf_counter()

    print("\n[1/6] Verifying pinned reconstruction")

    summary_path = PILOT / "summary.json"

    require(
        sha256(summary_path) == EXPECTED_SUMMARY,
        "Pilot summary hash mismatch"
    )

    pilot = json.loads(summary_path.read_text(encoding="utf-8"))

    mesh_path = PILOT / "raw_mesh.ply"
    density_path = PILOT / "vertex_densities.npy"
    cloud_path = ROOT / pilot["input"]

    pinned = {
        mesh_path: pilot["raw_mesh_sha256"],
        density_path: pilot["densities_sha256"],
        cloud_path: pilot["input_sha256"],
        summary_path: EXPECTED_SUMMARY
    }

    for path, expected in pinned.items():
        require(
            sha256(path) == expected,
            f"Hash mismatch: {path}"
        )

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    cloud = o3d.io.read_point_cloud(str(cloud_path))
    densities = np.load(density_path, allow_pickle=False)

    v = np.asarray(mesh.vertices)
    t = np.asarray(mesh.triangles)
    p = np.asarray(cloud.points)

    require(len(v) == 351691, "Vertex count mismatch")
    require(len(t) == 703162, "Triangle count mismatch")
    require(len(p) == 633059, "Point count mismatch")
    require(len(densities) == len(v), "Density count mismatch")
    require(np.isfinite(v).all(), "Invalid vertices")
    require(np.isfinite(densities).all(), "Invalid densities")
    require(
        t.min() >= 0 and t.max() < len(v),
        "Invalid triangle indices"
    )

    run = ROOT / "runs" / (
        "mesh-depth9-diagnostics-fast-" +
        datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    run.mkdir(parents=True, exist_ok=False)

    print("\n[2/6] Analyzing mesh geometry")

    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]

    areas = 0.5 * np.linalg.norm(
        np.cross(b - a, c - a),
        axis=1
    )

    edges = np.concatenate([
        t[:, [0, 1]],
        t[:, [1, 2]],
        t[:, [2, 0]]
    ])

    edges = np.sort(edges, axis=1)

    unique_edges, counts = np.unique(
        edges, axis=0, return_counts=True
    )

    lengths = np.linalg.norm(
        v[unique_edges[:, 0]] -
        v[unique_edges[:, 1]],
        axis=1
    )

    topology = {
        "vertices": len(v),
        "triangles": len(t),
        "unique_edges": len(unique_edges),
        "duplicate_vertices": int(
            len(v) - len(np.unique(v, axis=0))
        ),
        "duplicate_triangles": int(
            len(t) - len(
                np.unique(np.sort(t, axis=1), axis=0)
            )
        ),
        "unreferenced_vertices": int(
            len(v) - len(np.unique(t))
        ),
        "zero_area_triangles": int(
            np.count_nonzero(areas == 0)
        ),
        "near_zero_area_triangles": int(
            np.count_nonzero(areas <= 1e-12)
        ),
        "boundary_edges": int(
            np.count_nonzero(counts == 1)
        ),
        "non_manifold_edges": int(
            np.count_nonzero(counts > 2)
        ),
        "surface_area": float(areas.sum()),
        "edge_length_statistics": statistics(lengths),
        "triangle_area_statistics": statistics(areas)
    }

    print("\n[3/6] Analyzing connectivity and topology")

    labels, component_counts, component_areas = (
        mesh.cluster_connected_triangles()
    )

    labels = np.asarray(labels)
    component_counts = np.asarray(component_counts)
    component_areas = np.asarray(component_areas)

    def timed_check(name, function):
        print(f"  Running {name}...", flush=True)
        check_start = time.perf_counter()
        value = function()
        elapsed = time.perf_counter() - check_start
        print(f"  {name}: {value} ({elapsed:.3f}s)", flush=True)
        return value

    edge_manifold = bool(
        topology["non_manifold_edges"] == 0
    )

    vertex_manifold = timed_check(
        "Vertex manifold check",
        mesh.is_vertex_manifold
    )

    orientable = timed_check(
        "Orientability check",
        mesh.is_orientable
    )

    if (
        topology["boundary_edges"] > 0
        or not edge_manifold
        or not vertex_manifold
    ):
        watertight = False
    else:
        watertight = "NOT_ESTABLISHED"

    topology.update({
        "components": len(component_counts),
        "largest_component_triangles": int(
            component_counts.max()
        ),
        "largest_component_percent": float(
            100 * component_counts.max() / len(t)
        ),
        "edge_manifold_allow_boundary": edge_manifold,
        "vertex_manifold": vertex_manifold,
        "orientable": orientable,
        "self_intersecting": "NOT_EVALUATED",
        "watertight": watertight,
        "self_intersection_check": "DEFERRED_TO_FINAL_AUDIT"
    })

    (run / "topology_checkpoint.json").write_text(
        json.dumps(topology, indent=2),
        encoding="utf-8"
    )

    print("  Topology checkpoint saved", flush=True)

    np.savez_compressed(
        run / "components.npz",
        triangle_labels=labels,
        triangle_counts=component_counts,
        surface_areas=component_areas
    )

    print("\n[4/6] Measuring cloud-to-mesh distance")

    scene = o3d.t.geometry.RaycastingScene(nthreads=4)

    scene.add_triangles(
        o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    )

    distances = []

    for i in range(0, len(p), 50000):
        query = o3d.core.Tensor(
            p[i:i + 50000].astype(np.float32)
        )

        distances.append(
            scene.compute_distance(
                query, nthreads=4
            ).numpy()
        )

    cloud_to_mesh = np.concatenate(distances)

    require(
        np.isfinite(cloud_to_mesh).all(),
        "Invalid cloud-to-mesh distances"
    )

    print("\n[5/6] Measuring mesh-to-cloud support")

    sample_count = 100000
    rng = np.random.default_rng(42)

    require(areas.sum() > 0, "Invalid mesh surface area")

    selected = rng.choice(
        len(t),
        size=sample_count,
        p=areas / areas.sum()
    )

    r1 = np.sqrt(rng.random(sample_count))
    r2 = rng.random(sample_count)

    samples = (
        (1 - r1)[:, None] * a[selected]
        + (r1 * (1 - r2))[:, None] * b[selected]
        + (r1 * r2)[:, None] * c[selected]
    )

    tree = cKDTree(p)

    mesh_to_cloud, _ = tree.query(samples, workers=4)
    vertex_to_cloud, _ = tree.query(v, workers=4)

    density_percentiles = {
        str(q): float(np.percentile(densities, q))
        for q in [0, 1, 5, 10, 25, 50, 75, 95, 100]
    }

    np.savez_compressed(
        run / "distance_measurements.npz",
        cloud_to_mesh=cloud_to_mesh,
        mesh_sample_points=samples,
        mesh_to_cloud=mesh_to_cloud,
        vertex_to_cloud=vertex_to_cloud
    )

    print("\n[6/6] Verifying artifact preservation")

    for path, expected in pinned.items():
        require(
            sha256(path) == expected,
            f"Original artifact changed: {path}"
        )

    result = {
        "level": "16.4.2",
        "object": "Buddha-S01",
        "technical_status": "PASS",
        "pilot_run": PILOT.relative_to(ROOT).as_posix(),
        "pilot_summary_sha256": EXPECTED_SUMMARY,
        "topology": topology,
        "density_percentiles": density_percentiles,
        "cloud_to_mesh": statistics(cloud_to_mesh),
        "mesh_to_cloud": statistics(mesh_to_cloud),
        "vertex_to_cloud": statistics(vertex_to_cloud),
        "mesh_surface_samples": sample_count,
        "sampling_seed": 42,
        "distance_units": "normalized reconstruction units",
        "near_zero_area_threshold": 1e-12,
        "input_preservation": "PASS",
        "visual_assessment": "PENDING",
        "absolute_accuracy": "NOT_ESTABLISHED",
        "runtime_seconds": time.perf_counter() - start
    }

    output = run / "summary.json"

    output.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    print("\n===== LEVEL 16.4.2 OPTIMIZED DIAGNOSTICS: PASS =====")

    for key, value in topology.items():
        print(f"{key}: {value}")

    print("\n===== DENSITY PERCENTILES =====")
    print(json.dumps(density_percentiles, indent=2))

    print("\n===== CLOUD TO MESH =====")
    print(json.dumps(result["cloud_to_mesh"], indent=2))

    print("\n===== MESH TO CLOUD =====")
    print(json.dumps(result["mesh_to_cloud"], indent=2))

    print("\nInput preservation: PASS")
    print(f"Runtime: {result['runtime_seconds']:.3f} seconds")
    print(f"Run: {run.relative_to(ROOT)}")
    print(f"Summary SHA256: {sha256(output)}")


if __name__ == "__main__":
    main()

