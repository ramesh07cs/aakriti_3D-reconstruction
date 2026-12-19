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
    build_removal_masks,
    trim_mesh,
    topology_metrics,
    evaluate_geometry
)

PILOT = ROOT / (
    "runs/mesh-poisson-depth9-20261219-161137-938825"
)

DIAGNOSTICS = ROOT / (
    "runs/mesh-depth9-diagnostics-fast-20261219-163400-837843"
)

PILOT_HASH = (
    "49994efa26914b70dca1c0586bbce40fda4035353d3c310d254691e8330d4785"
)

DIAGNOSTICS_HASH = (
    "cfe50f74128af8f5a545dc21ec04e1790680ba541a6bdd353ea196e5fc566266"
)

CONFIG_PATH = ROOT / (
    "configs/level16_mesh_optimization_v1.json"
)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)

    return h.hexdigest()


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2),
        encoding="utf-8"
    )


def main():
    start = time.perf_counter()

    print("\n[1/5] Verifying pinned inputs")

    pilot_path = PILOT / "summary.json"
    diagnostic_path = DIAGNOSTICS / "summary.json"

    require(
        sha256(pilot_path) == PILOT_HASH,
        "Poisson summary hash mismatch"
    )

    require(
        sha256(diagnostic_path) == DIAGNOSTICS_HASH,
        "Diagnostics summary hash mismatch"
    )

    pilot = json.loads(
        pilot_path.read_text(encoding="utf-8")
    )

    diagnostics = json.loads(
        diagnostic_path.read_text(encoding="utf-8")
    )

    config = json.loads(
        CONFIG_PATH.read_text(encoding="utf-8-sig")
    )

    require(
        diagnostics["pilot_summary_sha256"] == PILOT_HASH,
        "Diagnostics provenance mismatch"
    )

    require(
        pilot["parameters"]["depth"] == 9,
        "Unexpected Poisson depth"
    )

    mesh_path = PILOT / "raw_mesh.ply"
    density_path = PILOT / "vertex_densities.npy"
    cloud_path = ROOT / pilot["input"]

    pinned = {
        pilot_path: PILOT_HASH,
        diagnostic_path: DIAGNOSTICS_HASH,
        mesh_path: pilot["raw_mesh_sha256"],
        density_path: pilot["densities_sha256"],
        cloud_path: pilot["input_sha256"],
        CONFIG_PATH: sha256(CONFIG_PATH)
    }

    for path, expected in pinned.items():
        require(
            sha256(path) == expected,
            f"Hash mismatch: {path}"
        )

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    cloud = o3d.io.read_point_cloud(str(cloud_path))

    points = np.asarray(cloud.points)
    vertices = np.asarray(mesh.vertices)
    densities = np.load(
        density_path, allow_pickle=False
    )

    require(len(points) == 633059, "Point count mismatch")
    require(len(vertices) == 351691, "Vertex count mismatch")
    require(
        len(mesh.triangles) == 703162,
        "Triangle count mismatch"
    )
    require(mesh.has_vertex_colors(), "Missing colors")
    require(
        densities.shape == (len(vertices),),
        "Density shape mismatch"
    )
    require(
        np.isfinite(densities).all(),
        "Invalid density values"
    )

    print("\n[2/5] Computing vertex support distances")

    tree = cKDTree(points)

    vertex_distances, _ = tree.query(
        vertices,
        workers=config["cpu_threads"]
    )

    require(
        np.isfinite(vertex_distances).all(),
        "Invalid vertex distances"
    )

    # Independently verify the earlier distance archive.
    with np.load(
        DIAGNOSTICS / "distance_measurements.npz",
        allow_pickle=False
    ) as previous:

        require(
            np.allclose(
                previous["vertex_to_cloud"],
                vertex_distances,
                rtol=0,
                atol=1e-12
            ),
            "Previous vertex distances disagree"
        )

    masks, thresholds = build_removal_masks(
        densities, vertex_distances, config
    )

    run = ROOT / "runs" / (
        "mesh-optimization-" +
        datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )

    run.mkdir(parents=True, exist_ok=False)

    candidates_dir = run / "candidates"
    metrics_dir = run / "metrics"

    candidates_dir.mkdir()
    metrics_dir.mkdir()

    write_json(run / "config.json", config)

    results = []
    baseline = None

    print("\n[3/5] Generating and evaluating candidates")

    for name, mask in masks.items():
        candidate_start = time.perf_counter()

        print(f"\n===== {name} =====", flush=True)
        print(
            f"Flagged vertices: {mask.sum():,}",
            flush=True
        )

        if name == "M0_raw":
            candidate = mesh
            retained_ids = np.arange(len(vertices))
            keep_faces = np.ones(
                len(mesh.triangles), dtype=bool
            )
        else:
            candidate, retained_ids, keep_faces = (
                trim_mesh(mesh, mask)
            )

        topology = topology_metrics(
            candidate,
            config["near_zero_area_threshold"]
        )

        print("  Topology metrics completed", flush=True)

        geometry = evaluate_geometry(
            candidate, points, tree, config
        )

        print("  Distance metrics completed", flush=True)

        result = {
            "candidate": name,
            "thresholds": thresholds[name],
            "flagged_vertices": int(mask.sum()),
            "removed_vertices": int(
                len(vertices) - len(retained_ids)
            ),
            "removed_triangles": int(
                len(mesh.triangles)
                - len(candidate.triangles)
            ),
            "topology": topology,
            "geometry": geometry,
            "estimated_unsupported_area": (
                topology["surface_area"]
                * geometry["unsupported_surface_percent"]
                / 100
            )
        }

        if name == "M0_raw":
            baseline = result

            for direction in [
                "cloud_to_mesh", "mesh_to_cloud"
            ]:
                for metric in ["rmse", "p95"]:
                    require(
                        np.isclose(
                            geometry[direction][metric],
                            diagnostics[direction][metric],
                            rtol=1e-5,
                            atol=1e-9
                        ),
                        f"Baseline disagreement: {direction}/{metric}"
                    )

            result["mesh_path"] = (
                mesh_path.relative_to(ROOT).as_posix()
            )

            result["mesh_sha256"] = sha256(mesh_path)

        else:
            output = candidates_dir / f"{name}.ply"

            require(
                o3d.io.write_triangle_mesh(
                    str(output), candidate
                ),
                "Candidate writing failed"
            )

            loaded = o3d.io.read_triangle_mesh(str(output))

            require(
                np.allclose(
                    np.asarray(loaded.vertices),
                    np.asarray(candidate.vertices),
                    rtol=0, atol=1e-7
                ),
                "Saved vertex coordinates changed"
            )

            require(
                np.array_equal(
                    np.asarray(loaded.triangles),
                    np.asarray(candidate.triangles)
                ),
                "Saved triangle indices changed"
            )

            require(
                loaded.has_vertex_colors(),
                "Saved vertex colors missing"
            )

            result["mesh_path"] = (
                output.relative_to(ROOT).as_posix()
            )

            result["mesh_sha256"] = sha256(output)

            mapping_path = (
                candidates_dir / f"{name}_mapping.npz"
            )

            np.savez_compressed(
                mapping_path,
                removal_mask=mask,
                retained_vertex_ids=retained_ids,
                retained_triangle_mask=keep_faces
            )

            result["mapping_sha256"] = sha256(
                mapping_path
            )

        bg = baseline["geometry"]
        bt = baseline["topology"]

        rmse_change = 100 * (
            geometry["cloud_to_mesh"]["rmse"]
            / bg["cloud_to_mesh"]["rmse"] - 1
        )

        p95_change = 100 * (
            geometry["cloud_to_mesh"]["p95"]
            / bg["cloud_to_mesh"]["p95"] - 1
        )

        area_retention = (
            100 * topology["surface_area"]
            / bt["surface_area"]
        )

        constraints = {
            "cloud_rmse": (
                rmse_change <= config[
                    "maximum_cloud_rmse_increase_percent"
                ]
            ),
            "cloud_p95": (
                p95_change <= config[
                    "maximum_cloud_p95_increase_percent"
                ]
            ),
            "surface_area": (
                area_retention >= config[
                    "minimum_surface_area_retention_percent"
                ]
            )
        }

        result.update({
            "cloud_rmse_change_percent": rmse_change,
            "cloud_p95_change_percent": p95_change,
            "surface_area_retention_percent": area_retention,
            "constraints": constraints,
            "constraints_pass": all(constraints.values()),
            "visual_assessment": "PENDING",
            "runtime_seconds": (
                time.perf_counter() - candidate_start
            )
        })

        write_json(
            metrics_dir / f"{name}.json",
            result
        )

        results.append(result)

        print(f"  Vertices: {topology['vertices']:,}")
        print(f"  Triangles: {topology['triangles']:,}")
        print(
            f"  Area retention: {area_retention:.3f}%"
        )
        print(
            f"  Cloud RMSE change: {rmse_change:+.3f}%"
        )
        print(
            "  Mesh-to-cloud RMSE: "
            f"{geometry['mesh_to_cloud']['rmse']:.9f}"
        )
        print(
            "  Unsupported surface: "
            f"{geometry['unsupported_surface_percent']:.3f}%"
        )
        print(
            f"  Constraints: {result['constraints_pass']}"
        )

    print("\n[4/5] Writing comparison table")

    rows = []

    for result in results:
        t = result["topology"]
        g = result["geometry"]

        rows.append({
            "candidate": result["candidate"],
            "flagged_vertices": result["flagged_vertices"],
            "vertices": t["vertices"],
            "triangles": t["triangles"],
            "components": t["components"],
            "boundary_edges": t["boundary_edges"],
            "non_manifold_edges": t["non_manifold_edges"],
            "area_retention_percent": (
                result["surface_area_retention_percent"]
            ),
            "cloud_rmse": g["cloud_to_mesh"]["rmse"],
            "cloud_p95": g["cloud_to_mesh"]["p95"],
            "mesh_rmse": g["mesh_to_cloud"]["rmse"],
            "mesh_p95": g["mesh_to_cloud"]["p95"],
            "coverage_percent": g["cloud_coverage_percent"],
            "unsupported_percent": (
                g["unsupported_surface_percent"]
            ),
            "estimated_unsupported_area": (
                result["estimated_unsupported_area"]
            ),
            "constraints_pass": result["constraints_pass"]
        })

    csv_path = run / "comparison.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n[5/5] Verifying input preservation")

    for path, expected in pinned.items():
        require(
            sha256(path) == expected,
            f"Original artifact changed: {path}"
        )

    summary = {
        "level": "16.5.2",
        "object": "Buddha-S01",
        "branch": "hybrid",
        "technical_status": "PASS",
        "pilot_summary_sha256": PILOT_HASH,
        "diagnostics_summary_sha256": DIAGNOSTICS_HASH,
        "config_sha256": sha256(CONFIG_PATH),
        "runner_sha256": sha256(Path(__file__)),
        "module_sha256": sha256(
            ROOT / "src/aakriti/mesh_optimization.py"
        ),
        "candidate_count": len(results),
        "comparison_sha256": sha256(csv_path),
        "results": results,
        "input_preservation": "PASS",
        "final_candidate": "NOT_SELECTED",
        "self_intersection_check": "DEFERRED",
        "absolute_accuracy": "NOT_ESTABLISHED",
        "runtime_seconds": time.perf_counter() - start
    }

    output = run / "summary.json"

    write_json(output, summary)

    print("\n===== LEVEL 16.5.2: PASS =====")

    for row in rows:
        print(json.dumps(row))

    print(f"\nCandidates evaluated: {len(results)}")
    print("Input preservation: PASS")
    print("Final candidate: NOT_SELECTED")
    print(
        f"Runtime: {summary['runtime_seconds']:.3f} seconds"
    )
    print(f"Run: {run.relative_to(ROOT)}")
    print(f"Summary SHA256: {sha256(output)}")


if __name__ == "__main__":
    main()
