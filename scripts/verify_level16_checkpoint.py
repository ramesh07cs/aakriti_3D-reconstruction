import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d

START = time.perf_counter()
ROOT = Path.cwd()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def verify(relative, expected):
    path = ROOT / relative
    require(path.is_file(), f"Missing: {relative}")
    require(sha256(path) == expected,
            f"Hash mismatch: {relative}")
    return path

checkpoints = [
    (
        "mesh-inputs-20261219-155104-084769",
        "6a947042619b13f6e2dfc96892167cacbfe5ba935b70a4021124bf486486198c"
    ),
    (
        "mesh-poisson-pilot-20261219-155905-799081",
        "d233c43a1fb6be49dc3ebb17561a33b2eb6141c5ffa07506d53d39bcadd92617"
    ),
    (
        "mesh-diagnostics-20261219-160141-199541",
        "eb76954948489d9b4497b8c806295125ff5de2ee0f65973443fec4200082476d"
    ),
    (
        "mesh-poisson-depth9-20261219-161137-938825",
        "49994efa26914b70dca1c0586bbce40fda4035353d3c310d254691e8330d4785"
    ),
    (
        "mesh-depth9-diagnostics-fast-20261219-163400-837843",
        "cfe50f74128af8f5a545dc21ec04e1790680ba541a6bdd353ea196e5fc566266"
    ),
    (
        "mesh-optimization-20261219-164231-398766",
        "bf03571473d7e6a70908cda0f54514ec34ff2320614a0e67d4c864ee9e20f9af"
    ),
    (
        "mesh-topology-repair-20261219-165345-601015",
        "036c89c9a9e40de4b26f6968899378997640ff0ff45015d0d9ed517107d0291c"
    ),
    (
        "mesh-component-repair-20261219-165606-393971",
        "7fc5c593da90f00578fb7d32f8a13d89cb1132a16f16a310b09946263bf731eb"
    ),
    (
        "mesh-selection-20261219-170653-030185",
        "e871f31bbc2f5677d4643c3ece7f9531227eab30d1d31ae569f07e1dd676f0bd"
    )
]

inputs = {
    "runs/point-cloud-normals-20261219-143948-701968/full_resolution.ply":
        "27948d0870989aa9fb605b94779bd8df0193d84e63a61d2751724aa5c42ae8e6",
    "runs/point-cloud-normals-20261219-143948-701968/voxel_downsampled.ply":
        "b0f7ab9d41bd6076a21ce16e6ca3d5647ea233c7b0d6de3150a73c46aacd2618",
    "runs/point-cloud-audit-20261219-153605-290294/summary.json":
        "7be429be607ce15aca01b09c573c8722d4bf9789fe5f9fbf951ce00ef02ffffe"
}

pinned = dict(inputs)

print("[1/5] Verifying experiment summaries", flush=True)

for name, digest in checkpoints:
    relative = f"runs/{name}/summary.json"
    path = verify(relative, digest)

    with path.open(encoding="utf-8-sig") as f:
        json.load(f)

    pinned[relative] = digest
    print(f"PASS: {name}")

print("\n[2/5] Verifying Level 15 inputs", flush=True)

for relative, digest in inputs.items():
    verify(relative, digest)
    print(f"PASS: {Path(relative).name}")

selection_path = (
    ROOT / "runs" / checkpoints[-1][0] / "summary.json"
)

selection = json.loads(
    selection_path.read_text(encoding="utf-8-sig")
)

require(
    selection["selected_candidate"] == "M6A_edge_repair",
    "Incorrect primary candidate"
)

require(
    selection["demonstration_candidate"] ==
    "M6B_dominant_component",
    "Incorrect demonstration candidate"
)

require(
    selection["original_area_retention_constraint"] == "FAIL",
    "Original constraint failure not preserved"
)

require(
    selection["selection_exception"] == "DOCUMENTED",
    "Selection exception missing"
)

require(
    selection["visual_assessment"] == "CONDITIONAL_PASS",
    "Visual assessment mismatch"
)

expected = {
    "M6A_edge_repair": {
        "vertices": 347979,
        "triangles": 694402,
        "boundary_edges": 1474,
        "components": 77,
        "non_manifold_vertices": 21,
        "near_zero_area_triangles": 104,
        "sha256": "f4512aa1a8d743138585371dafff603d90c66f7cde36be600ced3879d1a3ac79"
    },
    "M6B_dominant_component": {
        "vertices": 344687,
        "triangles": 688402,
        "boundary_edges": 1140,
        "components": 1,
        "near_zero_area_triangles": 102,
        "sha256": "3a3bc69b1e4255fa27c4c6ca4f58eb8fe7ff71d170de8b42cedb8a72d7f2a72e"
    }
}

print("\n[3/5] Independently auditing meshes", flush=True)

results = {}

for name, spec in expected.items():

    print(f"\n===== {name} =====", flush=True)

    record = selection["candidates"][name]

    require(
        record["sha256"] == spec["sha256"],
        "Selection hash mismatch"
    )

    path = verify(record["path"], spec["sha256"])
    pinned[record["path"]] = spec["sha256"]

    mesh = o3d.io.read_triangle_mesh(str(path))

    v = np.asarray(mesh.vertices)
    t = np.asarray(mesh.triangles).astype(np.int64)
    c = np.asarray(mesh.vertex_colors)

    require(len(v) == spec["vertices"],
            "Vertex count mismatch")

    require(len(t) == spec["triangles"],
            "Triangle count mismatch")

    require(np.isfinite(v).all(),
            "Non-finite coordinates")

    require(t.min() >= 0 and t.max() < len(v),
            "Invalid triangle indices")

    require(c.shape == v.shape,
            "Missing or invalid vertex colors")

    require(np.isfinite(c).all(),
            "Non-finite colors")

    require(c.min() >= 0 and c.max() <= 1,
            "Invalid RGB range")

    print("Geometry and colors: PASS", flush=True)

    duplicate_vertices = (
        len(v) - len(np.unique(v, axis=0))
    )

    canonical_faces = np.sort(t, axis=1)

    duplicate_faces = (
        len(t) - len(np.unique(canonical_faces, axis=0))
    )

    a = v[t[:, 1]] - v[t[:, 0]]
    b = v[t[:, 2]] - v[t[:, 0]]

    areas = 0.5 * np.linalg.norm(
        np.cross(a, b), axis=1
    )

    zero_area = int(np.count_nonzero(areas == 0))

    near_zero = int(np.count_nonzero(
        (areas > 0) & (areas < 1e-12)
    ))

    require(duplicate_vertices == 0,
            "Duplicate vertices found")

    require(duplicate_faces == 0,
            "Duplicate faces found")

    require(zero_area == 0,
            "Zero-area faces found")

    require(
        near_zero == spec["near_zero_area_triangles"],
        "Near-zero area count mismatch"
    )

    print("Duplicate and degenerate face checks: PASS",
          flush=True)

    edges = np.concatenate([
        t[:, [0, 1]],
        t[:, [1, 2]],
        t[:, [2, 0]]
    ], axis=0)

    edges.sort(axis=1)

    # Encode each undirected edge as one integer.
    keys = edges[:, 0] * len(v) + edges[:, 1]

    _, counts = np.unique(
        keys, return_counts=True
    )

    boundary = int(np.count_nonzero(counts == 1))
    non_manifold = int(np.count_nonzero(counts > 2))

    require(boundary == spec["boundary_edges"],
            "Boundary edge count mismatch")

    require(non_manifold == 0,
            "Non-manifold edges found")

    print("Edge checks: PASS", flush=True)

    labels, sizes, component_areas = (
        mesh.cluster_connected_triangles()
    )

    sizes = np.asarray(sizes)

    require(len(sizes) == spec["components"],
            "Component count mismatch")

    print("Connectivity checks: PASS", flush=True)

    bad_vertices = np.asarray(
        mesh.get_non_manifold_vertices()
    )

    if "non_manifold_vertices" in spec:
        require(
            len(bad_vertices) ==
            spec["non_manifold_vertices"],
            "Non-manifold vertex count mismatch"
        )

    result = {
        "path": record["path"],
        "sha256": spec["sha256"],
        "vertices": len(v),
        "triangles": len(t),
        "vertex_colors": True,
        "finite_colors": True,
        "color_min": float(c.min()),
        "color_max": float(c.max()),
        "duplicate_vertices": duplicate_vertices,
        "duplicate_triangles": duplicate_faces,
        "zero_area_triangles": zero_area,
        "near_zero_area_triangles": near_zero,
        "surface_area": float(areas.sum()),
        "boundary_edges": boundary,
        "non_manifold_edges": non_manifold,
        "non_manifold_vertices": len(bad_vertices),
        "vertex_manifold": len(bad_vertices) == 0,
        "components": len(sizes),
        "largest_component_triangles": int(sizes.max()),
        "watertight": False,
        "self_intersection": "NOT_EVALUATED",
        "visual_assessment": "CONDITIONAL_PASS",
        "integrity": "PASS"
    }

    results[name] = result

    print(json.dumps(result, indent=2), flush=True)

    del mesh, v, t, c, edges, keys, counts
    del canonical_faces, areas, a, b

print("\n[4/5] Rechecking input preservation", flush=True)

for relative, digest in pinned.items():
    verify(relative, digest)

print("All pinned files unchanged: PASS")

print("\n[5/5] Saving independent audit", flush=True)

stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")

run = ROOT / "runs" / f"mesh-audit-{stamp}"
run.mkdir(parents=True, exist_ok=False)

summary = {
    "level": "16.8",
    "object": "Buddha-S01",
    "branch": "hybrid",
    "status": "PASS",
    "audit_scope": "pinned summaries and selected mesh integrity",
    "open3d_version": o3d.__version__,
    "experiment_summaries_verified": len(checkpoints),
    "pinned_files_verified": len(pinned),
    "selected_candidate": selection["selected_candidate"],
    "demonstration_candidate":
        selection["demonstration_candidate"],
    "candidates": results,
    "pinned_files": pinned,
    "original_area_retention_constraint": "FAIL",
    "selection_exception": "DOCUMENTED",
    "visual_assessment": "CONDITIONAL_PASS",
    "input_preservation": "PASS",
    "self_intersection_check": "DEFERRED_TO_LEVEL_17",
    "absolute_accuracy": "NOT_ESTABLISHED",
    "surface_completeness": "NOT_ESTABLISHED",
    "physical_scale": "NOT_ESTABLISHED",
    "script_sha256": sha256(Path(__file__)),
    "runtime_seconds": time.perf_counter() - START
}

output = run / "summary.json"

output.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n===== LEVEL 16.8 INDEPENDENT AUDIT: PASS =====")
print("Experiment summaries verified:", len(checkpoints))
print("Pinned files verified:", len(pinned))
print("Selected meshes audited:", len(results))
print("Primary research mesh: M6A_edge_repair")
print("Secondary mesh: M6B_dominant_component")
print("Geometry integrity: PASS")
print("Vertex colors: PASS")
print("Non-manifold edges: 0 in both meshes")
print("Primary non-manifold vertices: 21")
print("Visual assessment: CONDITIONAL_PASS")
print("Original area constraint: FAIL")
print("Selection exception: DOCUMENTED")
print("Self-intersection: DEFERRED_TO_LEVEL_17")
print("Input preservation: PASS")
print("Runtime:", round(summary["runtime_seconds"], 3), "seconds")
print("Run:", run.relative_to(ROOT))
print("Summary SHA256:", sha256(output))
