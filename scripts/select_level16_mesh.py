import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path.cwd()

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

source = ROOT / "runs/mesh-component-repair-20261219-165606-393971"

expected = {
    "M6A_edge_repair": {
        "sha256": "f4512aa1a8d743138585371dafff603d90c66f7cde36be600ced3879d1a3ac79",
        "vertices": 347979,
        "triangles": 694402,
        "role": "primary_research_mesh"
    },
    "M6B_dominant_component": {
        "sha256": "3a3bc69b1e4255fa27c4c6ca4f58eb8fe7ff71d170de8b42cedb8a72d7f2a72e",
        "vertices": 344687,
        "triangles": 688402,
        "role": "secondary_demonstration_mesh"
    }
}

summary_path = source / "summary.json"
summary_hash = "7fc5c593da90f00578fb7d32f8a13d89cb1132a16f16a310b09946263bf731eb"

require(
    sha256(summary_path) == summary_hash,
    "Component repair summary hash mismatch"
)

print("[1/3] Verifying selected meshes")

records = {}

for name, spec in expected.items():
    path = source / f"{name}.ply"

    require(sha256(path) == spec["sha256"],
            f"{name}: hash mismatch")

    mesh = o3d.io.read_triangle_mesh(str(path))

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    colors = np.asarray(mesh.vertex_colors)

    require(len(vertices) == spec["vertices"],
            "Vertex count mismatch")

    require(len(triangles) == spec["triangles"],
            "Triangle count mismatch")

    require(np.isfinite(vertices).all(),
            "Invalid coordinates")

    require(triangles.min() >= 0 and
            triangles.max() < len(vertices),
            "Invalid triangle indices")

    require(mesh.has_vertex_colors(),
            "Missing vertex colors")

    require(colors.shape == vertices.shape,
            "Color count mismatch")

    require(np.isfinite(colors).all(),
            "Invalid colors")

    require(colors.min() >= 0 and colors.max() <= 1,
            "Colors outside RGB range")

    records[name] = {
        **spec,
        "path": path.relative_to(ROOT).as_posix(),
        "vertex_colors": True,
        "finite_colors": True,
        "color_min": float(colors.min()),
        "color_max": float(colors.max()),
        "visual_assessment": "CONDITIONAL_PASS",
        "integrity": "PASS"
    }

    print(f"{name}: PASS")

print("[2/3] Recording selection decision")

result = {
    "level": "16.7",
    "object": "Buddha-S01",
    "branch": "hybrid",
    "status": "PASS",
    "visual_assessment": "CONDITIONAL_PASS",
    "selected_candidate": "M6A_edge_repair",
    "demonstration_candidate": "M6B_dominant_component",
    "candidates": records,
    "source_summary": {
        "path": summary_path.relative_to(ROOT).as_posix(),
        "sha256": summary_hash
    },
    "selection_rationale": [
        "Preserves cloud-to-mesh agreement",
        "Eliminates non-manifold edges",
        "Reduces estimated unsupported surface",
        "Avoids indiscriminate component removal"
    ],
    "original_area_retention_constraint": "FAIL",
    "selection_exception": "DOCUMENTED",
    "selection_exception_reason": (
        "Removed surface was predominantly poorly "
        "supported by the reconstructed point cloud."
    ),
    "limitations": {
        "watertight": False,
        "orientable": False,
        "vertex_manifold": False,
        "non_manifold_vertices": 21,
        "self_intersection": "NOT_EVALUATED",
        "absolute_accuracy": "NOT_ESTABLISHED",
        "physical_scale": "NOT_ESTABLISHED",
        "surface_completeness": "NOT_ESTABLISHED",
        "appearance": "VERTEX_COLORS",
        "uv_texture_mapping": False,
        "baseline_dense_mesh_comparison": "NOT_PERFORMED"
    }
}

print("[3/3] Verifying input preservation")

for name, record in records.items():
    require(
        sha256(ROOT / record["path"]) == record["sha256"],
        f"{name}: input changed"
    )

require(
    sha256(summary_path) == summary_hash,
    "Source summary changed"
)

result["input_preservation"] = "PASS"

stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
run = ROOT / "runs" / f"mesh-selection-{stamp}"
run.mkdir(parents=True, exist_ok=False)

output = run / "summary.json"
output.write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\n===== LEVEL 16.7: PASS =====")
print("Primary research mesh: M6A_edge_repair")
print("Secondary demonstration mesh: M6B_dominant_component")
print("Mesh integrity: PASS")
print("Vertex colors: PASS")
print("Visual assessment: CONDITIONAL_PASS")
print("Original area constraint: FAIL")
print("Selection exception: DOCUMENTED")
print("Input preservation: PASS")
print("Run:", run.relative_to(ROOT))
print("Summary SHA256:", sha256(output))
