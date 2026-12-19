import hashlib
import json
from pathlib import Path

import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]

RUN = ROOT / (
    "runs/mesh-optimization-20261219-164231-398766"
)

EXPECTED_HASH = (
    "bf03571473d7e6a70908cda0f54514ec34ff2320614a0e67d4c864ee9e20f9af"
)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)

    return h.hexdigest()


def main():
    summary_path = RUN / "summary.json"

    if sha256(summary_path) != EXPECTED_HASH:
        raise RuntimeError("Summary hash mismatch")

    summary = json.loads(
        summary_path.read_text(encoding="utf-8")
    )

    results = {
        item["candidate"]: item
        for item in summary["results"]
    }

    names = [
        "M0_raw",
        "M1_density_p1",
        "M3_density_p5",
        "M4_joint_support"
    ]

    for name in names:
        result = results[name]
        path = ROOT / result["mesh_path"]

        if sha256(path) != result["mesh_sha256"]:
            raise RuntimeError(
                f"Mesh hash mismatch: {name}"
            )

        mesh = o3d.io.read_triangle_mesh(str(path))

        if len(mesh.vertices) != result["topology"]["vertices"]:
            raise RuntimeError("Vertex count mismatch")

        if len(mesh.triangles) != result["topology"]["triangles"]:
            raise RuntimeError("Triangle count mismatch")

        mesh.compute_vertex_normals()

        print(f"\n===== {name} =====", flush=True)
        print(f"Vertices: {len(mesh.vertices):,}")
        print(f"Triangles: {len(mesh.triangles):,}")
        print("Close viewer to continue.")

        o3d.visualization.draw_geometries(
            [mesh],
            window_name=f"Aakriti - {name}",
            width=1100,
            height=850,
            mesh_show_back_face=True
        )

    print("\n===== M4 GEOMETRY ONLY =====")

    result = results["M4_joint_support"]

    mesh = o3d.io.read_triangle_mesh(
        str(ROOT / result["mesh_path"])
    )

    mesh.paint_uniform_color([0.75, 0.75, 0.75])
    mesh.compute_vertex_normals()

    o3d.visualization.draw_geometries(
        [mesh],
        window_name="Aakriti - M4 Geometry Only",
        width=1100,
        height=850,
        mesh_show_back_face=True
    )

    print("\n===== VISUALIZATION COMPLETE =====")


if __name__ == "__main__":
    main()
