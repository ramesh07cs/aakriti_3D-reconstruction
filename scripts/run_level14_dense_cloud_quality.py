import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


ROOT = Path(r"C:\FINAL_YEAR_PROJECT\Aakriti")

FUSION_RUN = (
    ROOT
    / "runs"
    / "dense-full-hybrid-20261219-131121-033119"
    / "fusion-geometric-20261219-134800-676818"
)

PLY = FUSION_RUN / "fused.ply"

EXPECTED_POINTS = 636440


def main():

    if not PLY.is_file():
        raise FileNotFoundError(PLY)

    cloud = o3d.io.read_point_cloud(str(PLY))

    points = np.asarray(cloud.points)
    normals = np.asarray(cloud.normals)
    colors = np.asarray(cloud.colors)

    count = len(points)

    if count != EXPECTED_POINTS:
        raise RuntimeError(
            f"Expected {EXPECTED_POINTS} points, found {count}"
        )

    if not np.isfinite(points).all():
        raise RuntimeError("Non-finite coordinates detected.")

    has_normals = cloud.has_normals()
    has_colors = cloud.has_colors()

    if not has_normals or not has_colors:
        raise RuntimeError("Expected colors and normals.")

    if not np.isfinite(normals).all():
        raise RuntimeError("Non-finite normals detected.")

    if not np.isfinite(colors).all():
        raise RuntimeError("Non-finite colors detected.")

    normal_lengths = np.linalg.norm(normals, axis=1)

    unique_points = np.unique(points, axis=0)

    duplicate_count = count - len(unique_points)

    lower = points.min(axis=0)
    upper = points.max(axis=0)

    extent = upper - lower

    # Estimate point spacing using a reproducible sample.
    rng = np.random.default_rng(42)

    sample_indices = rng.choice(
        count,
        size=min(50000, count),
        replace=False,
    )

    tree = cKDTree(points)

    distances, _ = tree.query(
        points[sample_indices],
        k=2,
        workers=4,
    )

    nearest = distances[:, 1]

    summary = {
        "input_file": str(PLY),
        "sha256": hashlib.sha256(
            PLY.read_bytes()
        ).hexdigest(),
        "point_count": count,
        "finite_coordinates": True,
        "has_colors": has_colors,
        "has_normals": has_normals,
        "duplicate_points": duplicate_count,
        "min_bound": lower.tolist(),
        "max_bound": upper.tolist(),
        "bounding_box_extent": extent.tolist(),
        "centroid": points.mean(axis=0).tolist(),
        "color_min": float(colors.min()),
        "color_max": float(colors.max()),
        "normal_length_median": float(
            np.median(normal_lengths)
        ),
        "unit_normal_pct": float(
            np.mean(
                np.abs(normal_lengths - 1) <= 0.05
            ) * 100
        ),
        "nearest_neighbor_sample_count": len(nearest),
        "nearest_neighbor_p05": float(
            np.percentile(nearest, 5)
        ),
        "nearest_neighbor_median": float(
            np.median(nearest)
        ),
        "nearest_neighbor_p95": float(
            np.percentile(nearest, 95)
        ),
        "technical_integrity": "PASS",
        "visual_review": "PENDING",
    }

    timestamp = datetime.now().strftime(
        "%Y%m%d-%H%M%S-%f"
    )

    output = (
        FUSION_RUN / f"dense-cloud-audit-{timestamp}"
    )

    output.mkdir(exist_ok=False)

    (output / "dense_cloud_quality.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("\n===== DENSE POINT CLOUD QUALITY =====")

    print(json.dumps(summary, indent=4))

    print("\nOutput:", output)

    print("\n===== OPENING 3D VIEWER =====")

    o3d.visualization.draw_geometries(
        [cloud],
        window_name="Aakriti - Raw Dense Buddha",
        width=1280,
        height=900,
    )


if __name__ == "__main__":
    main()