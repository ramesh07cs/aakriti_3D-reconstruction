"""Aakriti Level 12.5: Sparse geometry quality assessment."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from verify_level12_inputs import (
    ROOT,
    RUNS,
    BRANCHES,
    require,
    sha256,
    relative,
    read_json,
    verify_metadata,
    load_manifest,
    verify_model_files,
)

from run_level12_camera_quality import (
    EXTRACTION,
    REPROJECTION,
    verify_source,
    verify_reprojection,
    statistics,
    save_json,
    COLORS,
    iqr_flags,
)


CAMERA_RUN = (
    RUNS / "sparse-quality-camera-20261219-102144-840472"
)

CAMERA_SHA256 = (
    "a7ab6d37a16de4c8f00488988b0dde0f8"
    "aa5ca72994d05b7970d2be4d7928458"
)


def verify_camera_source():

    path = CAMERA_RUN / "summary.json"

    require(
        sha256(path) == CAMERA_SHA256,
        "Camera assessment summary hash mismatch",
    )

    summary = read_json(path)

    require(
        summary["stage"] == "12.4"
        and summary["status"] == "PASS",
        "Camera assessment checkpoint invalid",
    )

    for rel, digest in summary["output_sha256"].items():

        artifact = ROOT / rel

        require(
            artifact.resolve().is_relative_to(CAMERA_RUN.resolve()),
            "Unexpected camera assessment artifact",
        )

        require(
            sha256(artifact) == digest,
            f"Camera artifact fingerprint mismatch: {artifact}",
        )

    print("Level 12.4 fingerprints: PASS")

    return summary


def assess_branch(branch, camera_summary, out):

    source = EXTRACTION / branch

    points = pd.read_csv(source / "points.csv")

    poses = pd.read_csv(source / "poses.csv")

    observations = pd.read_csv(
        source / "observations.csv",
        usecols=["image_id", "point3D_id"],
    )

    errors = pd.read_csv(
        REPROJECTION / branch / "point_errors.csv",
        usecols=[
            "point3D_id",
            "recomputed_mean_error_px",
        ],
    )

    require(
        len(points) == BRANCHES[branch]["sparse_points"],
        "Sparse point count mismatch",
    )

    require(
        len(observations) == BRANCHES[branch]["observations"],
        "Observation count mismatch",
    )

    require(
        points["point3D_id"].is_unique,
        "Duplicate point IDs",
    )

    points = points.merge(
        errors,
        on="point3D_id",
        how="left",
        validate="one_to_one",
    )

    xyz = points[["x", "y", "z"]].to_numpy(dtype=float)

    require(
        np.isfinite(xyz).all(),
        "Nonfinite coordinates",
    )

    reference = np.asarray(
        camera_summary["reference_point_sfm"],
        dtype=float,
    )

    scale = float(
        camera_summary["median_camera_distance_sfm"]
    )

    require(
        np.isfinite(scale) and scale > 0,
        "Invalid reference scale",
    )

    normalized = (xyz - reference) / scale

    # --------------------------------------------------
    # 1. Nearest-neighbor distances
    # --------------------------------------------------

    tree = cKDTree(normalized)

    distances, _ = tree.query(
        normalized,
        k=2,
        workers=1,
    )

    # First neighbor is the point itself.
    nearest = distances[:, 1]

    require(
        np.isfinite(nearest).all(),
        "Invalid nearest-neighbor distances",
    )

    points["nearest_neighbor_normalized"] = nearest

    points["nearest_neighbor_sfm"] = nearest * scale

    points["normalized_radius"] = np.linalg.norm(
        normalized, axis=1
    )

    points["exact_coordinate_duplicate"] = nearest == 0

    # --------------------------------------------------
    # 2. Distinct views and cross-ring support
    # --------------------------------------------------

    unique_views = observations.drop_duplicates(
        subset=["point3D_id", "image_id"]
    )

    unique_views = unique_views.merge(
        poses[["image_id", "ring"]],
        on="image_id",
        how="left",
        validate="many_to_one",
    )

    require(
        unique_views["ring"].notna().all(),
        "Unknown observation ring",
    )

    support = unique_views.groupby("point3D_id").agg(
        measured_distinct_views=("image_id", "nunique"),
        supporting_rings=("ring", "nunique"),
    ).reset_index()

    points = points.merge(
        support,
        on="point3D_id",
        how="left",
        validate="one_to_one",
    )

    require(
        points["measured_distinct_views"].notna().all(),
        "Missing viewing support",
    )

    require(
        np.array_equal(
            points["measured_distinct_views"].to_numpy(),
            points["distinct_registered_images"].to_numpy(),
        ),
        "Distinct view count mismatch",
    )

    points["repeated_image_observations"] = (
        points["track_length"]
        - points["measured_distinct_views"]
    )

    # --------------------------------------------------
    # 3. Triangulation geometry
    # --------------------------------------------------

    camera_centers = {
        int(row.image_id): np.array([
            row.center_x,
            row.center_y,
            row.center_z,
        ], dtype=float)
        for row in poses.itertuples()
    }

    point_index = {
        int(point_id): idx
        for idx, point_id
        in enumerate(points["point3D_id"])
    }

    best_angles = np.full(len(points), np.nan)
    median_angles = np.full(len(points), np.nan)

    for point_id, group in unique_views.groupby("point3D_id"):

        idx = point_index[int(point_id)]

        centers = np.stack([
            camera_centers[int(image_id)]
            for image_id in group["image_id"]
        ])

        rays = centers - xyz[idx]

        lengths = np.linalg.norm(rays, axis=1)

        usable = lengths > 0

        rays = rays[usable]
        lengths = lengths[usable]

        if len(rays) < 2:
            continue

        rays = rays / lengths[:, None]

        cosine = np.clip(
            rays @ rays.T, -1.0, 1.0
        )

        # Effective angle: min(theta, 180 - theta).
        # Parallel and antiparallel rays are both weak.
        effective = np.degrees(
            np.arccos(np.abs(cosine))
        )

        pairs = effective[
            np.triu_indices(len(rays), k=1)
        ]

        best_angles[idx] = float(pairs.max())
        median_angles[idx] = float(np.median(pairs))

    points["best_effective_triangulation_angle_deg"] = best_angles

    points["median_effective_triangulation_angle_deg"] = median_angles

    points["triangulation_angle_unavailable"] = (
        ~np.isfinite(best_angles)
    )

    # --------------------------------------------------
    # 4. Spatial spread using covariance eigenvalues
    # --------------------------------------------------

    covariance = np.cov(normalized, rowvar=False)

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    order = np.argsort(eigenvalues)[::-1]

    eigenvalues = np.maximum(eigenvalues[order], 0)

    principal_axes = eigenvectors[:, order]

    require(
        eigenvalues.sum() > 0,
        "Degenerate spatial covariance",
    )

    variance_ratios = eigenvalues / eigenvalues.sum()

    pca_coordinates = normalized @ principal_axes

    robust_extent = (
        np.percentile(pca_coordinates, 95, axis=0)
        - np.percentile(pca_coordinates, 5, axis=0)
    )

    # --------------------------------------------------
    # 5. Exploratory outlier flags
    # --------------------------------------------------

    fences = {}

    for metric, side in [
        ("nearest_neighbor_normalized", "upper"),
        ("normalized_radius", "upper"),
        ("best_effective_triangulation_angle_deg", "lower"),
    ]:

        values = points[metric].to_numpy(dtype=float)

        _, bounds = iqr_flags(values)

        fences[metric] = bounds

        flags = np.zeros(len(points), dtype=bool)

        if bounds is not None:

            if side == "upper":
                flags = values > bounds["upper"]
            else:
                flags = values < bounds["lower"]

        points[f"{metric}_flag"] = flags

    flag_columns = [
        "nearest_neighbor_normalized_flag",
        "normalized_radius_flag",
        "best_effective_triangulation_angle_deg_flag",
        "triangulation_angle_unavailable",
        "exact_coordinate_duplicate",
    ]

    points["any_geometry_flag"] = points[
        flag_columns
    ].any(axis=1)

    points.to_csv(out / "point_geometry.csv", index=False)

    points[points["any_geometry_flag"]].to_csv(
        out / "flagged_points.csv",
        index=False,
    )

    track_histogram = (
        points.groupby([
            "track_length",
            "measured_distinct_views",
        ])
        .size()
        .reset_index(name="point_count")
    )

    track_histogram.to_csv(
        out / "track_histogram.csv",
        index=False,
    )

    # --------------------------------------------------
    # 6. Diagnostic point cloud visualization
    # --------------------------------------------------

    fig = plt.figure(figsize=(10, 8))

    ax = fig.add_subplot(111, projection="3d")

    flagged = points["any_geometry_flag"].to_numpy()

    ordinary = ~flagged

    ax.scatter(
        normalized[ordinary, 0],
        normalized[ordinary, 1],
        normalized[ordinary, 2],
        s=1,
        alpha=0.4,
        color=COLORS[branch],
        label="Unflagged points",
    )

    ax.scatter(
        normalized[flagged, 0],
        normalized[flagged, 1],
        normalized[flagged, 2],
        s=3,
        alpha=0.7,
        color="#D64545",
        label="Diagnostic flags",
    )

    ax.set_title(f"{branch.upper()} sparse geometry diagnostics")
    ax.set_xlabel("Relative X")
    ax.set_ylabel("Relative Y")
    ax.set_zlabel("Relative Z")

    ax.set_box_aspect((
        np.ptp(ax.get_xlim3d()),
        np.ptp(ax.get_ylim3d()),
        np.ptp(ax.get_zlim3d()),
    ))

    ax.legend()

    fig.tight_layout()
    fig.savefig(out / "sparse_geometry_flags.png", dpi=180)
    plt.close(fig)

    # --------------------------------------------------
    # 7. Numerical summary
    # --------------------------------------------------

    result = {
        "branch": branch,
        "sparse_points": len(points),
        "normalization_scale_sfm": scale,
        "nearest_neighbor_normalized":
            statistics(points["nearest_neighbor_normalized"]),
        "nearest_neighbor_sfm":
            statistics(points["nearest_neighbor_sfm"]),
        "normalized_radius":
            statistics(points["normalized_radius"]),
        "track_length":
            statistics(points["track_length"]),
        "distinct_view_support":
            statistics(points["measured_distinct_views"]),
        "best_effective_triangulation_angle_deg":
            statistics(best_angles),
        "median_effective_triangulation_angle_deg":
            statistics(median_angles),
        "single_ring_points":
            int((points["supporting_rings"] == 1).sum()),
        "two_ring_points":
            int((points["supporting_rings"] == 2).sum()),
        "three_ring_points":
            int((points["supporting_rings"] == 3).sum()),
        "repeated_image_tracks":
            int((points["repeated_image_observations"] > 0).sum()),
        "covariance_eigenvalues": eigenvalues.tolist(),
        "pca_variance_ratios": variance_ratios.tolist(),
        "robust_pca_extent_normalized":
            robust_extent.tolist(),
        "flag_counts": {
            name: int(points[name].sum())
            for name in flag_columns
        },
        "flagged_points": int(points["any_geometry_flag"].sum()),
        "iqr_fences": fences,
        "points_removed": 0,
    }

    save_json(out / "summary.json", result)

    print(f"\n===== {branch.upper()} =====")
    print("Sparse points:", len(points))

    print(
        "Median normalized nearest-neighbor distance:",
        result["nearest_neighbor_normalized"]["median"],
    )

    print(
        "Median normalized radius:",
        result["normalized_radius"]["median"],
    )

    print(
        "Mean distinct viewing cameras:",
        result["distinct_view_support"]["mean"],
    )

    print(
        "Median best effective triangulation angle:",
        result["best_effective_triangulation_angle_deg"]["median"],
    )

    print(
        "Median typical effective triangulation angle:",
        result["median_effective_triangulation_angle_deg"]["median"],
    )

    print("Single-ring points:", result["single_ring_points"])
    print("Two-ring points:", result["two_ring_points"])
    print("Three-ring points:", result["three_ring_points"])

    print("PCA variance ratios:",
          result["pca_variance_ratios"])

    print("Diagnostic flag counts:", result["flag_counts"])
    print("Total flagged points:", result["flagged_points"])
    print("Points removed: 0")

    return result, points


def main():

    print("===== LEVEL 12.5 SPARSE GEOMETRY =====")

    verify_source()
    verify_reprojection()

    cameras = verify_camera_source()

    verify_metadata()

    manifest = load_manifest()
    verify_model_files(manifest)

    out = RUNS / (
        "sparse-quality-geometry-"
        + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )

    out.mkdir(exist_ok=False)

    results = {}
    tables = {}

    for branch in BRANCHES:

        branch_out = out / branch
        branch_out.mkdir()

        results[branch], tables[branch] = assess_branch(
            branch,
            cameras["branches"][branch],
            branch_out,
        )

    # Comparative empirical cumulative distributions.
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    metrics = [
        (
            "nearest_neighbor_normalized",
            "Normalized nearest-neighbor distance",
        ),
        (
            "normalized_radius",
            "Normalized radius",
        ),
        (
            "measured_distinct_views",
            "Distinct viewing cameras",
        ),
        (
            "best_effective_triangulation_angle_deg",
            "Best effective triangulation angle (degrees)",
        ),
    ]

    for ax, (metric, label) in zip(axes.flat, metrics):

        for branch, table in tables.items():

            values = table[metric].to_numpy(dtype=float)

            values = np.sort(values[np.isfinite(values)])

            if len(values) == 0:
                continue

            cumulative = (
                np.arange(1, len(values) + 1) / len(values)
            )

            ax.step(
                values,
                cumulative,
                where="post",
                color=COLORS[branch],
                label=branch,
            )

        ax.set_xlabel(label)
        ax.set_ylabel("Cumulative proportion")
        ax.grid(alpha=0.2)
        ax.legend()

    fig.tight_layout()
    fig.savefig(out / "geometry_comparison.png", dpi=180)
    plt.close(fig)

    # Verify all historical inputs after assessment.
    verify_source()
    verify_reprojection()
    verify_camera_source()
    verify_model_files(manifest)
    verify_metadata()

    summary = {
        "stage": "12.5",
        "status": "PASS",
        "object": "Buddha-S01",
        "source_camera_run": relative(CAMERA_RUN),
        "source_camera_sha256": CAMERA_SHA256,
        "assessor_sha256": sha256(Path(__file__)),
        "branches": results,
        "original_models_unchanged": True,
        "points_removed": 0,
        "absolute_geometric_accuracy": "NOT_ESTABLISHED",
        "surface_completeness": "NOT_ESTABLISHED",
        "output_sha256": {
            relative(path): sha256(path)
            for path in sorted(out.rglob("*"))
            if path.is_file()
        },
    }

    save_json(out / "summary.json", summary)

    print("\n===== LEVEL 12.5 SPARSE GEOMETRY: PASS =====")
    print("Branches assessed:", len(results))
    print("Sparse points assessed:", sum(
        result["sparse_points"] for result in results.values()
    ))
    print("Points removed: 0")
    print("Original models unchanged: PASS")
    print("Run:", relative(out))
    print("Summary SHA256:", sha256(out / "summary.json"))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n===== LEVEL 12.5 SPARSE GEOMETRY: FAIL =====")
        raise