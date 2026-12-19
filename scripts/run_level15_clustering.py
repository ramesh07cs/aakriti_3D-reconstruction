"""Aakriti Level 15.4 - Conservative spatial clustering."""

import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.ndimage import label
from scipy.spatial import cKDTree

from verify_level15_inputs import (
    ROOT,
    RAW,
    EXPECTED_HASH,
    EXPECTED_COUNT,
    sha256,
    require,
)

from run_level15_outlier_removal import (
    geometry_metrics,
    DIAGNOSTICS,
    DIAGNOSTIC_HASH,
)


OUTLIER_RUN = (
    ROOT / "runs"
    / "point-cloud-outliers-20261219-142217-111185"
)

OUTLIER_HASH = (
    "ecc6dea6c65715b114829e4d4ec716ae0d"
    "277379bdb48eaf07c3ad5fe2b77e8c"
)

SOURCE_COUNT = 633604
MAX_SMALL_CLUSTER = 100
WORKERS = 4
SEED = 42


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    start = time.perf_counter()

    print("\n===== LEVEL 15.4 SPATIAL CLUSTERING =====")

    print("\n[1/6] Verifying pinned inputs")

    require(sha256(RAW) == EXPECTED_HASH,
            "Raw cloud hash mismatch")

    parent_report = OUTLIER_RUN / "summary.json"

    require(sha256(parent_report) == OUTLIER_HASH,
            "Outlier report hash mismatch")

    parent = read_json(parent_report)

    require(parent["status"] == "PASS",
            "Level 15.3 did not pass")

    source = OUTLIER_RUN / "sor_sigma2" / "cleaned.ply"

    index_file = (
        OUTLIER_RUN / "sor_sigma2"
        / "original_indices.npz"
    )

    hashes = parent["artifact_hashes"]

    require(
        sha256(source) == hashes["sor_sigma2/cleaned.ply"],
        "SOR cloud hash mismatch"
    )

    require(
        sha256(index_file)
        == hashes["sor_sigma2/original_indices.npz"],
        "SOR index hash mismatch"
    )

    diagnostic_report = DIAGNOSTICS / "summary.json"

    require(
        sha256(diagnostic_report) == DIAGNOSTIC_HASH,
        "Diagnostic report hash mismatch"
    )

    diagnostics = read_json(diagnostic_report)

    cloud = o3d.io.read_point_cloud(str(source))

    points = np.asarray(cloud.points)
    colors = np.asarray(cloud.colors)
    normals = np.asarray(cloud.normals)

    count = len(points)

    require(count == SOURCE_COUNT,
            "Unexpected SOR point count")

    require(cloud.has_colors() and cloud.has_normals(),
            "Missing colors or normals")

    with np.load(index_file, allow_pickle=False) as data:
        original_indices = data["retained_indices"]

    require(original_indices.shape == (count,),
            "Invalid source index mapping")

    require(
        np.all(np.diff(original_indices) > 0),
        "Source indices are not sorted and unique"
    )

    require(
        original_indices.min() >= 0
        and original_indices.max() < EXPECTED_COUNT,
        "Source indices outside raw cloud"
    )

    voxel_size = float(
        diagnostics["radius_candidates"]["95"]["radius"]
    )

    min_gap = 2.0 * voxel_size

    robust_min = np.asarray(
        diagnostics["spatial_diagnostics"]["robust_min_p005"]
    )

    robust_max = np.asarray(
        diagnostics["spatial_diagnostics"]["robust_max_p995"]
    )

    protected_min = robust_min - voxel_size
    protected_max = robust_max + voxel_size

    print("Source points:", count)
    print(f"Voxel size: {voxel_size:.10f}")
    print(f"Minimum cluster gap: {min_gap:.10f}")

    print("\n[2/6] Building voxel occupancy grid")

    origin = points.min(axis=0)

    voxel_indices = np.floor(
        (points - origin) / voxel_size
    ).astype(np.int64)

    grid_shape = tuple(
        (voxel_indices.max(axis=0) + 1).tolist()
    )

    require(
        int(np.prod(grid_shape, dtype=np.int64))
        <= 50000000,
        "Voxel grid exceeds memory safety limit"
    )

    occupancy = np.zeros(grid_shape, dtype=bool)

    occupancy[tuple(voxel_indices.T)] = True

    print("Voxel grid shape:", grid_shape)
    print("Occupied voxels:", int(occupancy.sum()))

    print("\n[3/6] Labeling connected components")

    structure = np.ones((3, 3, 3), dtype=np.uint8)

    voxel_labels, component_count = label(
        occupancy,
        structure=structure
    )

    point_labels = voxel_labels[tuple(voxel_indices.T)]

    require(np.all(point_labels > 0),
            "Unlabeled point detected")

    counts = np.bincount(
        point_labels,
        minlength=component_count + 1
    )

    require(int(counts[1:].sum()) == count,
            "Component count mismatch")

    dominant = int(np.argmax(counts[1:]) + 1)

    dominant_points = points[point_labels == dominant]

    print("Connected components:", component_count)
    print("Dominant component points:", len(dominant_points))

    del occupancy, voxel_labels, voxel_indices

    print("\n[4/6] Evaluating detached components")

    # Distance to dominant component is used as a
    # conservative separation indicator, not object truth.
    gaps = np.full(component_count + 1, np.inf)

    other = point_labels != dominant

    if np.any(other):

        tree = cKDTree(dominant_points)

        distances, _ = tree.query(
            points[other],
            k=1,
            workers=WORKERS
        )

        np.minimum.at(
            gaps,
            point_labels[other],
            distances
        )

        del tree

    gaps[dominant] = 0.0

    inside = np.all(
        (points >= protected_min)
        & (points <= protected_max),
        axis=1
    )

    inside_counts = np.bincount(
        point_labels[inside],
        minlength=component_count + 1
    )

    lower = np.full(
        (component_count + 1, 3), np.inf
    )

    upper = np.full(
        (component_count + 1, 3), -np.inf
    )

    np.minimum.at(lower, point_labels, points)
    np.maximum.at(upper, point_labels, points)

    remove_components = (
        (counts <= MAX_SMALL_CLUSTER)
        & (gaps > min_gap)
        & (inside_counts == 0)
    )

    remove_components[0] = False
    remove_components[dominant] = False

    removed_flags = remove_components[point_labels]

    retained = np.flatnonzero(~removed_flags)
    removed = np.flatnonzero(removed_flags)

    retained_original = original_indices[retained]
    removed_original = original_indices[removed]

    print("Candidate background clusters:",
          int(remove_components.sum()))

    print("Candidate background points:", len(removed))

    print("Other components preserved:",
          component_count - 1 - int(remove_components.sum()))

    print("\n[5/6] Saving spatial-cleaning candidate")

    timestamp = datetime.now().strftime(
        "%Y%m%d-%H%M%S-%f"
    )

    output = (
        ROOT / "runs"
        / f"point-cloud-clustering-{timestamp}"
    )

    output.mkdir(parents=True, exist_ok=False)

    cleaned = cloud.select_by_index(retained.tolist())

    ply = output / "cleaned.ply"

    require(
        o3d.io.write_point_cloud(str(ply), cleaned),
        "Failed to write cleaned cloud"
    )

    loaded = o3d.io.read_point_cloud(str(ply))

    require(
        np.array_equal(
            np.asarray(loaded.points),
            points[retained]
        ),
        "Retained coordinates changed"
    )

    require(
        np.allclose(
            np.asarray(loaded.colors),
            colors[retained],
            atol=1e-12,
            rtol=0
        ),
        "Retained colors changed"
    )

    require(
        np.allclose(
            np.asarray(loaded.normals),
            normals[retained],
            atol=1e-12,
            rtol=0
        ),
        "Retained normals changed"
    )

    all_removed_original = np.setdiff1d(
        np.arange(EXPECTED_COUNT),
        retained_original,
        assume_unique=True
    )

    np.savez_compressed(
        output / "original_indices.npz",
        retained_indices=retained_original,
        removed_this_stage=removed_original,
        removed_all_stages=all_removed_original
    )

    np.savez_compressed(
        output / "cluster_labels.npz",
        original_indices=original_indices,
        component_labels=point_labels
    )

    with (output / "clusters.csv").open(
        "x", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "cluster_id", "point_count",
            "gap_to_dominant",
            "points_inside_protected_region",
            "min_x", "min_y", "min_z",
            "max_x", "max_y", "max_z",
            "decision"
        ])

        order = np.argsort(counts[1:])[::-1] + 1

        for cluster_id in order:

            decision = (
                "candidate_remove"
                if remove_components[cluster_id]
                else "preserve"
            )

            writer.writerow([
                int(cluster_id),
                int(counts[cluster_id]),
                float(gaps[cluster_id]),
                int(inside_counts[cluster_id]),
                *lower[cluster_id].tolist(),
                *upper[cluster_id].tolist(),
                decision
            ])

    rng = np.random.default_rng(SEED)

    sample = rng.choice(
        count,
        size=min(100000, count),
        replace=False
    )

    kept_sample = sample[~removed_flags[sample]]

    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 9),
        constrained_layout=True
    )

    pairs = [(0, 1), (0, 2), (1, 2)]
    names = ["X", "Y", "Z"]

    for col, (a, b) in enumerate(pairs):

        for row in range(2):

            ax = axes[row, col]

            ax.scatter(
                points[kept_sample, a],
                points[kept_sample, b],
                c=colors[kept_sample],
                s=0.5,
                linewidths=0,
                rasterized=True
            )

            if row == 0 and len(removed):

                ax.scatter(
                    points[removed, a],
                    points[removed, b],
                    c="red",
                    s=4,
                    linewidths=0
                )

            prefix = (
                "Removal overlay" if row == 0
                else "Cleaned candidate"
            )

            ax.set_title(
                f"{prefix}: {names[a]}-{names[b]}"
            )

            ax.set_xlabel(names[a])
            ax.set_ylabel(names[b])
            ax.set_aspect("equal")

            ax.set_xlim(
                points[:, a].min(),
                points[:, a].max()
            )

            ax.set_ylim(
                points[:, b].min(),
                points[:, b].max()
            )

    fig.savefig(
        output / "cluster_comparison.png",
        dpi=170
    )

    plt.close(fig)

    metrics = geometry_metrics(
        np.asarray(loaded.points)
    )

    print("\n[6/6] Verifying preservation")

    require(sha256(RAW) == EXPECTED_HASH,
            "Raw cloud changed")

    require(
        sha256(source) == hashes["sor_sigma2/cleaned.ply"],
        "SOR source changed"
    )

    require(
        sha256(index_file)
        == hashes["sor_sigma2/original_indices.npz"],
        "SOR index mapping changed"
    )

    require(sha256(parent_report) == OUTLIER_HASH,
            "Outlier report changed")

    require(
        sha256(diagnostic_report) == DIAGNOSTIC_HASH,
        "Diagnostic report changed"
    )

    artifact_hashes = {
        path.name: sha256(path)
        for path in output.iterdir()
        if path.is_file()
    }

    summary = {
        "level": "15.4",
        "object": "Buddha-S01",
        "branch": "hybrid",
        "status": "PASS",

        "source_candidate": "sor_sigma2",
        "source_sha256": sha256(source),
        "raw_sha256": EXPECTED_HASH,
        "outlier_report_sha256": OUTLIER_HASH,
        "diagnostics_report_sha256": DIAGNOSTIC_HASH,

        "source_points": count,
        "retained_points": len(retained),
        "removed_this_stage": len(removed),
        "removed_total": len(all_removed_original),

        "retention_from_raw_pct": (
            100.0 * len(retained) / EXPECTED_COUNT
        ),

        "parameters": {
            "method": "voxel_connected_components",
            "voxel_size": voxel_size,
            "voxel_origin": origin.tolist(),
            "connectivity": 26,
            "maximum_small_cluster_points":
                MAX_SMALL_CLUSTER,
            "minimum_gap_to_dominant": min_gap,
            "protected_min": protected_min.tolist(),
            "protected_max": protected_max.tolist(),
        },

        "grid_shape": list(grid_shape),
        "component_count": component_count,
        "dominant_cluster_points": len(dominant_points),
        "removed_clusters": int(remove_components.sum()),
        "preserved_clusters": (
            component_count - int(remove_components.sum())
        ),

        "geometry": metrics,
        "raw_cloud_unchanged": True,
        "source_cloud_unchanged": True,
        "coordinates_preserved": True,
        "colors_preserved": True,
        "normals_preserved": True,
        "downsampling_applied": False,

        "visual_review": "PENDING",
        "background_completely_removed": "NOT_ESTABLISHED",
        "absolute_accuracy": "NOT_ESTABLISHED",

        "artifacts": artifact_hashes,
        "script_sha256": sha256(Path(__file__)),
        "runtime_seconds": time.perf_counter() - start
    }

    report = output / "summary.json"

    with report.open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)

    print("\n===== LARGEST COMPONENTS =====")

    for cid in order[:10]:

        print(
            f"Cluster {cid}: {counts[cid]:,} points | "
            f"Gap={gaps[cid]:.8f} | "
            f"Removed={bool(remove_components[cid])}"
        )

    print("\n===== LEVEL 15.4: PASS =====")
    print("Components:", component_count)
    print("Removed clusters:", int(remove_components.sum()))
    print("Removed this stage:", len(removed))
    print("Retained points:", len(retained))
    print("Total removed:", len(all_removed_original))

    print(
        f"Retention from raw: "
        f"{summary['retention_from_raw_pct']:.4f}%"
    )

    print("Bounding box extent:", metrics["extent"])
    print("NN maximum:", metrics["nearest_max"])

    print("Raw cloud preservation: PASS")
    print("Source cloud preservation: PASS")
    print("Coordinates/colors/normals: PASS")
    print("Visual review: PENDING")
    print(f"Runtime: {summary['runtime_seconds']:.3f} seconds")
    print("Output:", output.relative_to(ROOT))
    print("Summary SHA256:", sha256(report))


if __name__ == "__main__":
    main()
