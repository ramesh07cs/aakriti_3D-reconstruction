"""Aakriti Level 15.3 - Independent outlier removal."""

import json
import time
from datetime import datetime

import numpy as np
import open3d as o3d

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

from verify_level15_inputs import (
    ROOT,
    RAW,
    EXPECTED_HASH,
    EXPECTED_COUNT,
    sha256,
    require,
)


DIAGNOSTICS = (
    ROOT / "runs"
    / "point-cloud-diagnostics-20261219-141840-843831"
)

DIAGNOSTIC_HASH = (
    "bb79e57fe4f3e25c831b0ac0304093398"
    "74f3573919f32fd83b3d9131c01b0a7"
)

WORKERS = 4
SEED = 42


def geometry_metrics(points):
    lower = points.min(axis=0)
    upper = points.max(axis=0)

    tree = cKDTree(points)

    distances, _ = tree.query(
        points,
        k=2,
        workers=WORKERS
    )

    nearest = distances[:, 1]

    require(np.isfinite(nearest).all(),
            "Invalid neighbor distances")

    return {
        "point_count": len(points),
        "min_bound": lower.tolist(),
        "max_bound": upper.tolist(),
        "extent": (upper - lower).tolist(),
        "centroid": points.mean(axis=0).tolist(),
        "nearest_p05": float(np.percentile(nearest, 5)),
        "nearest_median": float(np.median(nearest)),
        "nearest_p95": float(np.percentile(nearest, 95)),
        "nearest_max": float(nearest.max()),
    }


def process_candidate(
    cloud, points, colors, normals,
    flags, name, parameters, output
):
    start = time.perf_counter()

    removed = np.flatnonzero(flags)
    retained = np.flatnonzero(~flags)

    require(
        len(removed) + len(retained) == len(points),
        "Index partition mismatch"
    )

    require(len(retained) > 0,
            "Empty processed cloud")

    folder = output / name
    folder.mkdir(exist_ok=False)

    cleaned = cloud.select_by_index(retained.tolist())

    ply = folder / "cleaned.ply"

    success = o3d.io.write_point_cloud(
        str(ply),
        cleaned,
        write_ascii=False
    )

    require(success and ply.is_file(),
            "Failed to save processed point cloud")

    indices_file = folder / "original_indices.npz"

    np.savez_compressed(
        indices_file,
        retained_indices=retained,
        removed_indices=removed
    )

    # Independently reload the saved PLY.
    loaded = o3d.io.read_point_cloud(str(ply))

    require(loaded.has_colors(),
            "Processed cloud lost colors")

    require(loaded.has_normals(),
            "Processed cloud lost normals")

    require(
        len(loaded.points) == len(retained),
        "Processed point count mismatch"
    )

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
            rtol=0,
            atol=1e-12
        ),
        "Retained colors changed"
    )

    require(
        np.allclose(
            np.asarray(loaded.normals),
            normals[retained],
            rtol=0,
            atol=1e-12
        ),
        "Retained normals changed"
    )

    metrics = geometry_metrics(
        np.asarray(loaded.points)
    )

    summary = {
        "candidate": name,
        "parameters": parameters,
        "raw_points": len(points),
        "retained_points": len(retained),
        "removed_points": len(removed),
        "retention_pct": 100.0 * len(retained) / len(points),

        "coordinates_preserved": True,
        "colors_preserved": True,
        "normals_preserved": True,
        "original_indices_preserved": True,

        "geometry": metrics,

        "artifacts": {
            "cleaned.ply": sha256(ply),
            "original_indices.npz": sha256(indices_file),
        },

        "visual_review": "PENDING",
        "runtime_seconds": time.perf_counter() - start,
        "status": "PASS",
    }

    with (folder / "summary.json").open(
        "x", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2, allow_nan=False)

    return summary


def plot_comparison(
    output, points, colors, candidates,
    robust_min, robust_max
):
    rng = np.random.default_rng(SEED)

    sample = rng.choice(
        len(points),
        size=min(100000, len(points)),
        replace=False
    )

    pairs = [(0, 1), (0, 2), (1, 2)]
    names = ["X", "Y", "Z"]

    for zoom in (False, True):

        fig, axes = plt.subplots(
            len(candidates),
            3,
            figsize=(15, 9),
            constrained_layout=True
        )

        for row, (name, flags) in enumerate(
            candidates.items()
        ):
            kept_sample = sample[~flags[sample]]
            removed = np.flatnonzero(flags)

            for col, (a, b) in enumerate(pairs):

                ax = axes[row, col]

                ax.scatter(
                    points[kept_sample, a],
                    points[kept_sample, b],
                    c=colors[kept_sample],
                    s=0.4,
                    linewidths=0,
                    alpha=0.8,
                    rasterized=True
                )

                ax.scatter(
                    points[removed, a],
                    points[removed, b],
                    c="red",
                    s=1.2,
                    linewidths=0,
                    alpha=0.65,
                    rasterized=True
                )

                ax.set_title(
                    f"{name}: {names[a]}-{names[b]}"
                )

                ax.set_xlabel(names[a])
                ax.set_ylabel(names[b])
                ax.set_aspect("equal")

                if zoom:

                    padding = 0.15 * (
                        robust_max - robust_min
                    )

                    ax.set_xlim(
                        robust_min[a] - padding[a],
                        robust_max[a] + padding[a]
                    )

                    ax.set_ylim(
                        robust_min[b] - padding[b],
                        robust_max[b] + padding[b]
                    )

                else:

                    ax.set_xlim(
                        points[:, a].min(),
                        points[:, a].max()
                    )

                    ax.set_ylim(
                        points[:, b].min(),
                        points[:, b].max()
                    )

        title = (
            "Object-region detail" if zoom
            else "Full cloud extent"
        )

        fig.suptitle(
            f"{title}: red = removed points, RGB = retained sample"
        )

        filename = (
            "outlier_comparison_detail.png" if zoom
            else "outlier_comparison_full.png"
        )

        fig.savefig(output / filename, dpi=170)

        plt.close(fig)


def main():
    start = time.perf_counter()

    print("\n===== LEVEL 15.3 OUTLIER REMOVAL =====")

    print("\n[1/5] Verifying pinned inputs")

    require(RAW.is_file(), "Missing raw cloud")
    require(sha256(RAW) == EXPECTED_HASH,
            "Raw cloud hash mismatch")

    diagnostic_report = DIAGNOSTICS / "summary.json"

    require(diagnostic_report.is_file(),
            "Missing diagnostic report")

    require(
        sha256(diagnostic_report) == DIAGNOSTIC_HASH,
        "Diagnostic report hash mismatch"
    )

    diagnostic = json.loads(
        diagnostic_report.read_text(encoding="utf-8")
    )

    require(diagnostic["status"] == "PASS",
            "Diagnostics did not pass")

    require(
        diagnostic["input_sha256"] == EXPECTED_HASH,
        "Diagnostic input mismatch"
    )

    metrics_file = DIAGNOSTICS / "point_metrics.npz"

    require(metrics_file.is_file(),
            "Missing point metrics")

    require(
        sha256(metrics_file)
        == diagnostic["artifacts"]["point_metrics.npz"],
        "Point metrics hash mismatch"
    )

    cloud = o3d.io.read_point_cloud(str(RAW))

    points = np.asarray(cloud.points)
    colors = np.asarray(cloud.colors)
    normals = np.asarray(cloud.normals)

    count = len(points)

    require(count == EXPECTED_COUNT,
            "Raw point count mismatch")

    print("\n[2/5] Applying diagnostic thresholds")

    with np.load(metrics_file, allow_pickle=False) as data:

        original_index = data["original_index"]
        mean_dist = data["mean_distance_k20"]
        radius_dist = data["distance_to_neighbor_k8"]

    require(
        np.array_equal(original_index, np.arange(count)),
        "Original index mapping mismatch"
    )

    require(mean_dist.shape == (count,),
            "Invalid mean-distance array")

    require(radius_dist.shape == (count,),
            "Invalid radius-distance array")

    require(np.isfinite(mean_dist).all(),
            "Invalid mean distances")

    require(np.isfinite(radius_dist).all(),
            "Invalid radius distances")

    sor_config = diagnostic["sor_candidates"]["2.0"]

    radius_config = diagnostic["radius_candidates"]["99"]

    sor_threshold = sor_config["threshold"]
    radius = radius_config["radius"]

    sor_flags = mean_dist > sor_threshold
    radius_flags = radius_dist > radius

    require(
        int(sor_flags.sum()) == sor_config["flagged_points"],
        "SOR removal count differs from diagnostics"
    )

    require(
        int(radius_flags.sum())
        == radius_config["flagged_points"],
        "Radius removal count differs from diagnostics"
    )

    print(f"SOR threshold: {sor_threshold:.10f}")
    print(f"Radius threshold: {radius:.10f}")

    overlap = {
        "both_flagged": int(
            np.count_nonzero(sor_flags & radius_flags)
        ),
        "sor_only": int(
            np.count_nonzero(sor_flags & ~radius_flags)
        ),
        "radius_only": int(
            np.count_nonzero(radius_flags & ~sor_flags)
        ),
        "union_flagged": int(
            np.count_nonzero(sor_flags | radius_flags)
        ),
    }

    timestamp = datetime.now().strftime(
        "%Y%m%d-%H%M%S-%f"
    )

    output = (
        ROOT / "runs"
        / f"point-cloud-outliers-{timestamp}"
    )

    output.mkdir(parents=True, exist_ok=False)

    print("\n[3/5] Generating and verifying candidates")

    results = {}

    results["sor_sigma2"] = process_candidate(
        cloud, points, colors, normals,
        sor_flags,
        "sor_sigma2",
        {
            "method": "statistical_outlier_removal",
            "neighbors_excluding_self": 20,
            "std_ratio": 2.0,
            "threshold": sor_threshold,
        },
        output
    )

    results["radius_p99"] = process_candidate(
        cloud, points, colors, normals,
        radius_flags,
        "radius_p99",
        {
            "method": "radius_outlier_removal",
            "minimum_other_neighbors": 8,
            "radius": radius,
            "source_percentile": 99,
        },
        output
    )

    print("\n[4/5] Generating comparison plots")

    spatial = diagnostic["spatial_diagnostics"]

    plot_comparison(
        output,
        points,
        colors,
        {
            "SOR sigma 2": sor_flags,
            "Radius P99": radius_flags,
        },
        np.asarray(spatial["robust_min_p005"]),
        np.asarray(spatial["robust_max_p995"])
    )

    print("\n[5/5] Verifying input preservation")

    require(
        sha256(RAW) == EXPECTED_HASH,
        "Raw cloud changed"
    )

    require(
        sha256(diagnostic_report) == DIAGNOSTIC_HASH,
        "Diagnostic summary changed"
    )

    require(
        sha256(metrics_file)
        == diagnostic["artifacts"]["point_metrics.npz"],
        "Original diagnostic metrics changed"
    )

    artifact_hashes = {
        path.relative_to(output).as_posix(): sha256(path)
        for path in sorted(output.rglob("*"))
        if path.is_file()
    }

    summary = {
        "level": "15.3",
        "object": "Buddha-S01",
        "branch": "hybrid",
        "status": "PASS",
        "raw_input_sha256": EXPECTED_HASH,
        "diagnostics_summary_sha256": DIAGNOSTIC_HASH,
        "raw_cloud_unchanged": True,
        "raw_points": count,

        "raw_geometry": {
            "extent": spatial["raw_extent"],
            "nearest_neighbor":
                diagnostic["full_cloud_nearest_neighbor"],
        },

        "candidates": results,
        "filter_overlap": overlap,
        "combined_filter_generated": False,
        "selected_candidate": None,
        "visual_review": "PENDING",
        "absolute_accuracy": "NOT_ESTABLISHED",

        "artifact_hashes": artifact_hashes,
        "script_sha256": sha256(__file_path()),
        "runtime_seconds": time.perf_counter() - start,
    }

    report = output / "summary.json"

    with report.open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)

    print("\n===== CANDIDATE RESULTS =====")

    for name, result in results.items():

        geometry = result["geometry"]

        print(f"\n{name}")
        print(f"Retained: {result['retained_points']:,}")
        print(f"Removed: {result['removed_points']:,}")
        print(f"Retention: {result['retention_pct']:.4f}%")
        print("Extent:", geometry["extent"])
        print(f"NN median: {geometry['nearest_median']:.10f}")
        print(f"NN p95: {geometry['nearest_p95']:.10f}")
        print(f"NN max: {geometry['nearest_max']:.10f}")
        print("Coordinates/colors/normals: PASS")

    print("\n===== FILTER OVERLAP =====")

    for key, value in overlap.items():
        print(f"{key}: {value:,}")

    print("\n===== LEVEL 15.3: PASS =====")
    print("Candidates generated: 2")
    print("Raw cloud preservation: PASS")
    print("Visual review: PENDING")
    print(f"Runtime: {summary['runtime_seconds']:.3f} seconds")
    print("Output:", output.relative_to(ROOT))
    print("Summary SHA256:", sha256(report))


def __file_path():
    from pathlib import Path
    return Path(__file__)


if __name__ == "__main__":
    main()
