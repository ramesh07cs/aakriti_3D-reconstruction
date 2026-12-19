"""Aakriti Level 15.2 - Read-only point cloud diagnostics."""

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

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


INPUT_REPORT = (
    ROOT / "runs"
    / "point-cloud-inputs-20261219-141605-363851"
    / "summary.json"
)

INPUT_REPORT_HASH = (
    "fa8297e77a86e2c1826a9df449747b160"
    "baa57815574b5c5747ee32b2029cbf9"
)

K = 20
RADIUS_K = 8
BATCH_SIZE = 50000
WORKERS = 4
SEED = 42


def statistics(values):
    return {
        "min": float(np.min(values)),
        "p01": float(np.percentile(values, 1)),
        "p05": float(np.percentile(values, 5)),
        "p25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "p75": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
    }


def flag_summary(flags):
    count = int(np.count_nonzero(flags))

    return {
        "flagged_points": count,
        "flagged_pct": 100.0 * count / len(flags),
        "potential_retained_points": len(flags) - count,
        "potential_retention_pct": (
            100.0 * (len(flags) - count) / len(flags)
        ),
    }


def make_plots(output, points, colors, nearest,
               radius_dist, mean_dist, spatial_flags):

    rng = np.random.default_rng(SEED)

    sample = rng.choice(
        len(points),
        size=min(100000, len(points)),
        replace=False
    )

    # Include spatial extremes in the diagnostic views.
    sample = np.union1d(
        sample,
        np.flatnonzero(spatial_flags)
    )

    axes_pairs = [(0, 1), (0, 2), (1, 2)]
    names = ["X", "Y", "Z"]

    fig, axes = plt.subplots(
        2, 3, figsize=(16, 10),
        constrained_layout=True
    )

    log_spacing = np.log10(radius_dist[sample])
    vmin, vmax = np.percentile(log_spacing, [5, 99])

    for col, (a, b) in enumerate(axes_pairs):

        ax = axes[0, col]

        ax.scatter(
            points[sample, a],
            points[sample, b],
            c=colors[sample],
            s=0.4,
            linewidths=0,
            rasterized=True
        )

        ax.set_title(f"RGB: {names[a]}-{names[b]}")
        ax.set_xlabel(names[a])
        ax.set_ylabel(names[b])
        ax.set_aspect("equal")

        ax = axes[1, col]

        scatter = ax.scatter(
            points[sample, a],
            points[sample, b],
            c=log_spacing,
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            s=0.5,
            linewidths=0,
            rasterized=True
        )

        ax.set_title(
            f"Local spacing: {names[a]}-{names[b]}"
        )

        ax.set_xlabel(names[a])
        ax.set_ylabel(names[b])
        ax.set_aspect("equal")

    fig.colorbar(
        scatter,
        ax=axes[1, :].tolist(),
        label="log10(distance to 8th neighbor)"
    )

    fig.suptitle(
        "Buddha-S01: Raw Point Cloud Diagnostics"
    )

    fig.savefig(
        output / "spatial_diagnostics.png",
        dpi=160
    )

    plt.close(fig)

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 4),
        constrained_layout=True
    )

    datasets = [
        ("Nearest neighbor", nearest),
        ("Mean distance to 20 neighbors", mean_dist),
        ("Distance to 8th neighbor", radius_dist),
    ]

    for ax, (title, values) in zip(axes, datasets):
        ax.hist(
            np.log10(values),
            bins=100,
            color="#3973ac"
        )

        ax.set_title(title)
        ax.set_xlabel("log10(normalized distance)")
        ax.set_ylabel("Point count")

    fig.savefig(
        output / "distance_distributions.png",
        dpi=160
    )

    plt.close(fig)


def main():
    start = time.perf_counter()

    print("\n===== LEVEL 15.2 DIAGNOSTICS =====")

    print("\n[1/6] Verifying pinned inputs")

    require(RAW.is_file(), "Missing raw cloud")
    require(sha256(RAW) == EXPECTED_HASH,
            "Raw cloud hash mismatch")

    require(INPUT_REPORT.is_file(),
            "Missing Level 15.1 report")

    require(
        sha256(INPUT_REPORT) == INPUT_REPORT_HASH,
        "Level 15.1 report hash mismatch"
    )

    previous = json.loads(
        INPUT_REPORT.read_text(encoding="utf-8")
    )

    require(previous["status"] == "PASS",
            "Level 15.1 did not pass")

    require(previous["point_count"] == EXPECTED_COUNT,
            "Previous point count mismatch")

    cloud = o3d.io.read_point_cloud(str(RAW))

    points = np.asarray(cloud.points)
    colors = np.asarray(cloud.colors)

    count = len(points)

    require(count == EXPECTED_COUNT,
            f"Unexpected point count: {count}")

    require(np.isfinite(points).all(),
            "Invalid coordinates")

    require(colors.shape == (count, 3),
            "Missing or invalid colors")

    require(np.isfinite(colors).all(),
            "Invalid colors")

    print(f"Verified points: {count:,}")

    print("\n[2/6] Computing full-cloud neighborhoods")

    tree = cKDTree(points)

    nearest = np.empty(count, dtype=np.float64)
    mean_dist = np.empty(count, dtype=np.float64)
    radius_dist = np.empty(count, dtype=np.float64)

    for first in range(0, count, BATCH_SIZE):

        last = min(first + BATCH_SIZE, count)

        distances, _ = tree.query(
            points[first:last],
            k=K + 1,
            workers=WORKERS
        )

        # Column zero is the query point itself.
        require(np.all(distances[:, 0] == 0),
                "Unexpected self-neighbor distance")

        nearest[first:last] = distances[:, 1]

        mean_dist[first:last] = np.mean(
            distances[:, 1:], axis=1
        )

        radius_dist[first:last] = distances[:, RADIUS_K]

        print(f"Processed {last:,}/{count:,}")

    for name, values in [
        ("nearest", nearest),
        ("mean", mean_dist),
        ("radius", radius_dist),
    ]:
        require(np.isfinite(values).all(),
                f"Invalid {name} distances")

        require(np.all(values > 0),
                f"Nonpositive {name} distances")

    print("\n[3/6] Deriving candidate thresholds")

    local_density = RADIUS_K / (
        np.pi * radius_dist ** 2
    )

    nearest_stats = statistics(nearest)
    sor_stats = statistics(mean_dist)
    radius_stats = statistics(radius_dist)

    sor_candidates = {}

    for sigma in (2.0, 3.0):

        threshold = (
            sor_stats["mean"] + sigma * sor_stats["std"]
        )

        flags = mean_dist > threshold

        sor_candidates[str(sigma)] = {
            "std_ratio": sigma,
            "threshold": threshold,
            **flag_summary(flags)
        }

    radius_candidates = {}

    for percentile in (95, 99):

        radius = float(
            np.percentile(radius_dist, percentile)
        )

        flags = radius_dist > radius

        radius_candidates[str(percentile)] = {
            "percentile": percentile,
            "radius": radius,
            "minimum_other_neighbors": RADIUS_K,
            **flag_summary(flags)
        }

    print("\n[4/6] Assessing spatial extremes")

    raw_min = points.min(axis=0)
    raw_max = points.max(axis=0)

    robust_min = np.percentile(points, 0.5, axis=0)
    robust_max = np.percentile(points, 99.5, axis=0)

    axis_flags = (
        (points < robust_min) |
        (points > robust_max)
    )

    spatial_flags = np.any(axis_flags, axis=1)

    spatial = {
        "raw_min": raw_min.tolist(),
        "raw_max": raw_max.tolist(),
        "raw_extent": (raw_max - raw_min).tolist(),

        "robust_min_p005": robust_min.tolist(),
        "robust_max_p995": robust_max.tolist(),

        "robust_extent": (
            robust_max - robust_min
        ).tolist(),

        "flagged_by_axis": (
            np.sum(axis_flags, axis=0).tolist()
        ),

        **flag_summary(spatial_flags),
    }

    print("\n[5/6] Saving measurements and plots")

    timestamp = datetime.now().strftime(
        "%Y%m%d-%H%M%S-%f"
    )

    output = (
        ROOT / "runs"
        / f"point-cloud-diagnostics-{timestamp}"
    )

    output.mkdir(parents=True, exist_ok=False)

    metrics_file = output / "point_metrics.npz"

    np.savez_compressed(
        metrics_file,
        original_index=np.arange(count, dtype=np.int64),
        nearest_distance=nearest,
        mean_distance_k20=mean_dist,
        distance_to_neighbor_k8=radius_dist,
        local_surface_density_proxy=local_density,
        spatial_flag=spatial_flags,
    )

    make_plots(
        output,
        points,
        colors,
        nearest,
        radius_dist,
        mean_dist,
        spatial_flags
    )

    print("\n[6/6] Confirming input preservation")

    final_hash = sha256(RAW)

    require(final_hash == EXPECTED_HASH,
            "Raw cloud changed")

    require(
        sha256(INPUT_REPORT) == INPUT_REPORT_HASH,
        "Level 15.1 report changed"
    )

    summary = {
        "level": "15.2",
        "object": "Buddha-S01",
        "branch": "hybrid",
        "status": "PASS",
        "input_file": RAW.relative_to(ROOT).as_posix(),
        "input_sha256": final_hash,

        "level15_1_summary": (
            INPUT_REPORT.relative_to(ROOT).as_posix()
        ),

        "level15_1_summary_sha256": INPUT_REPORT_HASH,

        "point_count": count,
        "points_removed": 0,
        "raw_cloud_unchanged": True,

        "parameters": {
            "sor_neighbors_excluding_self": K,
            "radius_neighbors_excluding_self": RADIUS_K,
            "batch_size": BATCH_SIZE,
            "workers": WORKERS,
            "plot_seed": SEED,
            "distance_units": "normalized reconstruction units",
        },

        "full_cloud_nearest_neighbor": nearest_stats,
        "mean_neighbor_distance_k20": sor_stats,
        "radius_distance_k8": radius_stats,

        "local_surface_density_proxy": {
            "definition": "8 / (pi * eighth_neighbor_distance^2)",
            "statistics": statistics(local_density),
            "physical_density_validated": False,
        },

        "sor_candidates": sor_candidates,
        "radius_candidates": radius_candidates,
        "spatial_diagnostics": spatial,

        "candidate_flags_are_confirmed_outliers": False,
        "thresholds_selected": False,
        "absolute_accuracy": "NOT_ESTABLISHED",

        "artifacts": {
            name: sha256(output / name)
            for name in [
                "point_metrics.npz",
                "spatial_diagnostics.png",
                "distance_distributions.png",
            ]
        },

        "script_sha256": sha256(Path(__file__)),
        "runtime_seconds": time.perf_counter() - start
    }

    report = output / "summary.json"

    with report.open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
        file.write("\n")

    print("\n===== FULL-CLOUD NN STATISTICS =====")

    for key in ("p01", "p05", "median", "p95", "p99", "max"):
        print(f"{key}: {nearest_stats[key]:.10f}")

    print("\n===== SOR CANDIDATES =====")

    for key, result in sor_candidates.items():
        print(
            f"Sigma={key} | "
            f"Threshold={result['threshold']:.10f} | "
            f"Flagged={result['flagged_points']:,} | "
            f"Retention={result['potential_retention_pct']:.4f}%"
        )

    print("\n===== RADIUS CANDIDATES =====")

    for key, result in radius_candidates.items():
        print(
            f"P{key} | "
            f"Radius={result['radius']:.10f} | "
            f"Flagged={result['flagged_points']:,} | "
            f"Retention={result['potential_retention_pct']:.4f}%"
        )

    print("\n===== SPATIAL DIAGNOSTICS =====")
    print("Raw extent:", spatial["raw_extent"])
    print("Robust extent:", spatial["robust_extent"])
    print("Flagged by axis:", spatial["flagged_by_axis"])
    print(
        "Spatial extremes:",
        spatial["flagged_points"]
    )

    print("\n===== LEVEL 15.2: PASS =====")
    print("Points assessed:", count)
    print("Points removed: 0")
    print("Raw preservation: PASS")
    print(f"Runtime: {summary['runtime_seconds']:.3f} seconds")
    print("Output:", output.relative_to(ROOT))
    print("Summary SHA256:", sha256(report))


if __name__ == "__main__":
    main()
