"""Aakriti Level 15.5 - Normal preparation and downsampling."""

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

from run_level15_outlier_removal import geometry_metrics


SOURCE_RUN = (
    ROOT / "runs"
    / "point-cloud-clustering-20261219-142538-239731"
)

SOURCE_REPORT_HASH = (
    "c34cb6d5f3956733cf96dbe1c2f0b27ff2"
    "c90ab431b11c3976aaf49b759241e5"
)

SOURCE_COUNT = 633059

K = 12
BATCH_SIZE = 50000
WORKERS = 4

MIN_ABS_DOT = 0.85
MAX_TANGENT_OFFSET = 0.35
MIN_VOTES = 6
FLIP_CONSENSUS = 0.90
MAX_FLIP_FRACTION = 0.01

VOXEL_FACTOR = 2.0


def unit_normals(normals):
    lengths = np.linalg.norm(normals, axis=1)

    require(np.isfinite(lengths).all(),
            "Invalid normal length")

    require(np.all(lengths > 1e-12),
            "Zero-length normal detected")

    return normals / lengths[:, None]


def normal_diagnostics(points, normals, radius):

    tree = cKDTree(points)

    flags = np.zeros(len(points), dtype=bool)

    total_pairs = 0
    negative_pairs = 0
    eligible_pairs = 0
    opposite_pairs = 0
    signed_dot_sum = 0.0

    for first in range(0, len(points), BATCH_SIZE):

        last = min(first + BATCH_SIZE, len(points))

        distances, indices = tree.query(
            points[first:last],
            k=K + 1,
            workers=WORKERS
        )

        distances = distances[:, 1:]
        indices = indices[:, 1:]

        require(np.all(distances > 0),
                "Unexpected duplicate points")

        current = normals[first:last]
        nearby = normals[indices]

        dots = np.einsum(
            "bi,bki->bk",
            current,
            nearby
        )

        dots = np.clip(dots, -1, 1)

        near_mask = distances <= radius

        total_pairs += int(near_mask.sum())

        negative_pairs += int(
            np.count_nonzero(near_mask & (dots < 0))
        )

        signed_dot_sum += float(dots[near_mask].sum())

        delta = (
            points[indices]
            - points[first:last, None, :]
        )

        offsets_a = np.abs(
            np.einsum("bi,bki->bk", current, delta)
        ) / distances

        offsets_b = np.abs(
            np.einsum("bki,bki->bk", nearby, delta)
        ) / distances

        eligible = (
            near_mask
            & (np.abs(dots) >= MIN_ABS_DOT)
            & (offsets_a <= MAX_TANGENT_OFFSET)
            & (offsets_b <= MAX_TANGENT_OFFSET)
        )

        opposite = eligible & (dots < 0)

        eligible_count = eligible.sum(axis=1)
        opposite_count = opposite.sum(axis=1)

        votes = np.divide(
            opposite_count,
            eligible_count,
            out=np.zeros(len(current), dtype=float),
            where=eligible_count > 0
        )

        flags[first:last] = (
            (eligible_count >= MIN_VOTES)
            & (votes >= FLIP_CONSENSUS)
        )

        eligible_pairs += int(eligible.sum())
        opposite_pairs += int(opposite.sum())

    require(total_pairs > 0,
            "No nearby neighbor pairs")

    require(eligible_pairs > 0,
            "No eligible tangent neighbor pairs")

    return {
        "nearby_directed_pairs": total_pairs,
        "negative_dot_pct": (
            100.0 * negative_pairs / total_pairs
        ),
        "mean_signed_dot": (
            signed_dot_sum / total_pairs
        ),
        "eligible_tangent_pairs": eligible_pairs,
        "opposite_tangent_pairs": opposite_pairs,
        "opposite_tangent_pct": (
            100.0 * opposite_pairs / eligible_pairs
        ),
        "strong_flip_candidates": int(flags.sum()),
    }, flags


def save_cloud(path, points, colors, normals):

    cloud = o3d.geometry.PointCloud()

    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(colors)
    cloud.normals = o3d.utility.Vector3dVector(normals)

    require(
        o3d.io.write_point_cloud(str(path), cloud),
        f"Failed to write {path}"
    )

    loaded = o3d.io.read_point_cloud(str(path))

    require(
        np.array_equal(np.asarray(loaded.points), points),
        "Saved coordinates changed"
    )

    # PLY RGB representation quantizes colors to 8 bits.
    require(
        np.allclose(
            np.asarray(loaded.colors),
            colors,
            atol=0.5 / 255 + 1e-10,
            rtol=0
        ),
        "Unexpected color change"
    )

    require(
        np.allclose(
            np.asarray(loaded.normals),
            normals,
            atol=1e-12,
            rtol=0
        ),
        "Saved normals changed"
    )

    require(
        np.allclose(
            np.linalg.norm(
                np.asarray(loaded.normals),
                axis=1
            ),
            1.0,
            atol=1e-8,
            rtol=0
        ),
        "Saved normals are not unit-length"
    )

    return geometry_metrics(np.asarray(loaded.points))


def voxel_aggregate(points, colors, normals, voxel_size):

    origin = points.min(axis=0)

    grid = np.floor(
        (points - origin) / voxel_size
    ).astype(np.int64)

    _, representative, inverse, counts = np.unique(
        grid,
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True
    )

    inverse = inverse.reshape(-1)
    voxel_count = len(counts)

    def aggregate(values):

        result = np.column_stack([
            np.bincount(
                inverse,
                weights=values[:, axis],
                minlength=voxel_count
            )
            for axis in range(3)
        ])

        return result / counts[:, None]

    new_points = aggregate(points)

    new_colors = np.clip(
        aggregate(colors), 0, 1
    )

    mean_normals = aggregate(normals)

    coherence = np.linalg.norm(mean_normals, axis=1)

    # Avoid nearly cancelling or highly conflicting averages.
    fallback = coherence < 0.80

    mean_normals[fallback] = normals[
        representative[fallback]
    ]

    new_normals = unit_normals(mean_normals)

    displacement = np.linalg.norm(
        points - new_points[inverse],
        axis=1
    )

    return {
        "points": new_points,
        "colors": new_colors,
        "normals": new_normals,
        "inverse": inverse,
        "counts": counts,
        "representative": representative,
        "origin": origin,
        "fallback_count": int(fallback.sum()),
        "displacement_median": float(
            np.median(displacement)
        ),
        "displacement_p95": float(
            np.percentile(displacement, 95)
        ),
        "displacement_max": float(displacement.max()),
    }


def make_plot(output, candidates):

    rng = np.random.default_rng(42)

    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 9),
        constrained_layout=True
    )

    pairs = [(0, 1), (0, 2), (1, 2)]
    names = ["X", "Y", "Z"]

    for row, (name, points, normals) in enumerate(candidates):

        sample = rng.choice(
            len(points),
            size=min(100000, len(points)),
            replace=False
        )

        normal_colors = np.clip(
            (normals[sample] + 1.0) / 2.0,
            0, 1
        )

        for col, (a, b) in enumerate(pairs):

            ax = axes[row, col]

            ax.scatter(
                points[sample, a],
                points[sample, b],
                c=normal_colors,
                s=0.5,
                linewidths=0,
                rasterized=True
            )

            ax.set_title(
                f"{name}: {names[a]}-{names[b]}"
            )

            ax.set_xlabel(names[a])
            ax.set_ylabel(names[b])
            ax.set_aspect("equal")

    fig.suptitle(
        "Normal direction colors: RGB = (normal + 1) / 2"
    )

    fig.savefig(
        output / "normal_comparison.png",
        dpi=170
    )

    plt.close(fig)


def main():

    start = time.perf_counter()

    print("\n===== LEVEL 15.5 NORMAL PREPARATION =====")

    print("\n[1/6] Verifying pinned inputs")

    source_report = SOURCE_RUN / "summary.json"

    require(sha256(source_report) == SOURCE_REPORT_HASH,
            "Clustering report hash mismatch")

    require(sha256(RAW) == EXPECTED_HASH,
            "Raw cloud hash mismatch")

    parent = json.loads(
        source_report.read_text(encoding="utf-8")
    )

    require(parent["status"] == "PASS",
            "Level 15.4 did not pass")

    source = SOURCE_RUN / "cleaned.ply"
    index_file = SOURCE_RUN / "original_indices.npz"

    source_hash = parent["artifacts"]["cleaned.ply"]

    require(sha256(source) == source_hash,
            "Cleaned cloud hash mismatch")

    require(
        sha256(index_file)
        == parent["artifacts"]["original_indices.npz"],
        "Original index hash mismatch"
    )

    cloud = o3d.io.read_point_cloud(str(source))

    points = np.asarray(cloud.points)
    colors = np.asarray(cloud.colors)
    input_normals = np.asarray(cloud.normals)

    require(len(points) == SOURCE_COUNT,
            "Unexpected cleaned point count")

    require(cloud.has_colors() and cloud.has_normals(),
            "Missing colors or normals")

    require(np.isfinite(points).all(),
            "Invalid coordinates")

    require(np.isfinite(colors).all(),
            "Invalid colors")

    with np.load(index_file, allow_pickle=False) as data:
        original_indices = data["retained_indices"]

    require(
        original_indices.shape == (SOURCE_COUNT,),
        "Invalid original index mapping"
    )

    require(
        np.all(np.diff(original_indices) > 0),
        "Invalid original index order"
    )

    require(
        original_indices.min() >= 0
        and original_indices.max() < EXPECTED_COUNT,
        "Original indices outside raw cloud"
    )

    input_median = parent["geometry"]["nearest_median"]
    input_p95 = parent["geometry"]["nearest_p95"]

    voxel_size = VOXEL_FACTOR * input_median
    normal_radius = 2.0 * input_p95

    print(f"Source points: {len(points):,}")
    print(f"Voxel size: {voxel_size:.10f}")
    print(f"Normal neighborhood radius: {normal_radius:.10f}")

    print("\n[2/6] Assessing existing COLMAP normals")

    normals = unit_normals(input_normals)

    before, flags = normal_diagnostics(
        points, normals, normal_radius
    )

    proposed_count = int(flags.sum())

    print("Strong flip candidates:", proposed_count)

    print(
        "Original opposite tangent pairs:",
        f"{before['opposite_tangent_pct']:.6f}%"
    )

    print("\n[3/6] Evaluating conservative sign correction")

    refined = normals.copy()

    applied = np.zeros(len(points), dtype=bool)

    decision = "PRESERVE_EXISTING_DIRECTIONS"

    if (
        proposed_count > 0
        and proposed_count / len(points) <= MAX_FLIP_FRACTION
    ):

        trial = normals.copy()
        trial[flags] *= -1

        trial_metrics, _ = normal_diagnostics(
            points, trial, normal_radius
        )

        if (
            trial_metrics["opposite_tangent_pairs"]
            < before["opposite_tangent_pairs"]
            and trial_metrics["negative_dot_pct"]
            <= before["negative_dot_pct"]
            and trial_metrics["mean_signed_dot"]
            >= before["mean_signed_dot"]
        ):

            refined = trial
            applied = flags.copy()

            decision = "CONSERVATIVE_FLIPS_ACCEPTED"

        else:
            decision = "PROPOSED_FLIPS_REJECTED"

    elif proposed_count > 0:

        decision = "FLIPS_EXCEED_AUTOMATIC_LIMIT"

    after, _ = normal_diagnostics(
        points, refined, normal_radius
    )

    print("Normal decision:", decision)
    print("Applied flips:", int(applied.sum()))

    print("\n[4/6] Preparing full-resolution candidate")

    timestamp = datetime.now().strftime(
        "%Y%m%d-%H%M%S-%f"
    )

    output = (
        ROOT / "runs"
        / f"point-cloud-normals-{timestamp}"
    )

    output.mkdir(parents=True, exist_ok=False)

    full_path = output / "full_resolution.ply"

    full_geometry = save_cloud(
        full_path, points, colors, refined
    )

    np.savez_compressed(
        output / "full_resolution_indices.npz",
        original_indices=original_indices,
        flipped_original_indices=original_indices[applied]
    )

    print("\n[5/6] Evaluating voxel downsampling")

    voxel = voxel_aggregate(
        points, colors, refined, voxel_size
    )

    voxel_path = output / "voxel_downsampled.ply"

    voxel_geometry = save_cloud(
        voxel_path,
        voxel["points"],
        voxel["colors"],
        voxel["normals"]
    )

    voxel_normal_metrics, _ = normal_diagnostics(
        voxel["points"],
        voxel["normals"],
        normal_radius
    )

    np.savez_compressed(
        output / "voxel_mapping.npz",
        original_indices=original_indices,
        voxel_id=voxel["inverse"],
        voxel_counts=voxel["counts"],
        representative_original_indices=(
            original_indices[voxel["representative"]]
        )
    )

    make_plot(output, [
        ("Full resolution", points, refined),
        (
            "Voxel downsampled",
            voxel["points"],
            voxel["normals"]
        ),
    ])

    print("\n[6/6] Verifying input preservation")

    require(sha256(RAW) == EXPECTED_HASH,
            "Raw cloud changed")

    require(sha256(source) == source_hash,
            "Cleaned input changed")

    require(
        sha256(source_report) == SOURCE_REPORT_HASH,
        "Clustering report changed"
    )

    require(
        sha256(index_file)
        == parent["artifacts"]["original_indices.npz"],
        "Source indices changed"
    )

    artifacts = {
        path.name: sha256(path)
        for path in output.iterdir()
        if path.is_file()
    }

    summary = {
        "level": "15.5",
        "object": "Buddha-S01",
        "branch": "hybrid",
        "status": "PASS",

        "source_sha256": source_hash,
        "source_report_sha256": SOURCE_REPORT_HASH,
        "raw_sha256": EXPECTED_HASH,

        "source_points": len(points),
        "raw_cloud_unchanged": True,
        "source_cloud_unchanged": True,

        "normal_parameters": {
            "neighbors": K,
            "radius": normal_radius,
            "minimum_absolute_dot": MIN_ABS_DOT,
            "maximum_tangent_offset_ratio":
                MAX_TANGENT_OFFSET,
            "minimum_votes": MIN_VOTES,
            "flip_consensus": FLIP_CONSENSUS,
            "max_flip_fraction": MAX_FLIP_FRACTION,
        },

        "normal_assessment_before": before,
        "normal_assessment_after": after,
        "normal_decision": decision,
        "normal_flips_applied": int(applied.sum()),

        "full_resolution": {
            "geometry": full_geometry,
            "point_count": len(points),
            "original_coordinates_preserved": True,
            "normal_metrics": after,
        },

        "voxel_downsampled": {
            "geometry": voxel_geometry,
            "point_count": len(voxel["points"]),
            "voxel_size": voxel_size,
            "voxel_origin": voxel["origin"].tolist(),
            "voxel_factor": VOXEL_FACTOR,

            "retention_pct": (
                100.0 * len(voxel["points"]) / len(points)
            ),

            "fallback_normals": voxel["fallback_count"],

            "source_to_voxel_centroid_median":
                voxel["displacement_median"],

            "source_to_voxel_centroid_p95":
                voxel["displacement_p95"],

            "source_to_voxel_centroid_max":
                voxel["displacement_max"],

            "normal_metrics": voxel_normal_metrics,
            "coordinates_are_aggregated": True,
        },

        "global_outward_orientation": "NOT_ESTABLISHED",
        "normal_reestimation_applied": False,
        "absolute_accuracy": "NOT_ESTABLISHED",
        "visual_review": "PENDING",

        "artifacts": artifacts,
        "script_sha256": sha256(Path(__file__)),
        "runtime_seconds": time.perf_counter() - start,
    }

    report = output / "summary.json"

    with report.open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)

    print("\n===== NORMAL CONSISTENCY =====")

    print("Decision:", decision)
    print("Proposed flips:", proposed_count)
    print("Applied flips:", int(applied.sum()))

    for name, result in [
        ("Original", before),
        ("Prepared full", after),
        ("Voxel", voxel_normal_metrics),
    ]:

        print(
            f"{name} | "
            f"Mean signed dot={result['mean_signed_dot']:.6f} | "
            f"Negative dot={result['negative_dot_pct']:.6f}% | "
            f"Opposite tangent={result['opposite_tangent_pct']:.6f}%"
        )

    print("\n===== CANDIDATE COMPARISON =====")

    print("Full-resolution points:", len(points))
    print("Voxel points:", len(voxel["points"]))

    print(
        f"Voxel retention: "
        f"{summary['voxel_downsampled']['retention_pct']:.4f}%"
    )

    print("Voxel normal fallback count:",
          voxel["fallback_count"])

    print("Voxel displacement P95:",
          voxel["displacement_p95"])

    print("Voxel displacement maximum:",
          voxel["displacement_max"])

    print("Full NN median:",
          full_geometry["nearest_median"])

    print("Voxel NN median:",
          voxel_geometry["nearest_median"])

    print("\n===== LEVEL 15.5: PASS =====")
    print("Candidates generated: 2")
    print("Unit-length normals: PASS")
    print("Raw cloud preservation: PASS")
    print("Cleaned input preservation: PASS")
    print("Global outward orientation: NOT_ESTABLISHED")
    print("Visual review: PENDING")
    print(f"Runtime: {summary['runtime_seconds']:.3f} seconds")
    print("Output:", output.relative_to(ROOT))
    print("Summary SHA256:", sha256(report))


if __name__ == "__main__":
    main()
