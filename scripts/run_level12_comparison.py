"""Aakriti Level 12.6: Comparative sparse reconstruction evaluation."""

from datetime import datetime
from pathlib import Path

import pandas as pd

from verify_level12_inputs import (
    ROOT,
    RUNS,
    BRANCHES,
    require,
    relative,
    sha256,
    read_json,
    verify_metadata,
    load_manifest,
    verify_model_files,
)

from run_level12_sparse_geometry import (
    EXTRACTION,
    REPROJECTION,
    CAMERA_RUN,
    CAMERA_SHA256,
    verify_source,
    verify_reprojection,
    verify_camera_source,
    save_json,
)

from run_level12_reprojection import (
    SOURCE_SHA256 as EXTRACTION_SHA256,
)

from run_level12_camera_quality import (
    REPROJECTION_SHA256,
)


GEOMETRY = (
    RUNS / "sparse-quality-geometry-20261219-102426-574539"
)

GEOMETRY_SHA256 = (
    "5edf4441aa3e6a471c173fb29465508dc"
    "60f771bde87dc25a13ff3a34c91574b"
)


def verify_geometry():

    path = GEOMETRY / "summary.json"

    require(
        sha256(path) == GEOMETRY_SHA256,
        "Geometry summary hash mismatch",
    )

    summary = read_json(path)

    require(
        summary["stage"] == "12.5"
        and summary["status"] == "PASS",
        "Geometry checkpoint invalid",
    )

    for rel, digest in summary["output_sha256"].items():

        artifact = ROOT / rel

        require(
            artifact.resolve().is_relative_to(GEOMETRY.resolve()),
            f"Unexpected geometry artifact: {artifact}",
        )

        require(
            sha256(artifact) == digest,
            f"Geometry artifact fingerprint mismatch: {artifact}",
        )

    print("Level 12.5 fingerprints: PASS")

    return summary


def compare_branch(branch, extraction, reprojection,
                   cameras, geometry):

    e = extraction["branches"][branch]
    r = reprojection["branches"][branch]
    c = cameras["branches"][branch]
    g = geometry["branches"][branch]

    expected = BRANCHES[branch]

    require(
        e["registered_images"]
        == r["registered_images"]
        == c["registered_images"]
        == expected["registered_images"],
        f"Registration count mismatch: {branch}",
    )

    require(
        e["sparse_points"]
        == r["sparse_points"]
        == g["sparse_points"]
        == expected["sparse_points"],
        f"Point count mismatch: {branch}",
    )

    require(
        e["observations"]
        == r["observations"]
        == expected["observations"],
        f"Observation count mismatch: {branch}",
    )

    require(
        g["single_ring_points"]
        + g["two_ring_points"]
        + g["three_ring_points"]
        == g["sparse_points"],
        "Ring support count mismatch",
    )

    n = e["input_images"]
    points = e["sparse_points"]

    cross_ring = (
        g["two_ring_points"] + g["three_ring_points"]
    )

    obs_stats = r["observation_weighted_error_px"]

    point_stats = r["point_weighted_error_px"]

    common = next(
        row for row in reprojection["common_image_comparison"]
        if row["branch"] == branch
    )

    full_registration = e["registered_images"] == n

    physical_flags = (
        c["flag_counts"]["nonpositive_focal_flag"]
        + c["flag_counts"]["principal_point_outside_flag"]
        + c["flag_counts"]["radial_nonmonotonic_flag"]
    )

    if not full_registration:

        readiness = "INCOMPLETE_RECONSTRUCTION"

    elif physical_flags > 0 or r["invalid_projections"] > 0:

        readiness = "CAMERA_OR_PROJECTION_REVIEW_REQUIRED"

    else:

        readiness = "CONDITIONAL_DENSE_PILOT_CANDIDATE"

    return {
        "branch": branch,
        "input_images": n,
        "registered_images": e["registered_images"],
        "registration_rate_percent":
            100 * e["registered_images"] / n,

        "bottom_registered": next(
            row["registered_images"]
            for row in e["rings"] if row["ring"] == "bottom"
        ),

        "mid_registered": next(
            row["registered_images"]
            for row in e["rings"] if row["ring"] == "mid"
        ),

        "top_registered": next(
            row["registered_images"]
            for row in e["rings"] if row["ring"] == "top"
        ),

        "sparse_points": points,
        "observations": e["observations"],
        "mean_track_length": e["mean_track_length"],
        "mean_distinct_view_support":
            g["distinct_view_support"]["mean"],

        "repeated_image_tracks": g["repeated_image_tracks"],
        "repeated_image_track_percent":
            100 * g["repeated_image_tracks"] / points,

        "valid_projections": r["valid_projections"],
        "invalid_projections": r["invalid_projections"],
        "nonpositive_depths": r["nonpositive_depth_observations"],

        "point_mean_error_px": point_stats["mean"],
        "observation_mean_error_px": obs_stats["mean"],
        "observation_median_error_px": obs_stats["median"],
        "observation_std_error_px": obs_stats["std"],
        "observation_rmse_px": obs_stats["rmse"],
        "observation_p95_px": obs_stats["p95"],
        "observation_p99_px": obs_stats["p99"],

        "common_registered_images":
            common["common_registered_images"],
        "common_image_observations": common["observations"],
        "common_image_mean_error_px": common["mean"],

        "median_normalized_focal_length":
            c["normalized_focal_length"]["median"],
        "median_radial_k": c["radial_k"]["median"],
        "radial_k_iqr_flags":
            c["flag_counts"]["radial_k_iqr_flag"],

        "median_viewing_angle_deg":
            c["viewing_angle_deg"]["median"],

        "camera_diagnostic_flags": c["flagged_camera_records"],
        "physical_camera_flags": physical_flags,

        "median_normalized_nearest_neighbor":
            g["nearest_neighbor_normalized"]["median"],

        "median_best_effective_angle_deg":
            g["best_effective_triangulation_angle_deg"]["median"],

        "median_typical_effective_angle_deg":
            g["median_effective_triangulation_angle_deg"]["median"],

        "single_ring_points": g["single_ring_points"],
        "two_ring_points": g["two_ring_points"],
        "three_ring_points": g["three_ring_points"],

        "cross_ring_points": cross_ring,
        "cross_ring_points_percent":
            100 * cross_ring / points,

        "flagged_points": g["flagged_points"],
        "flagged_points_percent":
            100 * g["flagged_points"] / points,

        "radius_outlier_flags":
            g["flag_counts"]["normalized_radius_flag"],

        "nearest_neighbor_outlier_flags":
            g["flag_counts"]["nearest_neighbor_normalized_flag"],

        "points_removed": g["points_removed"],
        "dense_pilot_readiness": readiness,
    }


def radial_flag_overlap():

    flagged = {}

    for branch in ("learned", "hybrid"):

        table = pd.read_csv(
            CAMERA_RUN / branch / "camera_quality.csv"
        )

        flagged[branch] = set(
            int(i) for i in table.loc[
                table["radial_k_iqr_flag"] == True,
                "image_id",
            ]
        )

    return {
        "learned_flagged_images":
            sorted(flagged["learned"]),
        "hybrid_flagged_images":
            sorted(flagged["hybrid"]),
        "common_flagged_images":
            sorted(flagged["learned"] & flagged["hybrid"]),
        "learned_only_flagged_images":
            sorted(flagged["learned"] - flagged["hybrid"]),
        "hybrid_only_flagged_images":
            sorted(flagged["hybrid"] - flagged["learned"]),
        "common_flag_count":
            len(flagged["learned"] & flagged["hybrid"]),
    }


def main():

    print("===== LEVEL 12.6 COMPARATIVE EVALUATION =====")

    extraction = verify_source()

    verify_reprojection()
    reprojection = read_json(REPROJECTION / "summary.json")

    cameras = verify_camera_source()
    geometry = verify_geometry()

    verify_metadata()

    manifest = load_manifest()
    verify_model_files(manifest)

    comparison = {
        branch: compare_branch(
            branch,
            extraction,
            reprojection,
            cameras,
            geometry,
        )
        for branch in BRANCHES
    }

    learned = comparison["learned"]
    hybrid = comparison["hybrid"]

    selected_metrics = [
        "sparse_points",
        "observations",
        "point_mean_error_px",
        "observation_mean_error_px",
        "common_image_mean_error_px",
        "mean_distinct_view_support",
        "median_best_effective_angle_deg",
        "median_typical_effective_angle_deg",
        "cross_ring_points",
        "three_ring_points",
        "median_normalized_nearest_neighbor",
        "flagged_points",
        "radius_outlier_flags",
    ]

    deltas = []

    for metric in selected_metrics:

        baseline = learned[metric]
        proposed = hybrid[metric]

        deltas.append({
            "metric": metric,
            "learned": baseline,
            "hybrid": proposed,
            "absolute_difference": proposed - baseline,
            "relative_change_percent":
                100 * (proposed - baseline) / baseline
                if baseline != 0 else None,
        })

    overlap = radial_flag_overlap()

    # Project progression decision, not an accuracy ranking.
    eligible = (
        hybrid["dense_pilot_readiness"]
        == "CONDITIONAL_DENSE_PILOT_CANDIDATE"
    )

    decision = {
        "prototype_priority":
            "hybrid" if eligible else "REVIEW_REQUIRED",
        "comparison_baseline": "learned",
        "sift_role": "incomplete classical baseline",
        "next_stage": "13",
        "dense_execution_status": "NOT_RUN",
        "dense_success": "NOT_ESTABLISHED",
        "absolute_geometric_accuracy": "NOT_ESTABLISHED",
        "surface_completeness": "NOT_ESTABLISHED",
        "limitations": [
            "Single-object, single-run comparison.",
            "Camera calibration remains provisional.",
            "Some original images may have been cropped.",
            "Masks require final visual approval.",
            "Repeated-image tracks occur in all branches.",
            "No ground-truth geometry or measured scale.",
            "SIFT registration coverage differs substantially.",
            "Relative diagnostic flags are not accuracy thresholds.",
            "Hybrid radius-outlier flags exceed learned.",
            "Learned retains greater distinct-view support.",
            "Dense reconstruction remains untested.",
        ],
    }

    out = RUNS / (
        "sparse-quality-comparison-"
        + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )

    out.mkdir(exist_ok=False)

    pd.DataFrame(
        list(comparison.values())
    ).to_csv(
        out / "comparison.csv",
        index=False,
    )

    pd.DataFrame(deltas).to_csv(
        out / "hybrid_vs_learned.csv",
        index=False,
    )

    save_json(out / "radial_flag_overlap.json", overlap)

    save_json(out / "readiness.json", decision)

    # Confirm source preservation.
    verify_model_files(manifest)
    verify_metadata()

    summary = {
        "stage": "12.6",
        "status": "PASS",
        "object": "Buddha-S01",
        "assessor_sha256": sha256(Path(__file__)),
        "source_summaries": {
            relative(EXTRACTION / "summary.json"):
                EXTRACTION_SHA256,
            relative(REPROJECTION / "summary.json"):
                REPROJECTION_SHA256,
            relative(CAMERA_RUN / "summary.json"):
                CAMERA_SHA256,
            relative(GEOMETRY / "summary.json"):
                GEOMETRY_SHA256,
        },
        "branches": comparison,
        "hybrid_vs_learned": deltas,
        "radial_flag_overlap": overlap,
        "decision": decision,
        "original_models_unchanged": True,
        "output_sha256": {
            relative(path): sha256(path)
            for path in sorted(out.iterdir())
            if path.is_file()
        },
    }

    save_json(out / "summary.json", summary)

    print("\n===== COMPARATIVE RESULTS =====")

    fields = [
        "branch",
        "registered_images",
        "sparse_points",
        "point_mean_error_px",
        "mean_distinct_view_support",
        "cross_ring_points",
        "dense_pilot_readiness",
    ]

    print(
        pd.DataFrame(list(comparison.values()))[
            fields
        ].to_string(index=False)
    )

    print("\n===== HYBRID VS LEARNED =====")

    print(
        pd.DataFrame(deltas)[
            [
                "metric",
                "learned",
                "hybrid",
                "relative_change_percent",
            ]
        ].to_string(index=False)
    )

    print("\n===== RADIAL DISTORTION FLAG OVERLAP =====")

    print("Common flagged images:",
          overlap["common_flag_count"])

    print("Learned-only flags:",
          len(overlap["learned_only_flagged_images"]))

    print("Hybrid-only flags:",
          len(overlap["hybrid_only_flagged_images"]))

    print("\n===== LEVEL 12.6 COMPARISON: PASS =====")
    print("Branches compared:", len(comparison))
    print("Prototype priority:", decision["prototype_priority"])
    print("Comparison baseline:", decision["comparison_baseline"])
    print("Dense success: NOT_ESTABLISHED")
    print("Absolute accuracy: NOT_ESTABLISHED")
    print("Original models unchanged: PASS")
    print("Run:", relative(out))
    print("Summary SHA256:", sha256(out / "summary.json"))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n===== LEVEL 12.6 COMPARISON: FAIL =====")
        raise
    