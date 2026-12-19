"""Aakriti Level 12.3: Independent reprojection error assessment."""

import json
from datetime import datetime

import numpy as np
import pandas as pd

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


SOURCE = (
    RUNS / "sparse-quality-extraction-20261219-101520-931107"
)

SOURCE_SHA256 = (
    "d30ce25e7ae098d462b6f5a537937da13"
    "792e413d8a55d320a853de1bb079de4"
)

COLORS = {
    "sift": "#D6A14C",
    "learned": "#748FBF",
    "hybrid": "#269A86",
}


def statistics(values):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            "count": 0,
            **{
                key: None for key in (
                    "min", "mean", "median", "std",
                    "rmse", "p25", "p75", "p90",
                    "p95", "p99", "max",
                )
            },
        }

    return {
        "count": int(len(values)),
        "min": float(values.min()),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": float(values.std(ddof=0)),
        "rmse": float(np.sqrt(np.mean(values ** 2))),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
    }


def save_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def verify_source():

    summary_path = SOURCE / "summary.json"

    require(
        sha256(summary_path) == SOURCE_SHA256,
        "Level 12.2 summary hash mismatch",
    )

    summary = read_json(summary_path)

    require(
        summary["stage"] == "12.2"
        and summary["status"] == "PASS",
        "Level 12.2 checkpoint invalid",
    )

    require(
        len(summary["output_sha256"]) == 21,
        "Unexpected number of extraction artifacts",
    )

    for rel, digest in summary["output_sha256"].items():

        path = ROOT / rel

        require(
            path.resolve().is_relative_to(SOURCE.resolve()),
            f"Invalid source path: {path}",
        )

        require(
            sha256(path) == digest,
            f"Extraction artifact mismatch: {path}",
        )

    print("Level 12.2 source fingerprints: PASS")

    return summary


def assess_branch(branch, out):

    source = SOURCE / branch
    expected = BRANCHES[branch]

    images = pd.read_csv(source / "images.csv")

    cameras = pd.read_csv(
        source / "cameras.csv"
    ).set_index("camera_id", verify_integrity=True)

    poses = pd.read_csv(
        source / "poses.csv"
    ).set_index("image_id", verify_integrity=True)

    points = pd.read_csv(source / "points.csv")

    obs = pd.read_csv(source / "observations.csv")

    require(
        len(obs) == expected["observations"],
        f"Observation count mismatch: {branch}",
    )

    require(
        len(points) == expected["sparse_points"],
        f"Point count mismatch: {branch}",
    )

    require(
        not obs.duplicated(["image_id", "point2D_idx"]).any(),
        "Duplicate observations",
    )

    require(
        points["point3D_id"].is_unique,
        "Duplicate sparse point IDs",
    )

    registered = set(
        images.loc[images["registered"] == 1, "image_id"]
    )

    require(
        registered == set(poses.index),
        "Registered pose inventory mismatch",
    )

    require(
        set(obs["image_id"]).issubset(registered),
        "Invalid observation image reference",
    )

    work = obs.merge(
        points[["point3D_id", "x", "y", "z"]],
        on="point3D_id",
        how="left",
        validate="many_to_one",
    )

    require(
        np.isfinite(work[["x", "y", "z"]]).all().all(),
        "Missing or invalid 3D coordinates",
    )

    work["projected_x_px"] = np.nan
    work["projected_y_px"] = np.nan
    work["depth_sfm"] = np.nan
    work["error_px"] = np.nan
    work["projection_valid"] = False

    rotation_fields = [
        f"r{i}{j}"
        for i in range(3)
        for j in range(3)
    ]

    # Project all observations, grouped by camera.
    for image_id, group in work.groupby("image_id"):

        pose = poses.loc[image_id]
        camera = cameras.loc[int(pose["camera_id"])]

        require(
            camera["model"] == "SIMPLE_RADIAL",
            "Unexpected projection model",
        )

        R = pose[rotation_fields].to_numpy(
            dtype=float
        ).reshape(3, 3)

        t = pose[["tx", "ty", "tz"]].to_numpy(dtype=float)

        xyz = group[["x", "y", "z"]].to_numpy(dtype=float)

        xyz_cam = xyz @ R.T + t

        depth = xyz_cam[:, 2]

        positive = (
            np.isfinite(xyz_cam).all(axis=1)
            & (depth > 0)
        )

        projected = np.full((len(group), 2), np.nan)

        with np.errstate(divide="ignore", invalid="ignore",
                         over="ignore"):

            uv = xyz_cam[positive, :2] / depth[positive, None]

            radius_squared = np.sum(uv ** 2, axis=1)

            distortion = 1 + (
                float(camera["radial_k"]) * radius_squared
            )

            projected[positive] = (
                float(camera["focal_length_px"])
                * uv
                * distortion[:, None]
                + np.array([
                    camera["cx_px"],
                    camera["cy_px"],
                ], dtype=float)
            )

            observed = group[
                ["x_px", "y_px"]
            ].to_numpy(dtype=float)

            error = np.linalg.norm(
                projected - observed,
                axis=1,
            )

        valid = (
            positive
            & np.isfinite(projected).all(axis=1)
            & np.isfinite(error)
        )

        projected[~valid] = np.nan
        error[~valid] = np.nan

        work.loc[group.index, "projected_x_px"] = projected[:, 0]
        work.loc[group.index, "projected_y_px"] = projected[:, 1]
        work.loc[group.index, "depth_sfm"] = depth
        work.loc[group.index, "error_px"] = error
        work.loc[group.index, "projection_valid"] = valid

    # Per-observation numerical results.
    work.to_csv(
        out / "observation_errors.csv",
        index=False,
    )

    # Per-point mean and maximum residual.
    per_point = (
        work.groupby("point3D_id")["error_px"]
        .agg(
            valid_observations="count",
            recomputed_mean_error_px="mean",
            maximum_observation_error_px="max",
        )
        .reset_index()
    )

    point_errors = points.merge(
        per_point,
        on="point3D_id",
        how="left",
        validate="one_to_one",
    )

    complete = (
        point_errors["valid_observations"]
        == point_errors["track_length"]
    )

    point_errors["all_projections_valid"] = complete

    # Do not compare partial-track means with full-track errors.
    point_errors.loc[
        ~complete, "recomputed_mean_error_px"
    ] = np.nan

    point_errors["stored_error_difference_px"] = (
        point_errors["recomputed_mean_error_px"]
        - point_errors["stored_error_px"]
    )

    point_errors.to_csv(
        out / "point_errors.csv",
        index=False,
    )

    # High-error diagnostic: upper 5% of complete point means.
    # This is a relative flag, not a rejection threshold.
    point_stats = statistics(
        point_errors["recomputed_mean_error_px"]
    )

    point_p95 = point_stats["p95"]

    if point_p95 is None:
        high_error = point_errors.iloc[0:0].copy()
    else:
        high_error = point_errors[
            point_errors["recomputed_mean_error_px"] >= point_p95
        ].sort_values(
            "recomputed_mean_error_px", ascending=False
        )

    high_error.to_csv(
        out / "high_error_points.csv",
        index=False,
    )

    # Per-image assessment includes unregistered images.
    image_rows = []

    for row in images.to_dict("records"):

        image_id = row["image_id"]

        group = work[work["image_id"] == image_id]

        image_rows.append({
            "image_id": int(image_id),
            "image_name": row["image_name"],
            "ring": row["ring"],
            "registered": int(row["registered"]),
            "observations": int(len(group)),
            "invalid_projections":
                int((~group["projection_valid"]).sum()),
            **statistics(group["error_px"]),
        })

    image_errors = pd.DataFrame(image_rows)

    image_errors.to_csv(
        out / "image_errors.csv",
        index=False,
    )

    observation_stats = statistics(work["error_px"])

    result = {
        "branch": branch,
        "registered_images": len(registered),
        "registration_rate_percent":
            100.0 * len(registered) / len(images),
        "sparse_points": len(points),
        "observations": len(work),
        "valid_projections":
            int(work["projection_valid"].sum()),
        "invalid_projections":
            int((~work["projection_valid"]).sum()),
        "nonpositive_depth_observations":
            int((work["depth_sfm"] <= 0).sum()),
        "complete_point_tracks": int(complete.sum()),
        "incomplete_projection_tracks": int((~complete).sum()),
        "observation_weighted_error_px": observation_stats,
        "point_weighted_error_px": point_stats,
        "stored_point_error_px":
            statistics(points["stored_error_px"]),
        "absolute_stored_error_difference_px":
            statistics(abs(point_errors["stored_error_difference_px"])),
        "high_error_point_rule": "complete point mean >= branch P95",
        "high_error_point_threshold_px": point_p95,
        "high_error_points": len(high_error),
    }

    save_json(out / "summary.json", result)

    print(f"\n===== {branch.upper()} =====")
    print("Valid projections:", result["valid_projections"])
    print("Invalid projections:", result["invalid_projections"])
    print("Nonpositive depths:",
          result["nonpositive_depth_observations"])

    print("Observation mean:", observation_stats["mean"])
    print("Observation median:", observation_stats["median"])
    print("Observation RMSE:", observation_stats["rmse"])
    print("Observation P95:", observation_stats["p95"])
    print("Observation P99:", observation_stats["p99"])
    print("Point mean:", point_stats["mean"])
    print("Stored point mean:",
          result["stored_point_error_px"]["mean"])
    print("Stored error max absolute difference:",
          result["absolute_stored_error_difference_px"]["max"])
    print("High-error points:", len(high_error))

    return result, work, registered, image_errors


def create_plots(data, out):

    values = {
        branch: work.loc[
            work["projection_valid"], "error_px"
        ].to_numpy(dtype=float)
        for branch, work in data.items()
    }

    pooled = np.concatenate(list(values.values()))

    require(len(pooled) > 0, "No valid errors to plot")

    # Common plotting range; tails remain in numerical results.
    upper = max(float(np.percentile(pooled, 99)), 1e-12)

    bins = np.linspace(0, upper, 51)

    fig, ax = plt.subplots(figsize=(10, 5))

    tails = {}

    for branch, errors in values.items():

        if not len(errors):
            tails[branch] = None
            continue

        tail = 100.0 * np.mean(errors > upper)
        tails[branch] = float(tail)

        ax.hist(
            errors,
            bins=bins,
            weights=np.full(len(errors), 100.0 / len(errors)),
            histtype="step",
            linewidth=2,
            color=COLORS[branch],
            label=f"{branch} ({tail:.2f}% above range)",
        )

    ax.set_xlabel("Reprojection error (pixels)")
    ax.set_ylabel("Percentage of valid observations per bin")
    ax.set_title("Reprojection error distributions")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "error_histograms.png", dpi=180)
    plt.close(fig)

    return {
        "histogram_upper_limit_px": upper,
        "percentage_above_plot_range": tails,
    }


def main():

    print("===== LEVEL 12.3 REPROJECTION ASSESSMENT =====")

    verify_source()
    verify_metadata()

    manifest = load_manifest()
    verify_model_files(manifest)

    out = RUNS / (
        "sparse-quality-reprojection-"
        + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )

    out.mkdir(exist_ok=False)

    results = {}
    data = {}
    registration = {}
    per_image = {}

    for branch in BRANCHES:

        branch_out = out / branch
        branch_out.mkdir()

        result, work, registered, image_errors = assess_branch(
            branch, branch_out
        )

        results[branch] = result
        data[branch] = work
        registration[branch] = registered
        per_image[branch] = image_errors

    # Compare observations from shared registered images.
    # The actual feature observations need not be identical.
    common_images = set.intersection(*registration.values())

    common_rows = []

    for branch, work in data.items():

        shared = work[work["image_id"].isin(common_images)]

        common_rows.append({
            "branch": branch,
            "common_registered_images": len(common_images),
            "observations": len(shared),
            "invalid_projections":
                int((~shared["projection_valid"]).sum()),
            **statistics(shared["error_px"]),
        })

    pd.DataFrame(common_rows).to_csv(
        out / "common_image_comparison.csv",
        index=False,
    )

    print("\n===== COMMON REGISTERED IMAGE COMPARISON =====")
    print(pd.DataFrame(common_rows)[
        ["branch", "common_registered_images",
         "observations", "mean", "median", "p95"]
    ].to_string(index=False))

    plot_info = create_plots(data, out)

    fig, ax = plt.subplots(figsize=(13, 5))

    for branch, rows in per_image.items():

        valid = rows[
            (rows["registered"] == 1)
            & rows["mean"].notna()
        ]

        ax.scatter(
            valid["image_id"],
            valid["mean"],
            s=18,
            alpha=0.8,
            label=branch,
            color=COLORS[branch],
        )

    ax.set_xlabel("Project image ID")
    ax.set_ylabel("Mean reprojection error (pixels)")
    ax.set_title("Per-image error — registered images only")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "per_image_errors.png", dpi=180)
    plt.close(fig)

    # Confirm preservation of all input artifacts.
    verify_source()
    verify_model_files(manifest)
    verify_metadata()

    summary = {
        "stage": "12.3",
        "status": "PASS",
        "object": "Buddha-S01",
        "source_extraction": relative(SOURCE),
        "source_extraction_sha256": SOURCE_SHA256,
        "assessor_sha256": sha256(__import__("pathlib").Path(__file__)),
        "branches": results,
        "common_registered_image_ids":
            sorted(int(i) for i in common_images),
        "common_image_comparison": common_rows,
        "plot_info": plot_info,
        "original_models_unchanged": True,
        "absolute_geometric_accuracy": "NOT_ESTABLISHED",
        "output_sha256": {
            relative(p): sha256(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
    }

    save_json(out / "summary.json", summary)

    print("\n===== LEVEL 12.3 ASSESSMENT: PASS =====")
    print("Branches assessed:", len(results))
    print("Observations assessed:", sum(
        r["observations"] for r in results.values()
    ))
    print("Invalid projections:", sum(
        r["invalid_projections"] for r in results.values()
    ))
    print("Common registered images:", len(common_images))
    print("Original models unchanged: PASS")
    print("Run:", relative(out))
    print("Summary SHA256:", sha256(out / "summary.json"))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n===== LEVEL 12.3 ASSESSMENT: FAIL =====")
        raise