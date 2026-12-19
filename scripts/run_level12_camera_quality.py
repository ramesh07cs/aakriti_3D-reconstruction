"""Aakriti Level 12.4: Camera intrinsic and pose quality assessment."""

from datetime import datetime
from pathlib import Path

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

from run_level12_reprojection import (
    SOURCE as EXTRACTION,
    verify_source,
    statistics,
    save_json,
    COLORS,
)


REPROJECTION = (
    RUNS / "sparse-quality-reprojection-20261219-101758-875929"
)

REPROJECTION_SHA256 = (
    "666c3e32f98d8185c547e09f6e270ca6f"
    "6d1b4bb31c01531f34a5459e1619124"
)

METRICS = [
    "normalized_focal_length",
    "radial_k",
    "relative_camera_distance",
    "viewing_angle_deg",
    "nearest_viewpoint_angle_deg",
]


def verify_reprojection():

    path = REPROJECTION / "summary.json"

    require(
        sha256(path) == REPROJECTION_SHA256,
        "Reprojection summary hash mismatch",
    )

    summary = read_json(path)

    require(
        summary["stage"] == "12.3"
        and summary["status"] == "PASS",
        "Reprojection checkpoint invalid",
    )

    for name, digest in summary["output_sha256"].items():

        artifact = ROOT / name

        require(
            artifact.resolve().is_relative_to(
                REPROJECTION.resolve()
            ),
            f"Unexpected artifact: {artifact}",
        )

        require(
            sha256(artifact) == digest,
            f"Reprojection artifact mismatch: {artifact}",
        )

    print("Level 12.3 fingerprints: PASS")


def iqr_flags(values):

    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)

    flags = np.zeros(len(values), dtype=bool)

    if valid.sum() < 4:
        return flags, None

    q1, q3 = np.percentile(values[valid], [25, 75])

    iqr = q3 - q1

    if iqr <= 0:
        return flags, None

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    flags[valid] = (
        (values[valid] < lower)
        | (values[valid] > upper)
    )

    return flags, {
        "lower": float(lower),
        "upper": float(upper),
    }


def angular_distances(unit_vectors):

    angles = np.degrees(
        np.arccos(
            np.clip(unit_vectors @ unit_vectors.T, -1, 1)
        )
    )

    np.fill_diagonal(angles, np.inf)

    return angles


def assess_branch(branch, out):

    source = EXTRACTION / branch

    cameras = pd.read_csv(source / "cameras.csv")
    poses = pd.read_csv(source / "poses.csv")
    points = pd.read_csv(source / "points.csv")

    obs = pd.read_csv(
        REPROJECTION / branch / "observation_errors.csv",
        usecols=[
            "image_id", "x", "y", "z", "projection_valid"
        ],
    )

    data = poses.merge(
        cameras,
        on="camera_id",
        how="left",
        validate="many_to_one",
    )

    require(
        len(data) == BRANCHES[branch]["registered_images"],
        f"Camera inventory mismatch: {branch}",
    )

    xyz = points[["x", "y", "z"]].to_numpy(dtype=float)

    centers = data[
        ["center_x", "center_y", "center_z"]
    ].to_numpy(dtype=float)

    directions = data[
        ["direction_x", "direction_y", "direction_z"]
    ].to_numpy(dtype=float)

    # Robust reference point, not a measured object center.
    reference = np.median(xyz, axis=0)

    radial = centers - reference

    distances = np.linalg.norm(radial, axis=1)

    median_distance = float(np.median(distances))

    require(
        median_distance > 0,
        "Degenerate reference camera distance",
    )

    require(
        np.all(distances > 0),
        "Camera center coincides with reference point",
    )

    direction_norms = np.linalg.norm(directions, axis=1)

    require(
        np.all(direction_norms > 0),
        "Invalid zero-length viewing direction",
    )

    directions /= direction_norms[:, None]

    unit_radial = radial / distances[:, None]

    # Angle between actual optical axis and reference direction.
    alignment = np.einsum(
        "ij,ij->i", directions, -unit_radial
    )

    viewing_angles = np.degrees(
        np.arccos(np.clip(alignment, -1, 1))
    )

    # Relative viewpoints: independent of global scale/rotation.
    angles = angular_distances(unit_radial)

    data["camera_distance_sfm"] = distances

    data["relative_camera_distance"] = (
        distances / median_distance
    )

    data["viewing_angle_deg"] = viewing_angles

    data["nearest_viewpoint_angle_deg"] = (
        np.min(angles, axis=1)
    )

    # Physical/numerical checks on the estimated parameters.
    data["nonpositive_focal_flag"] = (
        data["focal_length_px"] <= 0
    )

    data["principal_point_outside_flag"] = (
        (data["cx_px"] < 0)
        | (data["cx_px"] > data["width"])
        | (data["cy_px"] < 0)
        | (data["cy_px"] > data["height"])
    )

    data["reference_behind_camera_flag"] = (
        data["viewing_angle_deg"] >= 90
    )

    # --------------------------------------------------
    # Radial distortion behavior over observed camera rays
    # --------------------------------------------------

    rotation_fields = [
        f"r{i}{j}"
        for i in range(3)
        for j in range(3)
    ]

    data["maximum_observed_ray_radius"] = np.nan
    data["minimum_radial_scale"] = np.nan
    data["minimum_radial_derivative"] = np.nan
    data["radial_nonmonotonic_flag"] = False

    groups = obs.groupby("image_id")

    for idx, row in data.iterrows():

        image_id = row["image_id"]

        if image_id not in groups.groups:
            continue

        group = groups.get_group(image_id)
        group = group[group["projection_valid"] == True]

        if len(group) == 0:
            continue

        R = row[rotation_fields].to_numpy(
            dtype=float
        ).reshape(3, 3)

        t = row[["tx", "ty", "tz"]].to_numpy(dtype=float)

        xyz_observed = group[
            ["x", "y", "z"]
        ].to_numpy(dtype=float)

        xyz_cam = xyz_observed @ R.T + t

        require(
            np.all(xyz_cam[:, 2] > 0),
            f"Nonpositive depth in valid projections: {image_id}",
        )

        uv = xyz_cam[:, :2] / xyz_cam[:, 2, None]

        radius_squared = np.sum(uv ** 2, axis=1)

        r2_max = float(radius_squared.max())

        k = float(row["radial_k"])

        # r_distorted = r + k*r^3
        # derivative = 1 + 3*k*r^2
        scale_min = min(1.0, 1.0 + k * r2_max)
        derivative_min = min(1.0, 1.0 + 3.0 * k * r2_max)

        data.loc[idx, "maximum_observed_ray_radius"] = (
            np.sqrt(r2_max)
        )

        data.loc[idx, "minimum_radial_scale"] = scale_min

        data.loc[idx, "minimum_radial_derivative"] = (
            derivative_min
        )

        data.loc[idx, "radial_nonmonotonic_flag"] = (
            derivative_min <= 0 or scale_min <= 0
        )

    # --------------------------------------------------
    # Statistical flags: Tukey's 1.5*IQR fences
    # --------------------------------------------------

    fences = {}

    for metric in METRICS:

        flags, bounds = iqr_flags(data[metric])

        data[f"{metric}_iqr_flag"] = flags
        fences[metric] = bounds

    flag_columns = [
        name for name in data.columns
        if name.endswith("_flag")
    ]

    data["any_diagnostic_flag"] = data[
        flag_columns
    ].any(axis=1)

    data.to_csv(out / "camera_quality.csv", index=False)

    data[data["any_diagnostic_flag"]].to_csv(
        out / "flagged_cameras.csv",
        index=False,
    )

    # --------------------------------------------------
    # Ring-level camera statistics
    # --------------------------------------------------

    ring_rows = []

    for ring in ("bottom", "mid", "top"):

        group = data[data["ring"] == ring]

        ring_rows.append({
            "ring": ring,
            "registered_images": int(len(group)),
            "normalized_focal_median":
                statistics(group["normalized_focal_length"])["median"],
            "radial_k_median":
                statistics(group["radial_k"])["median"],
            "relative_distance_median":
                statistics(group["relative_camera_distance"])["median"],
            "viewing_angle_median_deg":
                statistics(group["viewing_angle_deg"])["median"],
            "flagged_camera_records":
                int(group["any_diagnostic_flag"].sum()),
        })

    pd.DataFrame(ring_rows).to_csv(
        out / "ring_camera_quality.csv",
        index=False,
    )

    # --------------------------------------------------
    # Camera geometry visualization
    # --------------------------------------------------

    # Display-only normalization. Original models unchanged.
    xyz_display = (xyz - reference) / median_distance
    center_display = radial / median_distance

    fig = plt.figure(figsize=(10, 8))

    ax = fig.add_subplot(111, projection="3d")

    step = max(1, (len(xyz_display) + 9999) // 10000)
    display_points = xyz_display[::step]

    ax.scatter(
        display_points[:, 0],
        display_points[:, 1],
        display_points[:, 2],
        s=1,
        c="gray",
        alpha=0.3,
        label="Sparse points (sampled)",
    )

    ring_colors = {
        "bottom": "#D6A14C",
        "mid": "#748FBF",
        "top": "#269A86",
    }

    for ring, color in ring_colors.items():

        mask = data["ring"].to_numpy() == ring

        if not mask.any():
            continue

        C = center_display[mask]
        D = directions[mask]

        ax.scatter(
            C[:, 0], C[:, 1], C[:, 2],
            color=color, s=24, label=ring,
        )

        ax.quiver(
            C[:, 0], C[:, 1], C[:, 2],
            D[:, 0], D[:, 1], D[:, 2],
            length=0.15, normalize=True,
            color=color, alpha=0.7,
        )

    ax.scatter(
        [0], [0], [0],
        marker="x", color="black", s=50,
        label="Median point reference",
    )

    ax.set_xlabel("Relative X")
    ax.set_ylabel("Relative Y")
    ax.set_zlabel("Relative Z")
    ax.set_title(f"{branch.upper()} camera geometry")
    ax.set_box_aspect((
        np.ptp(ax.get_xlim3d()),
        np.ptp(ax.get_ylim3d()),
        np.ptp(ax.get_zlim3d()),
    ))
    ax.legend()

    fig.tight_layout()
    fig.savefig(out / "camera_geometry.png", dpi=180)
    plt.close(fig)

    # Unique viewpoint-pair angles.
    pair_angles = angles[
        np.triu_indices(len(data), k=1)
    ]

    result = {
        "branch": branch,
        "registered_images": len(data),
        "reference_point_sfm": reference.tolist(),
        "median_camera_distance_sfm": median_distance,
        "focal_length_px":
            statistics(data["focal_length_px"]),
        "normalized_focal_length":
            statistics(data["normalized_focal_length"]),
        "radial_k":
            statistics(data["radial_k"]),
        "relative_camera_distance":
            statistics(data["relative_camera_distance"]),
        "viewing_angle_deg":
            statistics(data["viewing_angle_deg"]),
        "nearest_viewpoint_angle_deg":
            statistics(data["nearest_viewpoint_angle_deg"]),
        "pairwise_viewpoint_angle_deg":
            statistics(pair_angles),
        "flag_counts": {
            name: int(data[name].sum())
            for name in flag_columns
        },
        "flagged_camera_records":
            int(data["any_diagnostic_flag"].sum()),
        "radial_rays_unassessed":
            int(data["maximum_observed_ray_radius"].isna().sum()),
        "iqr_fences": fences,
        "rings": ring_rows,
    }

    save_json(out / "summary.json", result)

    print(f"\n===== {branch.upper()} =====")
    print("Registered cameras:", len(data))

    for metric in METRICS:

        s = statistics(data[metric])

        print(
            f"{metric}: "
            f"min={s['min']:.6f} | "
            f"median={s['median']:.6f} | "
            f"max={s['max']:.6f}"
        )

    print("Nonpositive focal lengths:",
          result["flag_counts"]["nonpositive_focal_flag"])

    print("Principal points outside image:",
          result["flag_counts"]["principal_point_outside_flag"])

    print("Reference behind camera:",
          result["flag_counts"]["reference_behind_camera_flag"])

    print("Nonmonotonic radial projections:",
          result["flag_counts"]["radial_nonmonotonic_flag"])

    print("Flagged camera records:",
          result["flagged_camera_records"])

    print("IQR flags:", {
        metric: result["flag_counts"][f"{metric}_iqr_flag"]
        for metric in METRICS
    })

    return result, data


def main():

    print("===== LEVEL 12.4 CAMERA QUALITY =====")

    verify_source()
    verify_reprojection()
    verify_metadata()

    manifest = load_manifest()
    verify_model_files(manifest)

    out = RUNS / (
        "sparse-quality-camera-"
        + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )

    out.mkdir(exist_ok=False)

    results = {}
    tables = {}

    for branch in BRANCHES:

        branch_out = out / branch
        branch_out.mkdir()

        results[branch], tables[branch] = assess_branch(
            branch, branch_out
        )

    # Comparative camera parameter distributions.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    metrics_and_labels = [
        ("normalized_focal_length", "Normalized focal length"),
        ("radial_k", "Radial distortion coefficient"),
        ("relative_camera_distance", "Relative camera distance"),
        ("viewing_angle_deg", "Viewing angle (degrees)"),
    ]

    for ax, (metric, label) in zip(
        axes.flat, metrics_and_labels
    ):

        bp = ax.boxplot(
            [
                tables[branch][metric].dropna().to_numpy()
                for branch in BRANCHES
            ],
            tick_labels=list(BRANCHES),
            patch_artist=True,
        )

        for patch, branch in zip(bp["boxes"], BRANCHES):
            patch.set_facecolor(COLORS[branch])
            patch.set_alpha(0.65)

        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(out / "camera_parameter_comparison.png", dpi=180)
    plt.close(fig)

    # Recheck the original artifacts.
    verify_source()
    verify_reprojection()
    verify_model_files(manifest)
    verify_metadata()

    summary = {
        "stage": "12.4",
        "status": "PASS",
        "object": "Buddha-S01",
        "source_reprojection_sha256": REPROJECTION_SHA256,
        "source_extraction": relative(EXTRACTION),
        "assessor_sha256": sha256(Path(__file__)),
        "branches": results,
        "original_models_unchanged": True,
        "camera_calibration": "PROVISIONAL",
        "absolute_geometric_accuracy": "NOT_ESTABLISHED",
        "output_sha256": {
            relative(path): sha256(path)
            for path in sorted(out.rglob("*"))
            if path.is_file()
        },
    }

    save_json(out / "summary.json", summary)

    print("\n===== LEVEL 12.4 CAMERA QUALITY: PASS =====")
    print("Branches assessed:", len(results))
    print("Camera pose records:", sum(
        r["registered_images"] for r in results.values()
    ))
    print("Original models unchanged: PASS")
    print("Run:", relative(out))
    print("Summary SHA256:", sha256(out / "summary.json"))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n===== LEVEL 12.4 CAMERA QUALITY: FAIL =====")
        raise