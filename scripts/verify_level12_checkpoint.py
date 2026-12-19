"""Aakriti Level 12.7: Independent sparse quality checkpoint audit."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pycolmap as pc
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

PINS = {
    "12.1": (
        "sparse-quality-inputs-20261219-101219-364760",
        "6e5ef39bda91442e4db27bd32d65e5cfc108a0f3a8dd00a0b66316712491baac",
    ),
    "12.2": (
        "sparse-quality-extraction-20261219-101520-931107",
        "d30ce25e7ae098d462b6f5a537937da13792e413d8a55d320a853de1bb079de4",
    ),
    "12.3": (
        "sparse-quality-reprojection-20261219-101758-875929",
        "666c3e32f98d8185c547e09f6e270ca6f6d1b4bb31c01531f34a5459e1619124",
    ),
    "12.4": (
        "sparse-quality-camera-20261219-102144-840472",
        "a7ab6d37a16de4c8f00488988b0dde0f8aa5ca72994d05b7970d2be4d7928458",
    ),
    "12.5": (
        "sparse-quality-geometry-20261219-102426-574539",
        "5edf4441aa3e6a471c173fb29465508dc60f771bde87dc25a13ff3a34c91574b",
    ),
    "12.6": (
        "sparse-quality-comparison-20261219-102717-472990",
        "2cf15bf842118057f5cfd10c87cb97c35a8ffb270eacaddaee68e344a000d50a",
    ),
}

EXPECTED = {
    "sift": (20, 1410, 5040),
    "learned": (96, 42866, 220093),
    "hybrid": (96, 43459, 216420),
}

ARTIFACT_COUNTS = {
    "12.2": 21,
    "12.3": 18,
    "12.4": 16,
    "12.5": 16,
    "12.6": 4,
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run_path(stage):
    return RUNS / PINS[stage][0]


def verify_summaries():

    summaries = {}
    artifacts = 0
    plots = 0

    for stage, (run, digest) in PINS.items():

        directory = RUNS / run
        path = directory / "summary.json"

        require(
            sha256(path) == digest,
            f"Summary fingerprint mismatch: {stage}",
        )

        summary = read_json(path)

        require(
            summary["stage"] == stage
            and summary["status"] == "PASS",
            f"Unsuccessful checkpoint: {stage}",
        )

        outputs = summary.get("output_sha256", {})

        if stage in ARTIFACT_COUNTS:

            require(
                len(outputs) == ARTIFACT_COUNTS[stage],
                f"Artifact count mismatch: {stage}",
            )

        for rel, expected in outputs.items():

            artifact = ROOT / rel

            require(
                artifact.resolve().is_relative_to(directory.resolve()),
                f"Unexpected output location: {artifact}",
            )

            require(
                artifact.is_file()
                and sha256(artifact) == expected,
                f"Artifact integrity failure: {artifact}",
            )

            artifacts += 1

            if artifact.suffix.lower() == ".png":

                with Image.open(artifact) as image:
                    image.verify()

                with Image.open(artifact) as image:
                    image.load()

                plots += 1

        summaries[stage] = summary

        print(
            f"{stage}: summary and {len(outputs)} artifacts PASS"
        )

    return summaries, artifacts, plots


def verify_models(source):

    for rel, digest in source["source_metadata"].items():

        path = ROOT / rel

        require(
            sha256(path) == digest,
            f"Historical metadata changed: {path}",
        )

    records = source["model_manifest"]

    require(len(records) == 15, "Incorrect binary manifest count")

    seen = set()

    for record in records:

        path = ROOT / record["path"]

        require(
            path.resolve().is_relative_to(RUNS.resolve()),
            "Invalid model path",
        )

        require(
            path not in seen,
            f"Duplicate model manifest path: {path}",
        )

        seen.add(path)

        require(
            path.stat().st_size == record["bytes"],
            f"Binary size mismatch: {path}",
        )

        require(
            sha256(path) == record["sha256"],
            f"Binary fingerprint mismatch: {path}",
        )

    return len(records)


def audit_branch(branch, summaries):

    expected_images, expected_points, expected_obs = (
        EXPECTED[branch]
    )

    extraction = run_path("12.2") / branch
    reprojection = run_path("12.3") / branch
    geometry = run_path("12.5") / branch

    reconstruction = pc.Reconstruction(
        str(ROOT / summaries["12.1"]["branches"][branch]["model_path"])
    )

    require(reconstruction.is_valid(), "Invalid sparse model")

    require(
        reconstruction.num_reg_images() == expected_images
        and reconstruction.num_points3D() == expected_points
        and reconstruction.compute_num_observations() == expected_obs,
        "Original reconstruction count mismatch",
    )

    images = pd.read_csv(extraction / "images.csv")
    points = pd.read_csv(extraction / "points.csv")
    obs = pd.read_csv(extraction / "observations.csv")

    residuals = pd.read_csv(
        reprojection / "observation_errors.csv"
    )

    point_errors = pd.read_csv(
        reprojection / "point_errors.csv"
    )

    spatial = pd.read_csv(geometry / "point_geometry.csv")

    camera_quality = pd.read_csv(
        run_path("12.4") / branch / "camera_quality.csv"
    )

    require(
        len(images) == 96
        and images["image_id"].is_unique
        and images["registered"].sum() == expected_images,
        "Image inventory mismatch",
    )

    require(
        len(points) == len(point_errors)
        == len(spatial) == expected_points,
        "Point artifact count mismatch",
    )

    require(
        len(obs) == len(residuals) == expected_obs,
        "Observation artifact count mismatch",
    )

    require(
        len(camera_quality) == expected_images,
        "Camera assessment count mismatch",
    )

    require(
        points["point3D_id"].is_unique
        and point_errors["point3D_id"].is_unique
        and spatial["point3D_id"].is_unique,
        "Duplicate point IDs",
    )

    require(
        set(points["point3D_id"])
        == set(point_errors["point3D_id"])
        == set(spatial["point3D_id"])
        == set(reconstruction.points3D.keys()),
        "Point identity mismatch",
    )

    # Independent observation identity verification.
    keys = ["image_id", "point2D_idx", "point3D_id"]

    require(
        np.array_equal(obs[keys], residuals[keys]),
        "Reprojection observation identities differ",
    )

    require(
        not obs.duplicated(["image_id", "point2D_idx"]).any(),
        "Duplicate observation key",
    )

    require(
        np.allclose(
            obs[["x_px", "y_px"]],
            residuals[["x_px", "y_px"]],
            atol=1e-9,
            rtol=1e-12,
        ),
        "Observed coordinates changed",
    )

    errors = residuals["error_px"].to_numpy(dtype=float)

    require(
        np.isfinite(errors).all()
        and residuals["projection_valid"].all()
        and (residuals["depth_sfm"] > 0).all(),
        "Invalid observation projection",
    )

    # Independently calculate residual norms for every saved row.
    dx = (
        residuals["projected_x_px"]
        - residuals["x_px"]
    )

    dy = (
        residuals["projected_y_px"]
        - residuals["y_px"]
    )

    independently_calculated = np.hypot(dx, dy)

    require(
        np.allclose(
            independently_calculated,
            errors,
            atol=1e-8,
            rtol=0,
        ),
        "Observation residual calculation mismatch",
    )

    # Independently reconstruct per-point means from observations.
    point_means = residuals.groupby("point3D_id")["error_px"].mean()

    saved_point_means = (
        point_errors.set_index("point3D_id")
        ["recomputed_mean_error_px"]
        .reindex(point_means.index)
    )

    require(
        np.allclose(
            point_means,
            saved_point_means,
            atol=1e-8,
            rtol=0,
        ),
        "Point residual mean mismatch",
    )

    # Independent track and distinct-view aggregation.
    track_counts = obs.groupby("point3D_id").size()

    view_counts = obs.groupby("point3D_id")["image_id"].nunique()

    indexed = points.set_index("point3D_id")

    require(
        np.array_equal(
            track_counts,
            indexed.loc[track_counts.index, "track_length"],
        ),
        "Track counts differ",
    )

    require(
        np.array_equal(
            view_counts,
            indexed.loc[
                view_counts.index,
                "distinct_registered_images"
            ],
        ),
        "Distinct view counts differ",
    )

    supported = obs.merge(
        images[["image_id", "ring"]],
        on="image_id",
        validate="many_to_one",
    ).groupby("point3D_id")["ring"].nunique()

    spatial_index = spatial.set_index("point3D_id")

    require(
        np.array_equal(
            supported,
            spatial_index.loc[supported.index, "supporting_rings"],
        ),
        "Ring support differences",
    )

    # Independent direct projection using PyCOLMAP.
    # Check a deterministic spread plus every registered image.
    sample_indices = set(
        np.linspace(
            0, len(residuals) - 1,
            num=min(64, len(residuals)),
            dtype=int,
        )
    )

    sample_indices.update(
        int(idx) for idx in
        residuals.groupby("image_id").head(1).index
    )

    max_direct_difference = 0.0

    for idx in sorted(sample_indices):

        row = residuals.iloc[idx]

        image_id = int(row["image_id"])
        point_id = int(row["point3D_id"])
        point_idx = int(row["point2D_idx"])

        image = reconstruction.images[image_id]
        point2D = image.points2D[point_idx]
        point3D = reconstruction.points3D[point_id]

        require(
            point2D.has_point3D()
            and int(point2D.point3D_id) == point_id,
            "Direct model observation reference mismatch",
        )

        observed = np.asarray(point2D.xy, dtype=float)

        require(
            np.allclose(
                observed,
                [row["x_px"], row["y_px"]],
                atol=1e-9,
                rtol=0,
            ),
            "Direct observation coordinate mismatch",
        )

        projected = image.project_point(point3D.xyz)

        require(
            projected is not None,
            "Direct PyCOLMAP projection failed",
        )

        projected = np.asarray(projected, dtype=float)

        direct_difference = np.linalg.norm(
            projected - np.array([
                row["projected_x_px"],
                row["projected_y_px"],
            ])
        )

        max_direct_difference = max(
            max_direct_difference,
            float(direct_difference),
        )

        require(
            direct_difference <= 1e-8,
            "Independent PyCOLMAP projection mismatch",
        )

    # Compare independently aggregated metrics.
    final = summaries["12.6"]["branches"][branch]

    comparisons = {
        "point_mean_error_px": float(point_means.mean()),
        "observation_mean_error_px": float(errors.mean()),
        "observation_rmse_px":
            float(np.sqrt(np.mean(errors ** 2))),
        "mean_distinct_view_support":
            float(view_counts.mean()),
        "cross_ring_points":
            int((supported >= 2).sum()),
        "three_ring_points":
            int((supported == 3).sum()),
        "flagged_points":
            int(spatial["any_geometry_flag"].sum()),
    }

    for key, actual in comparisons.items():

        require(
            np.isclose(
                actual, final[key], atol=1e-8, rtol=1e-9
            ),
            f"Final comparison metric mismatch: {branch}/{key}",
        )

    result = {
        "branch": branch,
        "registered_images": expected_images,
        "sparse_points": expected_points,
        "observations": expected_obs,
        "direct_projection_samples": len(sample_indices),
        "max_direct_projection_difference_px":
            max_direct_difference,
        "comparison_metrics": comparisons,
        "status": "PASS",
    }

    print(
        f"{branch.upper()}: PASS | "
        f"images={expected_images} | "
        f"points={expected_points} | "
        f"observations={expected_obs} | "
        f"direct samples={len(sample_indices)} | "
        f"maximum direct difference={max_direct_difference:.3e} px"
    )

    return result


def main():

    print("===== LEVEL 12 INDEPENDENT CHECKPOINT =====")

    require(pc.__version__ == "4.2.1", "PyCOLMAP version mismatch")

    summaries, artifacts, plots = verify_summaries()

    binaries = verify_models(summaries["12.1"])

    print("Historical binary fingerprints: PASS")

    results = {
        branch: audit_branch(branch, summaries)
        for branch in EXPECTED
    }

    # Final preservation check after all read operations.
    verify_models(summaries["12.1"])

    output = RUNS / (
        "sparse-quality-audit-"
        + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )

    output.mkdir(exist_ok=False)

    summary = {
        "stage": "12.7",
        "status": "PASS",
        "object": "Buddha-S01",
        "auditor_sha256": sha256(Path(__file__)),
        "source_summaries": {
            f"runs/{run}/summary.json": digest
            for run, digest in PINS.values()
        },
        "artifacts_verified": artifacts,
        "plots_decoded": plots,
        "binary_files_verified": binaries,
        "branches": results,
        "original_models_unchanged": True,
        "points_removed": 0,
        "prototype_priority": "hybrid",
        "comparison_baseline": "learned",
        "absolute_geometric_accuracy": "NOT_ESTABLISHED",
        "dense_reconstruction": "NOT_RUN",
    }

    path = output / "summary.json"

    with path.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")

    print("\n===== LEVEL 12.7 INDEPENDENT AUDIT: PASS =====")
    print("Checkpoint summaries:", len(summaries))
    print("Generated artifacts:", artifacts)
    print("Plots decoded:", plots)
    print("Original binary files:", binaries)

    print("Registered camera records:", sum(
        r["registered_images"] for r in results.values()
    ))

    print("Sparse points:", sum(
        r["sparse_points"] for r in results.values()
    ))

    print("Observations:", sum(
        r["observations"] for r in results.values()
    ))

    print("Direct projection samples:", sum(
        r["direct_projection_samples"]
        for r in results.values()
    ))

    print("Original models unchanged: PASS")
    print("Points removed: 0")
    print("Run:", output.relative_to(ROOT).as_posix())
    print("Summary SHA256:", sha256(path))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n===== LEVEL 12.7 INDEPENDENT AUDIT: FAIL =====")
        raise