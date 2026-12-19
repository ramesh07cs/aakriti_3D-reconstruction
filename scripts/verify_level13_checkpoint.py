"""Aakriti Level 13.5 - Independent transformation audit."""

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pycolmap as pc

from verify_level12_inputs import (
    ROOT, RUNS, BRANCHES,
    require, sha256, relative, read_json,
    verify_metadata, load_manifest, verify_model_files,
)

NORMALIZATION = (
    RUNS / "coordinate-normalization-20261219-110102-313471"
    / "summary.json"
)

ALIGNMENT = (
    RUNS / "cross-branch-alignment-20261219-110424-132205"
    / "summary.json"
)

PINS = {
    NORMALIZATION:
        "595567db9797f04ec784dcf3fb89123a6ee1e32bbeaf84721ffea0ec870c28ec",
    ALIGNMENT:
        "b3b2e78e768248e24c3074d69ea84f2bab948e7572d68b6069a37ee2b2c6a32b",
}

TOL = 1e-8
PIXEL_TOL = 1e-7


def save_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def counts(rec):
    return (
        int(rec.num_reg_images()),
        int(rec.num_points3D()),
        int(rec.compute_num_observations()),
    )


def verify_artifacts():
    total = 0

    for path, digest in PINS.items():
        require(sha256(path) == digest,
                f"Summary changed: {path}")

        summary = read_json(path)

        require(summary["status"] == "PASS",
                f"Unsuccessful checkpoint: {path}")

        expected_per_branch = (
            7 if path == NORMALIZATION else 8
        )

        for branch, result in summary["branches"].items():
            require(result["status"] == "PASS",
                    f"Unsuccessful branch: {branch}")

            hashes = result["output_sha256"]

            require(
                len(hashes) == expected_per_branch,
                f"Artifact count mismatch: {branch}"
            )

            for rel, expected in hashes.items():
                artifact = ROOT / rel

                require(
                    artifact.resolve().is_relative_to(
                        path.parent.resolve()
                    ),
                    "Unexpected artifact location"
                )

                require(
                    artifact.is_file()
                    and sha256(artifact) == expected,
                    f"Artifact changed: {artifact}"
                )

                total += 1

    require(total == 37,
            "Unexpected total artifact count")

    return total


def validate_transform(transform):
    s = float(transform["scale"])

    Q = np.asarray(transform["rotation"], dtype=float)

    b = np.asarray(
        transform["translation"], dtype=float
    ).reshape(3)

    M = np.asarray(
        transform["forward_4x4"], dtype=float
    )

    inverse = np.asarray(
        transform["inverse_4x4"], dtype=float
    )

    require(
        np.isfinite(s) and s > 0
        and Q.shape == (3, 3)
        and M.shape == inverse.shape == (4, 4)
        and all(np.isfinite(x).all() for x in (Q, b, M, inverse)),
        "Invalid transformation parameters"
    )

    expected = np.eye(4)
    expected[:3, :3] = s * Q
    expected[:3, 3] = b

    require(
        np.allclose(Q @ Q.T, np.eye(3),
                    atol=TOL, rtol=0)
        and np.isclose(np.linalg.det(Q), 1.0,
                       atol=TOL, rtol=0)
        and np.allclose(M, expected, atol=TOL, rtol=0)
        and np.allclose(inverse @ M, np.eye(4),
                        atol=TOL, rtol=TOL)
        and np.allclose(M @ inverse, np.eye(4),
                        atol=TOL, rtol=TOL),
        "Invalid similarity matrix or inverse"
    )

    return s, Q, b, M, inverse


def independent_projection(rec, image_id, xyz):
    image = rec.images[image_id]
    camera = rec.cameras[image.camera_id]

    require(
        camera.model == pc.CameraModelId.SIMPLE_RADIAL,
        "Unexpected camera model"
    )

    f, cx, cy, k = np.asarray(
        camera.params, dtype=float
    )

    pose = image.cam_from_world()

    R = np.asarray(
        pose.rotation.matrix(), dtype=float
    )

    t = np.asarray(
        pose.translation, dtype=float
    ).reshape(3)

    camera_xyz = xyz @ R.T + t

    depth = camera_xyz[:, 2]

    require(
        np.isfinite(camera_xyz).all()
        and np.all(depth > 0),
        f"Invalid camera depth: {image_id}"
    )

    uv = camera_xyz[:, :2] / depth[:, None]

    radius_squared = np.sum(uv ** 2, axis=1)

    projected = (
        f * uv * (1 + k * radius_squared[:, None])
        + np.array([cx, cy])
    )

    require(
        np.isfinite(projected).all(),
        f"Nonfinite projection: {image_id}"
    )

    return projected, depth


def track_keys(point):
    return sorted(
        (int(e.image_id), int(e.point2D_idx))
        for e in point.track.elements
    )


def compare_models(label, source_path, target_path, transform):
    source = pc.Reconstruction(str(source_path))
    target = pc.Reconstruction(str(target_path))

    require(
        source.is_valid() and target.is_valid()
        and counts(source) == counts(target),
        f"Model integrity mismatch: {label}"
    )

    s, Q, b, M, inverse = validate_transform(transform)

    source_ids = sorted(source.points3D.keys())
    target_ids = sorted(target.points3D.keys())

    require(source_ids == target_ids,
            "Sparse point identities changed")

    registered = sorted(source.reg_image_ids())

    require(
        registered == sorted(target.reg_image_ids()),
        "Registered image identities changed"
    )

    require(
        set(source.images.keys()) == set(target.images.keys()),
        "Model image IDs changed"
    )

    require(
        set(source.cameras.keys()) == set(target.cameras.keys()),
        "Camera identities changed"
    )

    for camera_id in source.cameras.keys():
        a = source.cameras[camera_id]
        z = target.cameras[camera_id]

        require(
            a.model == z.model
            and a.width == z.width
            and a.height == z.height
            and np.array_equal(a.params, z.params),
            f"Camera intrinsics changed: {camera_id}"
        )

    xyz_a = np.stack([
        source.points3D[i].xyz for i in source_ids
    ])

    xyz_b = np.stack([
        target.points3D[i].xyz for i in source_ids
    ])

    predicted = xyz_a @ M[:3, :3].T + M[:3, 3]

    restored = (
        xyz_b @ inverse[:3, :3].T
        + inverse[:3, 3]
    )

    require(
        np.allclose(predicted, xyz_b,
                    atol=TOL, rtol=TOL)
        and np.allclose(restored, xyz_a,
                        atol=TOL, rtol=TOL),
        f"Point transformation mismatch: {label}"
    )

    point_error = float(np.max(
        np.linalg.norm(predicted - xyz_b, axis=1)
    ))

    inverse_error = float(np.max(
        np.linalg.norm(restored - xyz_a, axis=1)
    ))

    groups = defaultdict(list)

    for row, pid in enumerate(source_ids):
        a = source.points3D[pid]
        z = target.points3D[pid]

        keys = track_keys(a)

        require(
            keys == track_keys(z),
            f"Track identities changed: {pid}"
        )

        require(
            np.array_equal(a.color, z.color),
            f"Point color changed: {pid}"
        )

        require(
            np.array_equal(
                [a.error], [z.error], equal_nan=True
            ),
            f"Stored point error changed: {pid}"
        )

        for image_id, idx in keys:
            groups[image_id].append((idx, row, pid))

    require(
        set(groups).issubset(set(registered)),
        "Observation references unregistered image"
    )

    max_center_error = 0.0
    max_projection_error = 0.0
    max_residual_change = 0.0
    max_direct_discrepancy = 0.0

    sum_error_a = 0.0
    sum_error_b = 0.0

    observations = 0
    direct_samples = 0

    for image_id in registered:
        a = source.images[image_id]
        z = target.images[image_id]

        require(
            a.name == z.name and a.camera_id == z.camera_id,
            "Image metadata changed"
        )

        pose_a = a.cam_from_world()
        pose_b = z.cam_from_world()

        R = np.asarray(pose_a.rotation.matrix())
        t = np.asarray(pose_a.translation).reshape(3)

        expected_R = R @ Q.T
        expected_t = s * t - expected_R @ b
        expected_C = s * (Q @ a.projection_center()) + b

        require(
            np.allclose(
                pose_b.rotation.matrix(), expected_R,
                atol=TOL, rtol=0
            )
            and np.allclose(
                pose_b.translation, expected_t,
                atol=TOL, rtol=TOL
            )
            and np.allclose(
                z.projection_center(), expected_C,
                atol=TOL, rtol=TOL
            ),
            f"Camera pose mismatch: {image_id}"
        )

        max_center_error = max(
            max_center_error,
            float(np.linalg.norm(
                z.projection_center() - expected_C
            ))
        )

        pa = a.points2D
        pb = z.points2D

        require(len(pa) == len(pb),
                "Image feature count changed")

        links = sorted(groups[image_id])

        expected_indices = {item[0] for item in links}

        require(
            len(expected_indices) == len(links),
            "Duplicate observation identity"
        )

        # Independent reverse-reference verification.
        linked_a = {
            j for j, p in enumerate(pa)
            if p.has_point3D()
        }

        linked_b = {
            j for j, p in enumerate(pb)
            if p.has_point3D()
        }

        require(
            linked_a == linked_b == expected_indices,
            f"Reverse observation links differ: {image_id}"
        )

        if not links:
            continue

        point_rows = []
        observed = []

        for idx, row, pid in links:
            p1 = pa[idx]
            p2 = pb[idx]

            require(
                int(p1.point3D_id)
                == int(p2.point3D_id)
                == pid
                and np.array_equal(p1.xy, p2.xy),
                "Observation identity or pixel changed"
            )

            point_rows.append(row)
            observed.append(np.asarray(p1.xy).copy())

        observed = np.stack(observed)

        projection_a, depth_a = independent_projection(
            source, image_id, xyz_a[point_rows]
        )

        projection_b, depth_b = independent_projection(
            target, image_id, xyz_b[point_rows]
        )

        require(
            np.allclose(depth_b, s * depth_a,
                        atol=TOL, rtol=TOL),
            "Camera depth scaling mismatch"
        )

        discrepancy = np.linalg.norm(
            projection_a - projection_b, axis=1
        )

        err_a = np.linalg.norm(
            projection_a - observed, axis=1
        )

        err_b = np.linalg.norm(
            projection_b - observed, axis=1
        )

        max_projection_error = max(
            max_projection_error,
            float(discrepancy.max())
        )

        max_residual_change = max(
            max_residual_change,
            float(np.max(np.abs(err_a - err_b)))
        )

        sum_error_a += float(err_a.sum())
        sum_error_b += float(err_b.sum())

        observations += len(links)

        # Cross-check one deterministic observation per image
        # against PyCOLMAP in both source and target models.
        pid = links[0][2]

        direct_a = a.project_point(
            source.points3D[pid].xyz
        )

        direct_b = z.project_point(
            target.points3D[pid].xyz
        )

        require(
            direct_a is not None and direct_b is not None
            and np.isfinite(direct_a).all()
            and np.isfinite(direct_b).all(),
            "Direct projection failed"
        )

        max_direct_discrepancy = max(
            max_direct_discrepancy,
            float(np.linalg.norm(direct_a - projection_a[0])),
            float(np.linalg.norm(direct_b - projection_b[0])),
        )

        direct_samples += 2

    require(
        observations == counts(source)[2],
        "Observation coverage mismatch"
    )

    require(
        max_projection_error <= PIXEL_TOL
        and max_residual_change <= PIXEL_TOL
        and max_direct_discrepancy <= PIXEL_TOL,
        f"Reprojection invariant failed: {label}"
    )

    result = {
        "status": "PASS",
        "registered_images": len(registered),
        "sparse_points": len(source_ids),
        "observations": observations,
        "max_point_transform_discrepancy": point_error,
        "max_inverse_point_discrepancy": inverse_error,
        "max_camera_center_discrepancy": max_center_error,
        "max_projection_discrepancy_px": max_projection_error,
        "max_residual_change_px": max_residual_change,
        "mean_observation_error_before_px":
            sum_error_a / observations,
        "mean_observation_error_after_px":
            sum_error_b / observations,
        "direct_projection_samples": direct_samples,
        "max_direct_discrepancy_px": max_direct_discrepancy,
        "intrinsics_unchanged": True,
        "point_ids_unchanged": True,
        "track_identities_unchanged": True,
        "observation_identities_unchanged": True,
        "observed_pixels_unchanged": True,
        "normalized_target_centroid_norm":
            float(np.linalg.norm(xyz_b.mean(axis=0))),
        "target_bbox_diagonal":
            float(np.linalg.norm(np.ptp(xyz_b, axis=0))),
    }

    print(f"\n{label}: PASS")
    print("  Points:", len(source_ids))
    print("  Observations:", observations)
    print("  Direct projection samples:", direct_samples)
    print("  Max projection difference:", max_projection_error)
    print("  Max inverse difference:", inverse_error)
    print("  Max residual change:", max_residual_change)
    print("  Track and observation identities: PASS")

    return result


def independent_alignment_metrics(normalized, alignment, branch):
    models = [
        pc.Reconstruction(str(ROOT / path))
        for path in (
            normalized["branches"][branch]["normalized_model"],
            alignment["branches"][branch]["aligned_model"],
            alignment["reference_model"],
        )
    ]

    maps = []

    for rec in models:
        maps.append({
            rec.images[i].name:
                rec.images[i].projection_center()
            for i in rec.reg_image_ids()
        })

    names = sorted(
        set(maps[0]) & set(maps[1]) & set(maps[2])
    )

    result = alignment["branches"][branch]

    require(
        len(names) == result["common_registered_cameras"],
        "Camera overlap mismatch"
    )

    X, A, Y = [
        np.stack([m[n] for n in names])
        for m in maps
    ]

    diagnostics = {}

    for name, errors in (
        ("before_center_errors", np.linalg.norm(X-Y, axis=1)),
        ("after_center_errors", np.linalg.norm(A-Y, axis=1)),
    ):
        actual = {
            "mean": float(errors.mean()),
            "median": float(np.median(errors)),
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "p95": float(np.percentile(errors, 95)),
            "maximum": float(errors.max()),
        }

        for key, value in actual.items():
            require(
                np.isclose(
                    value, result[name][key],
                    atol=TOL, rtol=TOL
                ),
                f"Alignment residual mismatch: {branch}/{key}"
            )

        diagnostics[name] = actual

    norm_transform = read_json(
        ROOT / normalized["branches"][branch]["transform_path"]
    )

    composed = (
        np.asarray(result["forward_4x4"])
        @ np.asarray(norm_transform["forward_4x4"])
    )

    require(
        np.allclose(
            composed, result["original_to_hybrid_4x4"],
            atol=TOL, rtol=TOL
        )
        and np.allclose(
            np.asarray(result["hybrid_to_original_4x4"]) @ composed,
            np.eye(4), atol=TOL, rtol=TOL
        ),
        "Composed original-to-reference transformation mismatch"
    )

    print(f"{branch.upper()} alignment residuals: PASS")

    return diagnostics


def main():
    print("===== LEVEL 13.5 INDEPENDENT TRANSFORMATION AUDIT =====")

    require(pc.__version__ == "4.2.1",
            "Unexpected PyCOLMAP version")

    artifact_count = verify_artifacts()

    verify_metadata()
    manifest = load_manifest()
    verify_model_files(manifest)

    normalized = read_json(NORMALIZATION)
    aligned = read_json(ALIGNMENT)

    require(
        normalized["stage"] == "13.3"
        and aligned["stage"] == "13.4",
        "Source checkpoint stage mismatch"
    )

    require(
        aligned["source_normalization_sha256"] == PINS[NORMALIZATION]
        and aligned["reference_model"]
        == normalized["branches"]["hybrid"]["normalized_model"],
        "Alignment provenance mismatch"
    )

    results = {}

    try:
        for branch in ("hybrid", "learned", "sift"):
            row = normalized["branches"][branch]

            transform = read_json(
                ROOT / row["transform_path"]
            )

            original = (
                RUNS / BRANCHES[branch]["run"]
                / "sparse" / "0"
            )

            label = f"original_to_normalized_{branch}"

            result = compare_models(
                label,
                original,
                ROOT / row["normalized_model"],
                transform,
            )

            require(
                result["normalized_target_centroid_norm"] <= TOL
                and abs(result["target_bbox_diagonal"] - 1.0) <= TOL,
                "Normalization convention mismatch"
            )

            results[label] = result

        for branch in ("learned", "sift"):
            row = aligned["branches"][branch]

            transform = read_json(
                ROOT / row["transform_path"]
            )

            label = f"normalized_to_aligned_{branch}"

            results[label] = compare_models(
                label,
                ROOT / normalized["branches"][branch]["normalized_model"],
                ROOT / row["aligned_model"],
                transform,
            )

        alignment_checks = {
            b: independent_alignment_metrics(
                normalized, aligned, b
            )
            for b in ("learned", "sift")
        }

    finally:
        verify_model_files(manifest)
        verify_metadata()
        verify_artifacts()

    total_points = sum(
        r["sparse_points"] for r in results.values()
    )

    total_obs = sum(
        r["observations"] for r in results.values()
    )

    total_direct = sum(
        r["direct_projection_samples"]
        for r in results.values()
    )

    require(
        len(results) == 5
        and total_points == 132011
        and total_obs == 666686,
        "Unexpected independent audit coverage"
    )

    max_projection = max(
        r["max_projection_discrepancy_px"]
        for r in results.values()
    )

    out = RUNS / (
        "coordinate-alignment-audit-"
        + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )

    out.mkdir(exist_ok=False)

    summary = {
        "stage": "13.5",
        "status": "PASS",
        "object": "Buddha-S01",
        "created_at": datetime.now().astimezone().isoformat(),
        "pycolmap_version": pc.__version__,
        "source_summaries": {
            relative(p): digest for p, digest in PINS.items()
        },
        "auditor_sha256": sha256(Path(__file__)),
        "transformations_verified": len(results),
        "original_binary_files_verified": len(manifest),
        "generated_artifacts_verified": artifact_count,
        "point_transformation_checks": total_points,
        "observation_transformation_checks": total_obs,
        "direct_projection_samples": total_direct,
        "max_projection_discrepancy_px": max_projection,
        "transformation_results": results,
        "alignment_residual_checks": alignment_checks,
        "original_models_unchanged": True,
        "normalized_models_unchanged": True,
        "aligned_models_unchanged": True,
        "points_removed": 0,
        "physical_alignment_accuracy": "NOT_ESTABLISHED",
        "metric_scale": "NOT_ESTABLISHED",
    }

    path = out / "summary.json"
    save_json(path, summary)

    print("\n===== LEVEL 13.5 INDEPENDENT AUDIT: PASS =====")
    print("Transformations verified:", len(results))
    print("Original binary files:", len(manifest))
    print("Generated artifacts verified:", artifact_count)
    print("Point transformation checks:", total_points)
    print("Observation transformation checks:", total_obs)
    print("Direct projection samples:", total_direct)
    print("Maximum projection discrepancy:", max_projection)
    print("Track and observation identities: PASS")
    print("Original models unchanged: PASS")
    print("Normalized models unchanged: PASS")
    print("Aligned models unchanged: PASS")
    print("Points removed: 0")
    print("Run:", relative(out))
    print("Summary SHA256:", sha256(path))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n===== LEVEL 13.5 INDEPENDENT AUDIT: FAIL =====")
        raise
