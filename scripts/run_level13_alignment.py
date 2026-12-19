"""Aakriti Level 13.4 - Camera-center similarity alignment."""

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pycolmap as pc

from verify_level12_inputs import (
    ROOT, RUNS, REQUIRED_FILES,
    require, sha256, relative, read_json,
    verify_metadata, load_manifest, verify_model_files,
)

SOURCE = (
    RUNS / "coordinate-normalization-20261219-110102-313471"
    / "summary.json"
)

SOURCE_HASH = (
    "595567db9797f04ec784dcf3fb89123a6"
    "ee1e32bbeaf84721ffea0ec870c28ec"
)

CONFIG_HASH = (
    "6c5467a4a7974b9de1246d60aadd55e4d"
    "f21eae9c0b5e1ed3da965b4b013655a"
)

EXPECTED = {
    "hybrid": (96, 43459, 216420),
    "learned": (96, 42866, 220093),
    "sift": (20, 1410, 5040),
}

TOL = 1e-8
RANK_TOL = 1e-6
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


def verify_normalized_outputs(source):
    verified = 0

    for branch, row in source["branches"].items():
        require(row["status"] == "PASS",
                f"Unsuccessful branch: {branch}")

        files = row["output_sha256"]

        require(len(files) == 7,
                f"Unexpected output count: {branch}")

        for name, digest in files.items():
            path = ROOT / name

            require(
                path.resolve().is_relative_to(
                    SOURCE.parent.resolve()
                ),
                f"Invalid output path: {path}"
            )

            require(
                path.is_file() and sha256(path) == digest,
                f"Normalized output changed: {path}"
            )

            verified += 1

    require(verified == 21,
            "Unexpected normalized artifact count")

    return verified


def verify_inputs():
    require(pc.__version__ == "4.2.1",
            "Unexpected PyCOLMAP version")

    require(sha256(SOURCE) == SOURCE_HASH,
            "Level 13.3 summary changed")

    source = read_json(SOURCE)

    require(
        source["stage"] == "13.3"
        and source["status"] == "PASS"
        and source["original_models_unchanged"] is True
        and source["points_removed"] == 0
        and set(source["branches"]) == set(EXPECTED),
        "Invalid normalization checkpoint"
    )

    config = ROOT / source["config_path"]

    require(
        sha256(config) == source["config_sha256"] == CONFIG_HASH,
        "Normalization configuration changed"
    )

    verify_metadata()
    manifest = load_manifest()
    verify_model_files(manifest)

    n = verify_normalized_outputs(source)

    print("Level 13.3 provenance: PASS")
    print("Original binary fingerprints: 15/15 PASS")
    print(f"Normalized artifacts: {n}/{n} PASS")

    return source, manifest


def load_branch(source, branch):
    path = ROOT / source["branches"][branch]["normalized_model"]

    rec = pc.Reconstruction(str(path))

    require(
        rec.is_valid() and counts(rec) == EXPECTED[branch],
        f"Invalid normalized model: {branch}"
    )

    return rec


def image_map(rec):
    result = {}

    for image_id in rec.reg_image_ids():
        image = rec.images[image_id]

        require(image.name not in result,
                "Duplicate registered image name")

        result[image.name] = int(image_id)

    return result


def camera_centers(rec, mapping, names):
    centers = np.stack([
        rec.images[mapping[name]].projection_center()
        for name in names
    ])

    require(np.isfinite(centers).all(),
            "Nonfinite camera centers")

    return centers


def numerical_rank(values):
    singular = np.linalg.svd(
        values, compute_uv=False
    )

    if singular[0] == 0:
        return 0, singular

    rank = int(np.sum(
        singular > RANK_TOL * singular[0]
    ))

    return rank, singular


def umeyama(X, Y):
    require(
        X.shape == Y.shape and X.shape[1] == 3
        and len(X) >= 3,
        "Insufficient camera correspondences"
    )

    mx = X.mean(axis=0)
    my = Y.mean(axis=0)

    xc = X - mx
    yc = Y - my

    rank_x, sx = numerical_rank(xc)
    rank_y, sy = numerical_rank(yc)

    covariance = yc.T @ xc / len(X)

    rank_cov, sc = numerical_rank(covariance)

    diagnostics = {
        "source_rank": rank_x,
        "reference_rank": rank_y,
        "covariance_rank": rank_cov,
        "source_singular_values": sx.tolist(),
        "reference_singular_values": sy.tolist(),
        "covariance_singular_values": sc.tolist(),
    }

    if min(rank_x, rank_y, rank_cov) < 2:
        return None, diagnostics

    U, D, Vt = np.linalg.svd(covariance)

    sign = np.ones(3)

    if np.linalg.det(U @ Vt) < 0:
        sign[-1] = -1

    Q = U @ np.diag(sign) @ Vt

    variance = float(np.mean(
        np.sum(xc ** 2, axis=1)
    ))

    require(variance > 0,
            "Degenerate source variance")

    scale = float(np.dot(D, sign) / variance)

    require(np.isfinite(scale) and scale > 0,
            "Invalid alignment scale")

    translation = my - scale * (Q @ mx)

    require(
        np.allclose(Q @ Q.T, np.eye(3),
                    atol=TOL, rtol=0)
        and np.isclose(np.linalg.det(Q), 1.0,
                       atol=TOL, rtol=0),
        "Invalid alignment rotation"
    )

    M = np.eye(4)
    M[:3, :3] = scale * Q
    M[:3, 3] = translation

    inverse = np.eye(4)
    inverse[:3, :3] = Q.T / scale
    inverse[:3, 3] = -(Q.T @ translation) / scale

    require(
        np.allclose(inverse @ M, np.eye(4),
                    atol=TOL, rtol=TOL),
        "Inverse alignment mismatch"
    )

    diagnostics["reflection_corrected"] = bool(sign[-1] < 0)

    return (scale, Q, translation, M, inverse), diagnostics


def error_metrics(errors):
    return {
        "mean": float(np.mean(errors)),
        "median": float(np.median(errors)),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "p95": float(np.percentile(errors, 95)),
        "maximum": float(np.max(errors)),
    }


def rotation_error(A, B):
    relative_rotation = A @ B.T

    value = np.clip(
        (np.trace(relative_rotation) - 1.0) / 2.0,
        -1.0, 1.0,
    )

    return float(np.degrees(np.arccos(value)))


def align_branch(branch, source, reference, out):
    rec = load_branch(source, branch)

    src_map = image_map(rec)
    ref_map = image_map(reference)

    names = sorted(set(src_map) & set(ref_map))

    expected_common = 96 if branch == "learned" else 20

    require(len(names) == expected_common,
            f"Unexpected camera overlap: {branch}")

    X = camera_centers(rec, src_map, names)
    Y = camera_centers(reference, ref_map, names)

    fit, rank_diagnostics = umeyama(X, Y)

    print(f"\n===== {branch.upper()} TO HYBRID =====")
    print("Common cameras:", len(names))

    if fit is None:
        print("Alignment deferred: numerically degenerate")

        return {
            "status": "DEFERRED_DEGENERATE",
            "common_registered_cameras": len(names),
            "rank_diagnostics": rank_diagnostics,
        }

    scale, Q, translation, M, inverse = fit

    predicted = scale * (X @ Q.T) + translation

    before = np.linalg.norm(X - Y, axis=1)
    after = np.linalg.norm(predicted - Y, axis=1)

    before_metrics = error_metrics(before)
    after_metrics = error_metrics(after)

    require(
        after_metrics["rmse"] <= before_metrics["rmse"] + TOL,
        "Alignment did not minimize camera residuals"
    )

    reference_spread = float(np.sqrt(np.mean(
        np.sum((Y - Y.mean(axis=0)) ** 2, axis=1)
    )))

    require(reference_spread > 0,
            "Degenerate reference spread")

    relative_rmse = (
        after_metrics["rmse"] / reference_spread
    )

    angles_before = []
    angles_after = []

    for name in names:
        R_src = rec.images[
            src_map[name]
        ].cam_from_world().rotation.matrix()

        R_ref = reference.images[
            ref_map[name]
        ].cam_from_world().rotation.matrix()

        angles_before.append(
            rotation_error(R_src, R_ref)
        )

        angles_after.append(
            rotation_error(R_src @ Q.T, R_ref)
        )

    branch_out = out / branch
    branch_out.mkdir(exist_ok=False)

    csv_path = branch_out / "camera_residuals.csv"

    with csv_path.open(
        "x", encoding="utf-8", newline=""
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "image_name",
            "source_image_id",
            "reference_image_id",
            "before_center_error",
            "after_center_error",
            "before_rotation_error_deg",
            "after_rotation_error_deg",
        ])

        for i, name in enumerate(names):
            writer.writerow([
                name, src_map[name], ref_map[name],
                before[i], after[i],
                angles_before[i], angles_after[i],
            ])

    ids = sorted(int(i) for i in rec.points3D.keys())

    xyz = np.stack([
        rec.points3D[i].xyz for i in ids
    ]).copy()

    expected_xyz = scale * (xyz @ Q.T) + translation

    intrinsics = {
        int(i): (
            rec.cameras[i].model,
            int(rec.cameras[i].width),
            int(rec.cameras[i].height),
            np.asarray(rec.cameras[i].params).copy(),
        )
        for i in rec.cameras.keys()
    }

    poses = {}

    for i in rec.reg_image_ids():
        image = rec.images[i]
        pose = image.cam_from_world()

        poses[int(i)] = (
            image.name,
            int(image.camera_id),
            np.asarray(pose.rotation.matrix()).copy(),
            np.asarray(pose.translation).reshape(3).copy(),
            np.asarray(image.projection_center()).reshape(3).copy(),
        )

    samples = []

    for index in np.linspace(
        0, len(ids) - 1, min(64, len(ids)), dtype=int
    ):
        pid = ids[int(index)]

        point = rec.points3D[pid]
        element = point.track.elements[0]

        image_id = int(element.image_id)
        point_idx = int(element.point2D_idx)

        image = rec.images[image_id]
        obs = image.points2D[point_idx]

        require(
            obs.has_point3D()
            and int(obs.point3D_id) == pid,
            "Original sample identity mismatch"
        )

        uv = image.project_point(point.xyz)

        require(
            uv is not None and np.isfinite(uv).all(),
            "Invalid input projection"
        )

        samples.append((
            pid, image_id, point_idx,
            np.asarray(obs.xy).copy(),
            np.asarray(uv).copy(),
        ))

    sim = pc.Sim3d(M[:3, :])
    rec.transform(sim)

    target = branch_out / "sparse" / "0"
    target.mkdir(parents=True, exist_ok=False)

    rec.write(str(target))
    del rec

    require(
        {p.name for p in target.glob("*.bin")} == REQUIRED_FILES,
        "Aligned binary file set mismatch"
    )

    rec = pc.Reconstruction(str(target))

    require(
        rec.is_valid() and counts(rec) == EXPECTED[branch],
        "Aligned model validity or count mismatch"
    )

    require(
        sorted(int(i) for i in rec.points3D.keys()) == ids,
        "Aligned point identities changed"
    )

    require(
        sorted(int(i) for i in rec.reg_image_ids()) == sorted(poses),
        "Aligned registered image identities changed"
    )

    actual_xyz = np.stack([
        rec.points3D[i].xyz for i in ids
    ])

    require(
        np.allclose(actual_xyz, expected_xyz,
                    atol=TOL, rtol=TOL),
        "Aligned point coordinates mismatch"
    )

    require(
        set(rec.cameras.keys()) == set(intrinsics),
        "Camera identities changed"
    )

    for i, (model, width, height, params) in intrinsics.items():
        camera = rec.cameras[i]

        require(
            camera.model == model
            and camera.width == width
            and camera.height == height
            and np.array_equal(camera.params, params),
            "Camera intrinsics changed"
        )

    for i, (name, cid, R, t, C) in poses.items():
        image = rec.images[i]
        pose = image.cam_from_world()

        expected_R = R @ Q.T
        expected_t = scale * t - expected_R @ translation
        expected_C = scale * (Q @ C) + translation

        require(
            image.name == name and image.camera_id == cid,
            "Image metadata changed"
        )

        require(
            np.allclose(
                pose.rotation.matrix(), expected_R,
                atol=TOL, rtol=0
            )
            and np.allclose(
                pose.translation, expected_t,
                atol=TOL, rtol=TOL
            )
            and np.allclose(
                image.projection_center(), expected_C,
                atol=TOL, rtol=TOL
            ),
            f"Aligned camera pose mismatch: {i}"
        )

    actual_centers = camera_centers(
        rec, image_map(rec), names
    )

    require(
        np.allclose(
            actual_centers, predicted,
            atol=TOL, rtol=TOL
        ),
        "Aligned camera centers mismatch"
    )

    max_projection_error = 0.0

    for pid, image_id, point_idx, xy, uv in samples:
        image = rec.images[image_id]
        obs = image.points2D[point_idx]

        require(
            obs.has_point3D()
            and int(obs.point3D_id) == pid
            and np.array_equal(obs.xy, xy),
            "Sample observation identity changed"
        )

        projected = image.project_point(
            rec.points3D[pid].xyz
        )

        require(
            projected is not None
            and np.isfinite(projected).all(),
            "Aligned projection failed"
        )

        max_projection_error = max(
            max_projection_error,
            float(np.linalg.norm(projected - uv))
        )

    require(
        max_projection_error <= PIXEL_TOL,
        "Aligned reprojection invariance failed"
    )

    norm_transform = read_json(
        ROOT / source["branches"][branch]["transform_path"]
    )

    original_to_normalized = np.asarray(
        norm_transform["forward_4x4"], dtype=float
    )

    original_to_hybrid = M @ original_to_normalized

    aligned_extent = float(np.linalg.norm(
        np.ptp(actual_xyz, axis=0)
    ))

    transform_path = branch_out / "alignment_transform.json"

    transform = {
        "source_normalized_model":
            source["branches"][branch]["normalized_model"],
        "reference_normalized_model":
            source["branches"]["hybrid"]["normalized_model"],
        "aligned_model": relative(target),
        "method": "umeyama_camera_center_similarity",
        "common_registered_cameras": len(names),
        "scale": scale,
        "rotation": Q.tolist(),
        "translation": translation.tolist(),
        "forward_4x4": M.tolist(),
        "inverse_4x4": inverse.tolist(),
        "original_to_hybrid_4x4":
            original_to_hybrid.tolist(),
        "hybrid_to_original_4x4":
            np.linalg.inv(original_to_hybrid).tolist(),
        "rank_diagnostics": rank_diagnostics,
        "before_center_errors": before_metrics,
        "after_center_errors": after_metrics,
        "reference_camera_rms_spread": reference_spread,
        "relative_center_rmse": relative_rmse,
        "before_rotation_errors_deg":
            error_metrics(np.asarray(angles_before)),
        "after_rotation_errors_deg":
            error_metrics(np.asarray(angles_after)),
        "aligned_bbox_diagonal": aligned_extent,
        "metric_scale": "NOT_ESTABLISHED",
        "physical_alignment_accuracy": "NOT_ESTABLISHED",
    }

    save_json(transform_path, transform)

    ply = branch_out / "sparse_aligned.ply"
    rec.export_PLY(str(ply))

    require(ply.is_file() and ply.stat().st_size > 0,
            "Aligned PLY export failed")

    hashes = {
        relative(p): sha256(p)
        for p in (
            sorted(target.glob("*.bin"))
            + [transform_path, csv_path, ply]
        )
    }

    print("Numerical source rank:", rank_diagnostics["source_rank"])
    print("Numerical reference rank:", rank_diagnostics["reference_rank"])
    print("Alignment scale:", scale)
    print("Camera RMSE before:", before_metrics["rmse"])
    print("Camera RMSE after:", after_metrics["rmse"])
    print("Camera residual P95:", after_metrics["p95"])
    print("Camera maximum residual:", after_metrics["maximum"])
    print("Relative camera RMSE:", relative_rmse)
    print("Mean rotation difference before:", np.mean(angles_before))
    print("Mean rotation difference after:", np.mean(angles_after))
    print("Aligned bounding-box diagonal:", aligned_extent)
    print("Projection samples:", len(samples))
    print("Maximum projection discrepancy:", max_projection_error)
    print("Alignment execution: PASS")

    return {
        **transform,
        "status": "PASS",
        "registered_images": EXPECTED[branch][0],
        "sparse_points": EXPECTED[branch][1],
        "observations": EXPECTED[branch][2],
        "intrinsics_unchanged": True,
        "registered_image_ids_unchanged": True,
        "point_ids_unchanged": True,
        "projection_samples": len(samples),
        "max_projection_discrepancy_px": max_projection_error,
        "transform_path": relative(transform_path),
        "output_sha256": hashes,
        "interpretation": "UNVALIDATED_ALIGNMENT_CANDIDATE",
    }


def main():
    print("===== LEVEL 13.4 CROSS-BRANCH ALIGNMENT =====")

    source, manifest = verify_inputs()

    reference = load_branch(source, "hybrid")

    out = RUNS / (
        "cross-branch-alignment-"
        + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )

    out.mkdir(exist_ok=False)

    results = {}

    try:
        for branch in ("learned", "sift"):
            results[branch] = align_branch(
                branch, source, reference, out
            )

    finally:
        verify_model_files(manifest)
        verify_metadata()
        verify_normalized_outputs(source)

        require(
            sha256(SOURCE) == SOURCE_HASH,
            "Normalization summary changed"
        )

    summary = {
        "stage": "13.4",
        "status": "PASS",
        "object": "Buddha-S01",
        "created_at": datetime.now().astimezone().isoformat(),
        "pycolmap_version": pc.__version__,
        "source_normalization": relative(SOURCE),
        "source_normalization_sha256": SOURCE_HASH,
        "runner_sha256": sha256(Path(__file__)),
        "reference_branch": "hybrid",
        "reference_model":
            source["branches"]["hybrid"]["normalized_model"],
        "rank_relative_tolerance": RANK_TOL,
        "branches": results,
        "original_models_unchanged": True,
        "normalized_models_unchanged": True,
        "points_removed": 0,
        "physical_alignment_accuracy": "NOT_ESTABLISHED",
        "metric_scale": "NOT_ESTABLISHED",
    }

    path = out / "summary.json"
    save_json(path, summary)

    successful = sum(
        r["status"] == "PASS"
        for r in results.values()
    )

    print("\n===== LEVEL 13.4 ALIGNMENT EVALUATION: PASS =====")
    print("Attempted comparison branches:", len(results))
    print("Aligned candidate models:", successful)
    print("Reference branch: HYBRID")
    print("Original models unchanged: PASS")
    print("Normalized models unchanged: PASS")
    print("Points removed: 0")
    print("Run:", relative(out))
    print("Summary SHA256:", sha256(path))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n===== LEVEL 13.4 ALIGNMENT: FAIL =====")
        raise
