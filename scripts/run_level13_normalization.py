"""Aakriti Level 13.3 - Coordinate normalization."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pycolmap as pc

from verify_level12_inputs import (
    ROOT, RUNS, BRANCHES, REQUIRED_FILES,
    require, sha256, relative, read_json,
    verify_metadata, load_inventory,
    load_manifest, verify_model_files,
)

CONFIG = ROOT / "configs" / "level13_normalization_v1.json"

SOURCE = (
    RUNS / "alignment-inputs-20261219-105115-243083"
    / "summary.json"
)

SOURCE_HASH = (
    "b6464a2b69f0ca8bf2881f86baf231b3d1a"
    "499a3546e026cfea1274a9205a892"
)

CONFIG_PREFIX = "6c5467a4a7974b9de1246d60aadd55e4df21eae9c0"

TOL = 1e-8
PIXEL_TOL = 1e-7
AXIS_TOL = 1e-6


def save_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def model_path(branch):
    return RUNS / BRANCHES[branch]["run"] / "sparse" / "0"


def counts(rec):
    return {
        "registered_images": int(rec.num_reg_images()),
        "sparse_points": int(rec.num_points3D()),
        "observations": int(rec.compute_num_observations()),
    }


def verify_inputs():
    require(pc.__version__ == "4.2.1",
            "Unexpected PyCOLMAP version")

    config_hash = sha256(CONFIG)

    require(config_hash.startswith(CONFIG_PREFIX),
            f"Configuration fingerprint mismatch: {config_hash}")

    cfg = read_json(CONFIG)

    expected = {
        "schema_version": 1,
        "policy_id": "level13_normalization_v1",
        "object": "Buddha-S01",
        "source_inputs_run": relative(SOURCE.parent),
        "source_inputs_sha256": SOURCE_HASH,
        "coordinate_system": "right_handed",
        "canonical_up_axis": [0, 0, 1],
        "up_axis_method": "top_minus_bottom_camera_centroids",
        "yaw_method": "common_mid_ring_camera_reference",
        "reference_camera_order": "lexicographic_image_name",
        "centering_method": "arithmetic_sparse_point_centroid",
        "scale_method": "rotated_full_bounding_box_diagonal",
        "target_diagonal": 1.0,
        "missing_ring_policy": "preserve_original_rotation",
        "numerical_axis_relative_tolerance": AXIS_TOL,
        "preserve_intrinsics": True,
        "preserve_observation_ids": True,
        "preserve_original_models": True,
        "remove_points": False,
        "metric_scale": False,
        "prototype_branch": "hybrid",
        "comparison_branch": "learned",
        "cross_branch_reference": "hybrid",
    }

    require(cfg == expected, "Configuration values changed")

    require(sha256(SOURCE) == SOURCE_HASH,
            "Level 13.1 summary changed")

    source = read_json(SOURCE)

    require(
        source["stage"] == "13.1"
        and source["status"] == "PASS"
        and source["original_models_unchanged"] is True
        and source["binary_files_verified"] == 15
        and source["points_removed"] == 0,
        "Invalid Level 13.1 checkpoint"
    )

    verify_metadata()
    manifest = load_manifest()
    verify_model_files(manifest)

    previous = {
        r["path"]: (r["bytes"], r["sha256"])
        for r in source["model_manifest"]
    }

    current = {
        r["path"]: (r["bytes"], r["sha256"])
        for r in manifest.values()
    }

    require(previous == current and len(previous) == 15,
            "Model manifest mismatch")

    print("PyCOLMAP:", pc.__version__)
    print("CUDA:", pc.has_cuda)
    print("Configuration SHA256:", config_hash)
    print("Level 13.1 provenance: PASS")
    print("Original binary fingerprints: 15/15 PASS")

    return cfg, config_hash, source, manifest


def load_model(branch, source):
    rec = pc.Reconstruction(str(model_path(branch)))

    require(rec.is_valid(), f"Invalid model: {branch}")

    for key, value in counts(rec).items():
        require(
            value == BRANCHES[branch][key]
            == source["branches"][branch][key],
            f"Count mismatch: {branch}/{key}"
        )

    ids = sorted(int(i) for i in rec.reg_image_ids())

    require(
        ids == source["branches"][branch]["registered_image_ids"],
        f"Registration mismatch: {branch}"
    )

    return rec


def camera_geometry(rec, inventory):
    geometry = {}

    for image_id in rec.reg_image_ids():
        image = rec.images[image_id]
        row = inventory[image_id]

        require(image.name == row["working_name"],
                "Image identity mismatch")

        center = np.asarray(
            image.projection_center(), dtype=float
        ).reshape(3).copy()

        require(np.isfinite(center).all(),
                "Nonfinite camera center")

        require(image.name not in geometry,
                "Duplicate image name")

        geometry[image.name] = (row["ring"], center)

    return geometry


def estimate_axis(geometry):
    centers = np.stack([v[1] for v in geometry.values()])

    spread = float(np.median(
        np.linalg.norm(
            centers - centers.mean(axis=0), axis=1
        )
    ))

    require(np.isfinite(spread) and spread > 0,
            "Degenerate camera spread")

    groups = {
        ring: [v[1] for v in geometry.values() if v[0] == ring]
        for ring in ("bottom", "mid", "top")
    }

    centroids = {
        ring: np.mean(values, axis=0)
        for ring, values in groups.items()
        if values
    }

    result = {
        "centroids": centroids,
        "ring_counts": {
            r: len(v) for r, v in groups.items()
        },
        "camera_spread": spread,
        "up": None,
        "separation": None,
        "relative_separation": None,
    }

    if not groups["bottom"] or not groups["top"]:
        return result

    delta = centroids["top"] - centroids["bottom"]
    length = float(np.linalg.norm(delta))

    require(length > AXIS_TOL * spread,
            "Degenerate vertical-axis estimate")

    result["up"] = delta / length
    result["separation"] = length
    result["relative_separation"] = length / spread

    return result


def horizontal(geometry, axis, name):
    offset = (
        geometry[name][1]
        - axis["centroids"]["mid"]
    )

    up = axis["up"]

    return offset - np.dot(offset, up) * up


def choose_reference(geometry, axes):
    common = (
        set(geometry["learned"])
        & set(geometry["hybrid"])
    )

    for name in sorted(common):

        if not all(
            geometry[b][name][0] == "mid"
            for b in ("learned", "hybrid")
        ):
            continue

        if all(
            np.linalg.norm(
                horizontal(geometry[b], axes[b], name)
            ) > AXIS_TOL * axes[b]["camera_spread"]
            for b in ("learned", "hybrid")
        ):
            return name

    raise RuntimeError("No suitable common mid-ring reference")


def build_rotation(branch, geometry, axis, reference):
    if axis["up"] is None:
        require(branch == "sift",
                f"Unexpected missing ring: {branch}")

        return np.eye(3), "UNRESOLVED_MISSING_BOTTOM_RING"

    z = axis["up"]
    h = horizontal(geometry, axis, reference)
    x = h / np.linalg.norm(h)

    y = np.cross(z, x)
    y /= np.linalg.norm(y)

    x = np.cross(y, z)

    Q = np.stack([x, y, z])

    require(
        np.allclose(Q @ Q.T, np.eye(3),
                    atol=1e-10, rtol=0),
        "Rotation orthogonality failed"
    )

    require(
        np.isclose(np.linalg.det(Q), 1.0,
                   atol=1e-10, rtol=0),
        "Invalid rotation determinant"
    )

    require(
        np.allclose(Q @ z, [0, 0, 1],
                    atol=1e-10, rtol=0),
        "Vertical alignment failed"
    )

    return Q, "RING_ESTIMATED_UP_AND_REFERENCE_YAW"


def normalize_branch(branch, source, geometry, axis, reference, out):
    rec = load_model(branch, source)

    original_counts = counts(rec)

    point_ids = sorted(int(i) for i in rec.points3D.keys())

    xyz = np.stack([
        rec.points3D[i].xyz for i in point_ids
    ]).copy()

    require(np.isfinite(xyz).all(),
            "Nonfinite sparse points")

    Q, orientation = build_rotation(
        branch, geometry, axis, reference
    )

    centroid = xyz.mean(axis=0)
    rotated = (xyz - centroid) @ Q.T

    diagonal = float(
        np.linalg.norm(np.ptp(rotated, axis=0))
    )

    require(np.isfinite(diagonal) and diagonal > 0,
            "Invalid bounding-box diagonal")

    scale = 1.0 / diagonal
    translation = -scale * (Q @ centroid)

    forward = np.eye(4)
    forward[:3, :3] = scale * Q
    forward[:3, 3] = translation

    inverse = np.eye(4)
    inverse[:3, :3] = Q.T / scale
    inverse[:3, 3] = centroid

    require(
        np.allclose(inverse @ forward, np.eye(4),
                    atol=TOL, rtol=TOL),
        "Inverse transformation mismatch"
    )

    expected_xyz = rotated * scale

    percentile_bounds = np.percentile(
        rotated, [1, 99], axis=0
    )

    robust_extent = float(np.linalg.norm(
        percentile_bounds[1] - percentile_bounds[0]
    ))

    cameras = {}

    for i in rec.cameras.keys():
        camera = rec.cameras[i]

        cameras[int(i)] = (
            camera.model,
            int(camera.width),
            int(camera.height),
            np.asarray(camera.params).copy(),
        )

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
        0, len(point_ids) - 1,
        min(64, len(point_ids)), dtype=int
    ):
        pid = point_ids[int(index)]
        point = rec.points3D[pid]
        element = point.track.elements[0]

        image_id = int(element.image_id)
        point_idx = int(element.point2D_idx)

        image = rec.images[image_id]
        obs = image.points2D[point_idx]

        require(
            obs.has_point3D()
            and int(obs.point3D_id) == pid,
            "Observation identity mismatch"
        )

        uv = image.project_point(point.xyz)

        require(
            uv is not None and np.isfinite(uv).all(),
            "Invalid original projection"
        )

        samples.append((
            pid, image_id, point_idx,
            np.asarray(obs.xy).copy(),
            np.asarray(uv).copy(),
        ))

    sim = pc.Sim3d(forward[:3, :])

    require(
        np.allclose(sim.matrix(), forward[:3, :],
                    atol=TOL, rtol=TOL),
        "Sim3d matrix mismatch"
    )

    rec.transform(sim)

    target = out / branch / "sparse" / "0"
    target.mkdir(parents=True, exist_ok=False)

    rec.write(str(target))
    del rec

    require(
        {p.name for p in target.glob("*.bin")} == REQUIRED_FILES,
        "Written binary file set mismatch"
    )

    rec = pc.Reconstruction(str(target))

    require(rec.is_valid(), "Written reconstruction invalid")

    require(counts(rec) == original_counts,
            "Reconstruction counts changed")

    require(
        sorted(int(i) for i in rec.reg_image_ids()) == sorted(poses),
        "Registered image identities changed"
    )

    require(
        sorted(int(i) for i in rec.points3D.keys()) == point_ids,
        "Sparse point identities changed"
    )

    transformed = np.stack([
        rec.points3D[i].xyz for i in point_ids
    ])

    require(
        np.allclose(transformed, expected_xyz,
                    atol=TOL, rtol=0),
        "Transformed point coordinates mismatch"
    )

    normalized_diagonal = float(
        np.linalg.norm(np.ptp(transformed, axis=0))
    )

    centroid_norm = float(np.linalg.norm(
        transformed.mean(axis=0)
    ))

    require(abs(normalized_diagonal - 1.0) <= TOL,
            "Normalized diagonal mismatch")

    require(centroid_norm <= TOL,
            "Normalized centroid mismatch")

    restored = (
        transformed @ inverse[:3, :3].T
        + inverse[:3, 3]
    )

    require(
        np.allclose(restored, xyz, atol=TOL, rtol=TOL),
        "Inverse point transformation failed"
    )

    require(set(rec.cameras.keys()) == set(cameras),
            "Camera identities changed")

    for i, (model, width, height, params) in cameras.items():
        camera = rec.cameras[i]

        require(
            camera.model == model
            and camera.width == width
            and camera.height == height
            and np.array_equal(camera.params, params),
            f"Camera intrinsics changed: {i}"
        )

    max_center_error = 0.0

    for i, (name, cid, R, t, C) in poses.items():
        image = rec.images[i]
        pose = image.cam_from_world()

        expected_R = R @ Q.T

        expected_t = (
            scale * t - expected_R @ translation
        )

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
            f"Camera pose transformation failed: {i}"
        )

        max_center_error = max(
            max_center_error,
            float(np.linalg.norm(
                image.projection_center() - expected_C
            ))
        )

    max_projection_error = 0.0

    for pid, image_id, point_idx, xy, uv in samples:
        image = rec.images[image_id]
        obs = image.points2D[point_idx]

        require(
            obs.has_point3D()
            and int(obs.point3D_id) == pid
            and np.array_equal(obs.xy, xy),
            "Sample observation changed"
        )

        projected = image.project_point(
            rec.points3D[pid].xyz
        )

        require(
            projected is not None
            and np.isfinite(projected).all(),
            "Transformed projection failed"
        )

        max_projection_error = max(
            max_projection_error,
            float(np.linalg.norm(projected - uv))
        )

    require(
        max_projection_error <= PIXEL_TOL,
        "Sample reprojection invariance failed"
    )

    transform = {
        "source_model": relative(model_path(branch)),
        "normalized_model": relative(target),
        "orientation_status": orientation,
        "reference_image": (
            reference if axis["up"] is not None else None
        ),
        "ring_counts": axis["ring_counts"],
        "ring_centroids_original": {
            r: v.tolist()
            for r, v in axis["centroids"].items()
        },
        "camera_spread_original": axis["camera_spread"],
        "estimated_up_original": (
            axis["up"].tolist()
            if axis["up"] is not None else None
        ),
        "top_bottom_centroid_separation_original":
            axis["separation"],
        "top_bottom_separation_over_camera_spread":
            axis["relative_separation"],
        "point_centroid_original": centroid.tolist(),
        "rotation": Q.tolist(),
        "scale": scale,
        "translation": translation.tolist(),
        "forward_4x4": forward.tolist(),
        "inverse_4x4": inverse.tolist(),
        "rotated_full_bbox_diagonal_original": diagonal,
        "rotated_percentile_1_99_bbox_diagonal_original":
            robust_extent,
        "percentile_extent_over_full_extent":
            robust_extent / diagonal,
        "normalized_bbox_diagonal": normalized_diagonal,
        "metric_scale": "NOT_ESTABLISHED",
        "points_removed": 0,
    }

    transform_path = out / branch / "transform.json"
    save_json(transform_path, transform)

    ply = out / branch / "sparse_normalized.ply"
    rec.export_PLY(str(ply))

    require(ply.is_file() and ply.stat().st_size > 0,
            "PLY export failed")

    output_hashes = {
        relative(p): sha256(p)
        for p in (
            sorted(target.glob("*.bin"))
            + [transform_path, ply]
        )
    }

    print(
        f"\n{branch.upper()}: PASS"
        f" | images={original_counts['registered_images']}"
        f" | points={original_counts['sparse_points']}"
    )

    print("  Orientation:", orientation)
    print("  Scale:", scale)
    print("  Bounding-box diagonal:", normalized_diagonal)
    print("  Centroid norm:", centroid_norm)
    print("  Projection samples:", len(samples))
    print("  Maximum projection discrepancy:", max_projection_error)
    print("  Central/full extent ratio:", robust_extent / diagonal)
    print("  Ring separation/spread:", axis["relative_separation"])

    return {
        **original_counts,
        "status": "PASS",
        "orientation_status": orientation,
        "normalized_model": relative(target),
        "transform_path": relative(transform_path),
        "scale": scale,
        "normalized_bbox_diagonal": normalized_diagonal,
        "centroid_norm": centroid_norm,
        "projection_samples": len(samples),
        "max_projection_discrepancy_px": max_projection_error,
        "max_camera_center_discrepancy": max_center_error,
        "max_point_transform_discrepancy": float(np.max(
            np.linalg.norm(transformed - expected_xyz, axis=1)
        )),
        "max_inverse_point_discrepancy": float(np.max(
            np.linalg.norm(restored - xyz, axis=1)
        )),
        "percentile_extent_over_full_extent":
            robust_extent / diagonal,
        "top_bottom_separation_over_camera_spread":
            axis["relative_separation"],
        "intrinsics_unchanged": True,
        "registered_image_ids_unchanged": True,
        "point_ids_unchanged": True,
        "sample_observation_identities_unchanged": True,
        "output_sha256": output_hashes,
    }


def main():
    print("===== LEVEL 13.3 COORDINATE NORMALIZATION =====")

    cfg, config_hash, source, manifest = verify_inputs()

    inventory = load_inventory()

    geometry = {}

    for branch in BRANCHES:
        rec = load_model(branch, source)
        geometry[branch] = camera_geometry(rec, inventory)
        del rec

    axes = {
        branch: estimate_axis(value)
        for branch, value in geometry.items()
    }

    require(
        axes["sift"]["up"] is None
        and axes["learned"]["up"] is not None
        and axes["hybrid"]["up"] is not None,
        "Unexpected camera ring coverage"
    )

    reference = choose_reference(geometry, axes)

    print("Common mid-ring yaw reference:", reference)

    out = RUNS / (
        "coordinate-normalization-"
        + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )

    out.mkdir(exist_ok=False)

    results = {}

    try:
        for branch in ("hybrid", "learned", "sift"):
            results[branch] = normalize_branch(
                branch, source,
                geometry[branch], axes[branch],
                reference, out
            )

    finally:
        verify_model_files(manifest)
        verify_metadata()

        require(
            sha256(CONFIG) == config_hash,
            "Configuration changed during execution"
        )

        require(
            sha256(SOURCE) == SOURCE_HASH,
            "Source checkpoint changed"
        )

    summary = {
        "stage": "13.3",
        "status": "PASS",
        "object": "Buddha-S01",
        "created_at": datetime.now().astimezone().isoformat(),
        "pycolmap_version": pc.__version__,
        "source_inputs": relative(SOURCE),
        "source_inputs_sha256": SOURCE_HASH,
        "config_path": relative(CONFIG),
        "config_sha256": config_hash,
        "runner_sha256": sha256(Path(__file__)),
        "shared_mid_ring_reference": reference,
        "branches": results,
        "original_models_unchanged": True,
        "binary_files_rechecked": len(manifest),
        "points_removed": 0,
        "cross_branch_alignment": "NOT_RUN",
        "independent_full_observation_audit": "NOT_RUN",
        "metric_scale": "NOT_ESTABLISHED",
    }

    summary_path = out / "summary.json"
    save_json(summary_path, summary)

    print("\n===== LEVEL 13.3 COORDINATE NORMALIZATION: PASS =====")
    print("Normalized models:", len(results))
    print("Original binary files verified:", len(manifest))
    print("Original models unchanged: PASS")
    print("Points removed: 0")
    print("Cross-branch alignment: NOT_RUN")
    print("SIFT orientation: UNRESOLVED_MISSING_BOTTOM_RING")
    print("Run:", relative(out))
    print("Summary SHA256:", sha256(summary_path))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n===== LEVEL 13.3 COORDINATE NORMALIZATION: FAIL =====")
        raise
