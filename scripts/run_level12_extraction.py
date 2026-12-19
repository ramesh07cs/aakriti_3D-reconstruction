"""Aakriti Level 12.2: Sparse reconstruction statistical extraction."""

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pycolmap as pc

from verify_level12_inputs import (
    ROOT,
    RUNS,
    BRANCHES,
    require,
    sha256,
    relative,
    read_json,
    verify_metadata,
    load_inventory,
    load_manifest,
    verify_model_files,
)


SOURCE = (
    RUNS
    / "sparse-quality-inputs-20261219-101219-364760"
    / "summary.json"
)

SOURCE_SHA256 = (
    "6e5ef39bda91442e4db27bd32d65e5cfc"
    "108a0f3a8dd00a0b66316712491baac"
)

RINGS = ("bottom", "mid", "top")


def save_csv(path, rows):
    require(len(rows) > 0, f"No rows for {path}")

    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def save_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def extract_branch(branch, inventory, out):

    expected = BRANCHES[branch]

    model_path = (
        RUNS / expected["run"] / "sparse" / "0"
    )

    reconstruction = pc.Reconstruction(str(model_path))

    require(
        reconstruction.is_valid(),
        f"Invalid reconstruction: {branch}",
    )

    registered = set(reconstruction.reg_image_ids())

    require(
        len(registered) == expected["registered_images"],
        "Registration count changed",
    )

    images = {
        image_id: reconstruction.images[image_id]
        for image_id in registered
    }

    image_points = {
        image_id: image.points2D
        for image_id, image in images.items()
    }

    image_rows = []
    camera_rows = []
    pose_rows = []
    point_rows = []
    ring_rows = []

    camera_usage = Counter(
        image.camera_id for image in images.values()
    )

    observation_counts = Counter()

    track_links = {}

    short_distinct_view_tracks = 0
    repeated_image_tracks = 0
    invalid_stored_errors = 0

    # --------------------------------------------------
    # 1. Extract camera intrinsics
    # --------------------------------------------------

    for camera_id in sorted(reconstruction.cameras.keys()):

        camera = reconstruction.cameras[camera_id]

        require(
            camera.model == pc.CameraModelId.SIMPLE_RADIAL,
            f"Unexpected camera model: {camera.model}",
        )

        params = np.asarray(camera.params, dtype=float)

        require(
            params.shape == (4,) and np.isfinite(params).all(),
            f"Invalid camera parameters: {camera_id}",
        )

        f, cx, cy, k = params

        camera_rows.append({
            "camera_id": int(camera_id),
            "model": "SIMPLE_RADIAL",
            "width": int(camera.width),
            "height": int(camera.height),
            "focal_length_px": float(f),
            "cx_px": float(cx),
            "cy_px": float(cy),
            "radial_k": float(k),
            "normalized_focal_length":
                float(f / max(camera.width, camera.height)),
            "registered_images_using_camera":
                camera_usage[camera_id],
        })

    # --------------------------------------------------
    # 2. Extract registered camera poses
    # --------------------------------------------------

    for image_id in sorted(registered):

        image = images[image_id]

        transform = image.cam_from_world()

        rotation = np.asarray(
            transform.rotation.matrix(), dtype=float
        )

        translation = np.asarray(
            transform.translation, dtype=float
        ).reshape(3)

        center = np.asarray(
            image.projection_center(), dtype=float
        ).reshape(3)

        direction = np.asarray(
            image.viewing_direction(), dtype=float
        ).reshape(3)

        require(
            all(np.isfinite(a).all() for a in (
                rotation, translation, center, direction
            )),
            f"Nonfinite pose: {image_id}",
        )

        require(
            rotation.shape == (3, 3),
            f"Invalid rotation shape: {image_id}",
        )

        # A numerical consistency check, not a quality threshold.
        require(
            np.allclose(
                rotation @ rotation.T,
                np.eye(3),
                atol=1e-8,
                rtol=0,
            )
            and np.isclose(
                np.linalg.det(rotation),
                1.0,
                atol=1e-8,
                rtol=0,
            ),
            f"Invalid rotation matrix: {image_id}",
        )

        require(
            np.allclose(
                center,
                -rotation.T @ translation,
                atol=1e-8,
                rtol=1e-8,
            ),
            f"Camera center mismatch: {image_id}",
        )

        row = {
            "image_id": int(image_id),
            "image_name": image.name,
            "ring": inventory[image_id]["ring"],
            "camera_id": int(image.camera_id),
            "center_x": float(center[0]),
            "center_y": float(center[1]),
            "center_z": float(center[2]),
            "direction_x": float(direction[0]),
            "direction_y": float(direction[1]),
            "direction_z": float(direction[2]),
            "tx": float(translation[0]),
            "ty": float(translation[1]),
            "tz": float(translation[2]),
        }

        for i in range(3):
            for j in range(3):
                row[f"r{i}{j}"] = float(rotation[i, j])

        pose_rows.append(row)

    # --------------------------------------------------
    # 3. Extract sparse points and track observations
    # --------------------------------------------------

    obs_path = out / "observations.csv"

    fields = [
        "image_id",
        "point2D_idx",
        "point3D_id",
        "x_px",
        "y_px",
    ]

    with obs_path.open("x", encoding="utf-8", newline="") as f:

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for point_id in sorted(reconstruction.points3D.keys()):

            point = reconstruction.points3D[point_id]

            xyz = np.asarray(point.xyz, dtype=float).reshape(3)
            color = np.asarray(point.color).reshape(3)

            require(
                np.isfinite(xyz).all(),
                f"Nonfinite point: {point_id}",
            )

            elements = point.track.elements
            track_length = len(elements)

            require(
                track_length == point.track.length(),
                f"Track length mismatch: {point_id}",
            )

            distinct_images = {
                int(element.image_id)
                for element in elements
            }

            if len(distinct_images) < 2:
                short_distinct_view_tracks += 1

            if len(distinct_images) < track_length:
                repeated_image_tracks += 1

            error = float(point.error)

            error_valid = bool(
                np.isfinite(error) and error >= 0
            )

            if not error_valid:
                invalid_stored_errors += 1

            point_rows.append({
                "point3D_id": int(point_id),
                "x": float(xyz[0]),
                "y": float(xyz[1]),
                "z": float(xyz[2]),
                "red": int(color[0]),
                "green": int(color[1]),
                "blue": int(color[2]),
                "track_length": track_length,
                "distinct_registered_images":
                    len(distinct_images),
                "stored_error_px": error,
                "stored_error_valid": int(error_valid),
            })

            for element in elements:

                image_id = int(element.image_id)
                idx = int(element.point2D_idx)

                require(
                    image_id in registered,
                    f"Track references unregistered image: {image_id}",
                )

                points2D = image_points[image_id]

                require(
                    0 <= idx < len(points2D),
                    f"Invalid point2D index: {image_id}/{idx}",
                )

                observation = points2D[idx]

                require(
                    observation.has_point3D()
                    and int(observation.point3D_id) == point_id,
                    f"Track back-reference mismatch: {point_id}",
                )

                key = (image_id, idx)

                require(
                    key not in track_links,
                    f"Duplicate observation reference: {key}",
                )

                track_links[key] = point_id

                xy = np.asarray(
                    observation.xy, dtype=float
                ).reshape(2)

                require(
                    np.isfinite(xy).all(),
                    f"Invalid observation coordinates: {key}",
                )

                writer.writerow({
                    "image_id": image_id,
                    "point2D_idx": idx,
                    "point3D_id": int(point_id),
                    "x_px": float(xy[0]),
                    "y_px": float(xy[1]),
                })

                observation_counts[image_id] += 1

    # --------------------------------------------------
    # 4. Independent reverse observation verification
    # --------------------------------------------------

    for image_id in sorted(registered):

        count = 0

        for idx, observation in enumerate(image_points[image_id]):

            if not observation.has_point3D():
                continue

            key = (image_id, idx)

            require(
                key in track_links,
                f"Observation missing from 3D track: {key}",
            )

            require(
                track_links.pop(key)
                == int(observation.point3D_id),
                f"Reverse track mismatch: {key}",
            )

            count += 1

        require(
            count == observation_counts[image_id],
            f"Image observation count mismatch: {image_id}",
        )

    require(
        not track_links,
        "Unmatched track references remain",
    )

    # --------------------------------------------------
    # 5. Extract all 96 image records, including failures
    # --------------------------------------------------

    for image_id, info in sorted(inventory.items()):

        is_registered = image_id in registered

        total_features = (
            len(image_points[image_id])
            if is_registered else None
        )

        observations = observation_counts[image_id]

        image_rows.append({
            "image_id": image_id,
            "image_name": info["working_name"],
            "ring": info["ring"],
            "width": int(info["width"]),
            "height": int(info["height"]),
            "registered": int(is_registered),
            "camera_id":
                int(images[image_id].camera_id)
                if is_registered else None,
            "model_keypoints": total_features,
            "observations": observations,
            "triangulated_feature_ratio":
                observations / total_features
                if total_features else None,
        })

    # --------------------------------------------------
    # 6. Registration coverage by ring
    # --------------------------------------------------

    for ring in RINGS:

        rows = [
            row for row in image_rows
            if row["ring"] == ring
        ]

        registered_count = sum(
            row["registered"] for row in rows
        )

        ring_rows.append({
            "ring": ring,
            "input_images": len(rows),
            "registered_images": registered_count,
            "unregistered_images":
                len(rows) - registered_count,
            "registration_rate_percent":
                100.0 * registered_count / len(rows),
            "observations":
                sum(row["observations"] for row in rows),
        })

    # --------------------------------------------------
    # 7. Validate totals
    # --------------------------------------------------

    total_observations = sum(observation_counts.values())

    require(
        len(point_rows) == expected["sparse_points"],
        "Sparse point count mismatch",
    )

    require(
        total_observations == expected["observations"],
        "Observation count mismatch",
    )

    require(
        total_observations
        == sum(row["track_length"] for row in point_rows),
        "Track observation total mismatch",
    )

    require(
        total_observations
        == reconstruction.compute_num_observations(),
        "PyCOLMAP observation count mismatch",
    )

    require(
        sum(row["registered"] for row in image_rows)
        == expected["registered_images"],
        "Image registration total mismatch",
    )

    # --------------------------------------------------
    # 8. Save extracted records
    # --------------------------------------------------

    save_csv(out / "images.csv", image_rows)
    save_csv(out / "cameras.csv", camera_rows)
    save_csv(out / "poses.csv", pose_rows)
    save_csv(out / "points.csv", point_rows)
    save_csv(out / "rings.csv", ring_rows)

    result = {
        "branch": branch,
        "model_path": relative(model_path),
        "input_images": len(image_rows),
        "registered_images": len(registered),
        "cameras": len(camera_rows),
        "registered_cameras": len(camera_usage),
        "sparse_points": len(point_rows),
        "observations": total_observations,
        "mean_track_length":
            total_observations / len(point_rows),
        "track_observation_consistency": "PASS",
        "tracks_with_fewer_than_two_distinct_views":
            short_distinct_view_tracks,
        "tracks_with_repeated_image_ids":
            repeated_image_tracks,
        "invalid_stored_reprojection_errors":
            invalid_stored_errors,
        "rings": ring_rows,
        "output_sha256": {
            p.name: sha256(p)
            for p in sorted(out.glob("*.csv"))
        },
    }

    save_json(out / "summary.json", result)

    print(f"\n===== {branch.upper()} =====")
    print("Registered images:", len(registered))
    print("Cameras:", len(camera_rows))
    print("Sparse points:", len(point_rows))
    print("Observations:", total_observations)
    print("Mean track length:",
          f"{result['mean_track_length']:.6f}")

    for row in ring_rows:
        print(
            f"{row['ring']}: "
            f"{row['registered_images']}/{row['input_images']}"
        )

    print("Repeated-image tracks:", repeated_image_tracks)
    print("Tracks with fewer than two distinct views:",
          short_distinct_view_tracks)
    print("Invalid stored errors:", invalid_stored_errors)
    print("Bidirectional track verification: PASS")

    return result


def main():

    print("===== LEVEL 12.2 STATISTICAL EXTRACTION =====")

    require(
        pc.__version__ == "4.2.1",
        "PyCOLMAP version mismatch",
    )

    require(
        sha256(SOURCE) == SOURCE_SHA256,
        "Level 12.1 summary fingerprint mismatch",
    )

    source = read_json(SOURCE)

    require(
        source["stage"] == "12.1"
        and source["status"] == "PASS",
        "Level 12.1 checkpoint not passed",
    )

    verify_metadata()

    manifest = load_manifest()
    verify_model_files(manifest)

    inventory = load_inventory()

    out = RUNS / (
        "sparse-quality-extraction-"
        + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )

    out.mkdir(exist_ok=False)

    results = {}

    for branch in BRANCHES:

        branch_out = out / branch
        branch_out.mkdir()

        results[branch] = extract_branch(
            branch, inventory, branch_out
        )

    # Verify that no original model was modified.
    verify_model_files(manifest)
    verify_metadata()

    summary = {
        "stage": "12.2",
        "status": "PASS",
        "object": "Buddha-S01",
        "source_summary": relative(SOURCE),
        "source_summary_sha256": SOURCE_SHA256,
        "extractor_sha256": sha256(Path(__file__)),
        "pycolmap_version": pc.__version__,
        "branches": results,
        "original_models_unchanged": True,
        "absolute_geometric_accuracy": "NOT_ESTABLISHED",
        "coordinate_scale": "ARBITRARY_SFM_UNITS",
        "output_sha256": {
            relative(p): sha256(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
    }

    save_json(out / "summary.json", summary)

    print("\n===== LEVEL 12.2 EXTRACTION: PASS =====")
    print("Branches processed:", len(results))
    print("Image records:", sum(
        r["input_images"] for r in results.values()
    ))
    print("Sparse points:", sum(
        r["sparse_points"] for r in results.values()
    ))
    print("Observations:", sum(
        r["observations"] for r in results.values()
    ))
    print("Original models unchanged: PASS")
    print("Run:", relative(out))
    print("Summary SHA256:", sha256(out / "summary.json"))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n===== LEVEL 12.2 EXTRACTION: FAIL =====")
        raise
    