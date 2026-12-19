"""Aakriti Level 14.3 - Workspace audit and mask preparation."""

import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc

from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[1]

RUN = (
    ROOT / "runs"
    / "dense-workspace-hybrid-20261219-122318-415928"
)

WORKSPACE = RUN / "workspace"

CONFIG = ROOT / "configs/level14_dense_v1.json"

CONFIG_HASH = (
    "526c7dba81b592759f31a5c79c5cc373a"
    "4d6fe8411de693db73f7e0b9c278b7a"
)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def relative(path):
    return path.relative_to(ROOT).as_posix()


def model_name(camera):
    return str(camera.model).split(".")[-1]


def read_lines(path):
    return [
        line.strip()
        for line in path.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def pinhole_params(camera):
    model = model_name(camera)
    p = np.asarray(camera.params, dtype=np.float64)

    if model == "PINHOLE":
        return tuple(p)

    if model == "SIMPLE_PINHOLE":
        f, cx, cy = p
        return f, f, cx, cy

    raise RuntimeError(
        f"Unexpected undistorted camera model: {model}"
    )


def inverse_map(u, v, original, undistorted):
    """Undistorted COLMAP pixels -> distorted COLMAP pixels."""

    require(
        model_name(original) == "SIMPLE_RADIAL",
        "Unsupported original camera model",
    )

    f, cx, cy, k = np.asarray(
        original.params, dtype=np.float64
    )

    fx, fy, ux, uy = pinhole_params(undistorted)

    x = (u - ux) / fx
    y = (v - uy) / fy

    radial = 1.0 + k * (x * x + y * y)

    return (
        f * x * radial + cx,
        f * y * radial + cy,
    )


def verify_configuration():
    require(
        sha256(CONFIG) == CONFIG_HASH,
        "Configuration fingerprint mismatch",
    )

    config = read_json(CONFIG)

    pre_path = ROOT / config["source_preflight"]

    require(
        sha256(pre_path) == config["source_preflight_sha256"],
        "Preflight fingerprint mismatch",
    )

    pre = read_json(pre_path)

    inventory_path = pre_path.parent / "dense_image_inventory.json"

    require(
        sha256(inventory_path)
        == pre["output_sha256"]["dense_image_inventory.json"],
        "Dense image inventory fingerprint mismatch",
    )

    execution = read_json(RUN / "execution.json")
    command = read_json(RUN / "command.json")

    require(execution["exit_code"] == 0, "Undistortion failed")

    require(
        command["configuration_sha256"] == CONFIG_HASH,
        "Undistortion configuration differs",
    )

    return config, pre, read_json(inventory_path), execution


def verify_source_model(config, pre):
    model = ROOT / config["primary_model"]

    expected = pre["models"]["hybrid_normalized"]["binary_sha256"]

    for name, digest in expected.items():
        require(
            sha256(model / name) == digest,
            f"Source model changed: {name}",
        )

    return model


def make_review_sheets(items, output):
    for start in range(0, len(items), 12):
        sheet = Image.new("RGB", (1000, 780), "white")
        draw = ImageDraw.Draw(sheet)

        for j, (label, image) in enumerate(
            items[start:start + 12]
        ):
            x = (j % 4) * 250
            y = (j // 4) * 260

            thumb = ImageOps.contain(image, (232, 226))

            sheet.paste(
                thumb,
                (x + (250 - thumb.width) // 2, y + 24),
            )

            draw.text(
                (x + 8, y + 6),
                label,
                fill="black",
            )

        sheet.save(
            output / f"mask_review_{start // 12 + 1:02d}.png"
        )


def main():
    require(pc.__version__ == "4.2.1", "PyCOLMAP version differs")

    config, pre, inventory, execution = verify_configuration()

    original_path = verify_source_model(config, pre)

    original = pc.Reconstruction(str(original_path))

    undistorted = pc.Reconstruction(
        str(WORKSPACE / "sparse")
    )

    require(original.is_valid(), "Invalid original reconstruction")
    require(undistorted.is_valid(), "Invalid undistorted reconstruction")

    original_images = {
        original.images[i].name: original.images[i]
        for i in original.reg_image_ids()
    }

    undistorted_images = {
        undistorted.images[i].name: undistorted.images[i]
        for i in undistorted.reg_image_ids()
    }

    rows = {r["working_name"]: r for r in inventory}

    require(
        len(rows) == 96
        and set(rows) == set(original_images)
        == set(undistorted_images),
        "Registered image inventory mismatch",
    )

    actual_images = {
        p.relative_to(WORKSPACE / "images").as_posix()
        for p in (WORKSPACE / "images").rglob("*")
        if p.is_file()
    }

    require(
        actual_images == set(rows),
        "Undistorted image files differ from camera inventory",
    )

    # Verify sparse point geometry.

    source_ids = set(original.points3D.keys())
    output_ids = set(undistorted.points3D.keys())

    require(
        len(source_ids) == 43459,
        "Unexpected original sparse point count",
    )

    require(
        bool(output_ids) and output_ids.issubset(source_ids),
        "Unexpected undistorted point identities",
    )

    max_xyz = max(
        float(np.linalg.norm(
            original.points3D[i].xyz
            - undistorted.points3D[i].xyz
        ))
        for i in output_ids
    )

    require(max_xyz <= 1e-8, "Sparse point coordinates changed")

    print("\n===== SPARSE GEOMETRY =====")
    print("Original points:", len(source_ids))
    print("Undistorted points:", len(output_ids))
    print("Points omitted:", len(source_ids - output_ids))
    print("Maximum XYZ discrepancy:", max_xyz)

    # Verify generated stereo configuration.

    patch_file = WORKSPACE / "stereo/patch-match.cfg"
    fusion_file = WORKSPACE / "stereo/fusion.cfg"

    patch = read_lines(patch_file)
    fusion = read_lines(fusion_file)

    require(
        len(patch) == 192
        and set(patch[::2]) == set(rows),
        "Invalid PatchMatch reference inventory",
    )

    require(
        len(fusion) == 96
        and set(fusion) == set(rows),
        "Invalid fusion image inventory",
    )

    for source_line in patch[1::2]:
        values = [s.strip() for s in source_line.split(",")]

        if values[0] == "__auto__":
            require(
                len(values) == 2 and int(values[1]) > 0,
                "Invalid automatic source selection",
            )
        else:
            require(
                all(name in rows for name in values),
                "Unknown source image",
            )

    print("\n===== STEREO CONFIGURATION =====")
    print("PatchMatch references:", len(patch[::2]))
    print("Fusion references:", len(fusion))
    print("Source configuration:", dict(Counter(patch[1::2])))

    # Preserve original generated workspace fingerprints.

    workspace_hashes = {
        relative(p): sha256(p)
        for p in sorted(WORKSPACE.rglob("*"))
        if p.is_file()
    }

    # Create an independent mask-preparation output.

    audit = RUN / (
        "workspace-audit-"
        + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )

    masks = audit / "masks_undistorted"
    reviews = audit / "mask_review"

    masks.mkdir(parents=True)
    reviews.mkdir()

    results = []
    review_items = []

    max_center = 0.0
    max_rotation = 0.0
    total_observations = 0

    ordered = sorted(
        rows.items(),
        key=lambda entry: (
            entry[1]["ring"],
            entry[1]["preview_id"],
        ),
    )

    print("\n===== CAMERA, IMAGE AND MASK AUDIT =====")

    for n, (name, row) in enumerate(ordered, 1):
        a = original_images[name]
        b = undistorted_images[name]

        ca = original.cameras[a.camera_id]
        cb = undistorted.cameras[b.camera_id]

        require(
            model_name(cb) in ("PINHOLE", "SIMPLE_PINHOLE"),
            f"Unexpected undistorted camera: {name}",
        )

        require(
            np.isfinite(ca.params).all()
            and np.isfinite(cb.params).all(),
            f"Invalid camera parameters: {name}",
        )

        center_error = float(np.linalg.norm(
            a.projection_center() - b.projection_center()
        ))

        rotation_error = float(np.linalg.norm(
            a.cam_from_world().rotation.matrix()
            - b.cam_from_world().rotation.matrix()
        ))

        require(
            center_error <= 1e-8
            and rotation_error <= 1e-8,
            f"Camera pose changed: {name}",
        )

        max_center = max(max_center, center_error)
        max_rotation = max(max_rotation, rotation_error)

        # Verify original observations through inverse mapping.

        require(
            len(a.points2D) == len(b.points2D),
            f"Observation indexing changed: {name}",
        )

        old_xy = []
        new_xy = []

        for pa, pb in zip(a.points2D, b.points2D):
            pid = int(pb.point3D_id)

            if pid not in output_ids:
                continue

            require(
                int(pa.point3D_id) == pid,
                f"Observation identity changed: {name}",
            )

            old_xy.append(pa.xy)
            new_xy.append(pb.xy)

        require(bool(old_xy), f"No retained observations: {name}")

        old_xy = np.asarray(old_xy)
        new_xy = np.asarray(new_xy)

        u, v = inverse_map(
            new_xy[:, 0], new_xy[:, 1], ca, cb
        )

        errors = np.linalg.norm(
            np.column_stack((u, v)) - old_xy,
            axis=1,
        )

        require(
            np.isfinite(errors).all(),
            f"Invalid observation mapping: {name}",
        )

        total_observations += len(errors)

        # Verify original image and mask fingerprints.

        source_image = ROOT / row["png_path"]
        source_mask = ROOT / row["mask_path"]

        require(
            sha256(source_image) == row["png_sha256"],
            f"Source photograph changed: {name}",
        )

        require(
            sha256(source_mask) == row["mask_sha256"],
            f"Source mask changed: {name}",
        )

        dense_image_path = WORKSPACE / "images" / name

        with Image.open(dense_image_path) as im:
            require(
                im.size == (cb.width, cb.height),
                f"Undistorted image size mismatch: {name}",
            )

            require(
                max(im.size) <= 1024,
                f"Unexpected image resolution: {name}",
            )

            dense_rgb = np.asarray(im.convert("RGB"))

        with Image.open(source_image) as im:
            require(
                im.size == (ca.width, ca.height),
                f"Source image grid mismatch: {name}",
            )

            source_rgb = np.asarray(im.convert("RGB"))

        with Image.open(source_mask) as im:
            original_mask = np.asarray(im.convert("L"))

        require(
            original_mask.shape == (ca.height, ca.width),
            f"Original mask grid mismatch: {name}",
        )

        require(
            set(np.unique(original_mask)) == {0, 255},
            f"Original mask not binary: {name}",
        )

        # COLMAP coordinates use pixel centers at (0.5, 0.5).
        # OpenCV arrays use integer pixel-center coordinates.

        gy, gx = np.indices(
            (cb.height, cb.width), dtype=np.float64
        )

        mx, my = inverse_map(
            gx + 0.5, gy + 0.5, ca, cb
        )

        mx -= 0.5
        my -= 0.5

        valid = (
            np.isfinite(mx)
            & np.isfinite(my)
            & (mx >= 0)
            & (my >= 0)
            & (mx <= ca.width - 1)
            & (my <= ca.height - 1)
        )

        require(valid.any(), f"No valid mapped pixels: {name}")

        mx = np.where(valid, mx, -10).astype(np.float32)
        my = np.where(valid, my, -10).astype(np.float32)

        # Independently warp the photograph for numerical comparison.

        warped_rgb = cv2.remap(
            source_rgb,
            mx, my,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        difference = np.abs(
            warped_rgb.astype(np.float32)
            - dense_rgb.astype(np.float32)
        )

        rgb_mae = float(difference[valid].mean())

        # Transform mask with nearest-neighbor sampling.

        transformed = cv2.remap(
            original_mask,
            mx, my,
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        transformed[~valid] = 0

        require(
            set(np.unique(transformed)) == {0, 255},
            f"Degenerate transformed mask: {name}",
        )

        # COLMAP convention: image name plus .png.
        # For an input ending in .png this yields .png.png.

        mask_output = masks / (name + ".png")

        mask_output.parent.mkdir(
            parents=True, exist_ok=True
        )

        Image.fromarray(transformed).save(mask_output)

        # Red overlay indicates excluded/background pixels.

        overlay = dense_rgb.copy()

        excluded = transformed == 0

        overlay[excluded] = (
            0.55 * overlay[excluded]
            + 0.45 * np.array([255, 0, 0])
        ).astype(np.uint8)

        preview = ImageOps.contain(
            Image.fromarray(overlay), (232, 226)
        )

        label = row["preview_id"]

        if row["mask_review_flags"]:
            label += " | FLAG"

        review_items.append((label, preview))

        results.append({
            "working_name": name,
            "preview_id": row["preview_id"],
            "ring": row["ring"],
            "original_camera_model": model_name(ca),
            "undistorted_camera_model": model_name(cb),
            "original_dimensions": [ca.width, ca.height],
            "undistorted_dimensions": [cb.width, cb.height],
            "camera_center_error": center_error,
            "rotation_matrix_error": rotation_error,
            "observation_checks": len(errors),
            "observation_error_p95_px": float(
                np.percentile(errors, 95)
            ),
            "observation_error_max_px": float(errors.max()),
            "independent_rgb_warp_mae": rgb_mae,
            "valid_mapping_percent": float(valid.mean() * 100),
            "original_foreground_percent": float(
                (original_mask == 255).mean() * 100
            ),
            "undistorted_foreground_percent": float(
                (transformed == 255).mean() * 100
            ),
            "mask_review_flags": row["mask_review_flags"],
            "mask_path": relative(mask_output),
            "mask_sha256": sha256(mask_output),
        })

        if n % 12 == 0 or n == 96:
            print(f"Verified and transformed: {n}/96", flush=True)

    make_review_sheets(review_items, reviews)

    # Reverify unchanged source and generated workspace.

    verify_source_model(config, pre)

    for name, digest in workspace_hashes.items():
        require(
            sha256(ROOT / name) == digest,
            f"Workspace file unexpectedly modified: {name}",
        )

    max_p95 = max(
        r["observation_error_p95_px"]
        for r in results
    )

    max_observation = max(
        r["observation_error_max_px"]
        for r in results
    )

    max_rgb_mae = max(
        r["independent_rgb_warp_mae"]
        for r in results
    )

    warnings = []

    # Engineering diagnostic thresholds, not accuracy standards.

    if max_p95 > 0.1 or max_observation > 1.0:
        warnings.append(
            "Observation mapping requires investigation"
        )

    if max_rgb_mae > 20:
        warnings.append(
            "Image warp discrepancy requires visual review"
        )

    if source_ids != output_ids:
        warnings.append(
            "Some sparse points omitted during undistortion"
        )

    status = "REVIEW_REQUIRED" if warnings else "PASS"

    save_json(audit / "image_diagnostics.json", results)

    summary = {
        "stage": "14.3",
        "status": status,
        "object": "Buddha-S01",
        "workspace": relative(WORKSPACE),
        "configuration_sha256": CONFIG_HASH,
        "source_model": config["primary_model"],
        "undistorted_images": len(results),
        "original_sparse_points": len(source_ids),
        "undistorted_sparse_points": len(output_ids),
        "original_observations": int(
            original.compute_num_observations()
        ),
        "undistorted_observations": int(
            undistorted.compute_num_observations()
        ),
        "observation_mapping_checks": total_observations,
        "max_xyz_discrepancy": max_xyz,
        "max_camera_center_discrepancy": max_center,
        "max_rotation_matrix_discrepancy": max_rotation,
        "max_observation_p95_px": max_p95,
        "max_observation_error_px": max_observation,
        "max_rgb_warp_mae": max_rgb_mae,
        "undistortion_runtime_seconds": execution["runtime_seconds"],
        "transformed_masks": len(results),
        "mask_root": relative(masks),
        "mask_review_sheets": len(list(reviews.glob("*.png"))),
        "mask_visual_approval": "PENDING",
        "original_model_unchanged": True,
        "workspace_unchanged": True,
        "stereo_configuration_modified": False,
        "source_workspace_sha256": workspace_hashes,
        "dense_reconstruction": "NOT_RUN",
        "warnings": warnings,
        "output_sha256": {
            relative(p): sha256(p)
            for p in sorted(audit.rglob("*"))
            if p.is_file()
        },
    }

    target = audit / "summary.json"
    save_json(target, summary)

    print(f"\n===== LEVEL 14.3 WORKSPACE AUDIT: {status} =====")
    print("Registered images:", len(results))
    print("Original points:", len(source_ids))
    print("Undistorted points:", len(output_ids))
    print("Observation mapping checks:", total_observations)
    print("Max XYZ discrepancy:", max_xyz)
    print("Max camera center discrepancy:", max_center)
    print("Max rotation matrix discrepancy:", max_rotation)
    print("Max observation P95 (px):", max_p95)
    print("Max observation error (px):", max_observation)
    print("Max RGB warp MAE:", max_rgb_mae)
    print("Transformed masks:", len(results))
    print("Mask review sheets:", summary["mask_review_sheets"])
    print("Mask visual approval: PENDING")
    print("Original model unchanged: PASS")
    print("Generated workspace unchanged: PASS")
    print("Warnings:", warnings)
    print("Audit:", relative(audit))
    print("Summary SHA256:", sha256(target))


if __name__ == "__main__":
    main()
