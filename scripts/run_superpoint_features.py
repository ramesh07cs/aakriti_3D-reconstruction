
"""Level 5 - Masked SuperPoint feature extraction."""

import argparse
import csv
import hashlib
import json
import time

from collections import Counter
from datetime import datetime
from importlib.metadata import distribution
from pathlib import Path

import cv2
import numpy as np
import torch

from lightglue import SuperPoint


ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "runs"
    / "pairing-inputs-20261218-161151-801359"
    / "input_manifest.csv"
)

INPUT_HASH = (
    "d14ed10555199daf32aea96e2eebf64a804"
    "aee3e05cd24506ee34c9a359b2204"
)

LIGHTGLUE_REVISION = (
    "5a650c444718caffc2669dc0094cde908f42dd73"
)

WEIGHTS_HASH = (
    "52b6708629640ca883673b5d5c097c4ddad"
    "37d8048b33f09c8ca0d69db12c40e"
)

MAX_FEATURES = 4096
WEAK_THRESHOLD = 100
BOUNDARY_THRESHOLD = 32

PILOT_IDS = {
    "BOTTOM-018",
    "MID-017",
    "TOP-015",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def safe_path(relative_path):
    path = (ROOT / relative_path).resolve()

    require(
        path.is_relative_to(ROOT),
        f"Unsafe path: {path}"
    )

    require(
        path.is_file(),
        f"Missing file: {path}"
    )

    return path


def relative(path):
    return path.relative_to(ROOT).as_posix()


def write_json(path, data):
    path.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def load_inputs():

    require(
        sha256(INPUT) == INPUT_HASH,
        "Pinned input manifest changed"
    )

    with INPUT.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    require(
        len(rows) == 96,
        "Expected 96 images"
    )

    require(
        len({r["preview_id"] for r in rows}) == 96,
        "Duplicate preview IDs"
    )

    require(
        Counter(r["ring"] for r in rows)
        == {"bottom": 35, "mid": 33, "top": 28},
        "Unexpected ring distribution"
    )

    return rows


def load_image_and_mask(row):

    image_path = safe_path(row["png_path"])
    mask_path = safe_path(row["mask_path"])

    require(
        sha256(image_path) == row["sha256"],
        "Working image hash mismatch"
    )

    require(
        sha256(mask_path) == row["mask_sha256"],
        "Mask hash mismatch"
    )

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR
    )

    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_UNCHANGED
    )

    require(
        image is not None and mask is not None,
        "Image or mask decoding failed"
    )

    expected_shape = (
        int(row["height"]),
        int(row["width"])
    )

    require(
        image.shape[:2] == mask.shape
        == expected_shape,
        "Image/mask coordinate mismatch"
    )

    require(
        np.all((mask == 0) | (mask == 255)),
        "Mask is not binary"
    )

    require(
        np.any(mask == 0)
        and np.any(mask == 255),
        "Degenerate mask"
    )

    return image, mask


def initialize_model():

    require(
        torch.cuda.is_available(),
        "CUDA unavailable"
    )

    metadata = json.loads(
        distribution("lightglue").read_text(
            "direct_url.json"
        ) or "{}"
    )

    revision = metadata.get(
        "vcs_info", {}
    ).get("commit_id")

    require(
        revision == LIGHTGLUE_REVISION,
        "Unexpected LightGlue revision"
    )

    weights = (
        Path(torch.hub.get_dir())
        / "checkpoints"
        / "superpoint_v1.pth"
    )

    require(
        weights.is_file(),
        "Missing pretrained weights"
    )

    require(
        sha256(weights) == WEIGHTS_HASH,
        "SuperPoint weights hash mismatch"
    )

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)

    model = SuperPoint(
        max_num_keypoints=None,
        detection_threshold=0.0005,
        nms_radius=4,
        remove_borders=4,
    ).eval().to("cuda:0")

    return model


def extract_features(image, mask, model):

    h, w = mask.shape

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    tensor = (
        torch.from_numpy(gray)
        .float()
        .div(255.0)
        .unsqueeze(0)
        .to("cuda:0")
    )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    with torch.inference_mode():
        features = model.extract(
            tensor,
            resize=None
        )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    peak_mib = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    keypoints = features["keypoints"]
    descriptors = features["descriptors"]
    scores = features["keypoint_scores"]

    n = keypoints.shape[1]

    require(
        keypoints.shape == (1, n, 2),
        "Invalid keypoint shape"
    )

    require(
        descriptors.shape == (1, n, 256),
        "Invalid descriptor shape"
    )

    require(
        scores.shape == (1, n),
        "Invalid score shape"
    )

    require(
        features["image_size"][0].cpu().tolist()
        == [w, h],
        "Unexpected coordinate transformation"
    )

    xy = keypoints[0].cpu().numpy().astype(
        np.float32
    )

    desc = descriptors[0].cpu().numpy().astype(
        np.float32
    )

    score = scores[0].cpu().numpy().astype(
        np.float32
    )

    require(
        np.isfinite(xy).all()
        and np.isfinite(desc).all()
        and np.isfinite(score).all(),
        "Non-finite feature values"
    )

    require(
        np.all((score >= 0) & (score <= 1)),
        "Invalid detection scores"
    )

    require(
        np.allclose(
            np.linalg.norm(desc, axis=1),
            1.0,
            atol=1e-3
        ),
        "Descriptor normalization failed"
    )

    ix = np.floor(
        xy[:, 0] + 0.5
    ).astype(np.int64)

    iy = np.floor(
        xy[:, 1] + 0.5
    ).astype(np.int64)

    require(
        np.all(
            (xy[:, 0] >= 0)
            & (xy[:, 0] < w)
            & (xy[:, 1] >= 0)
            & (xy[:, 1] < h)
            & (ix >= 0)
            & (ix < w)
            & (iy >= 0)
            & (iy < h)
        ),
        "Keypoint outside working image"
    )

    # Filter foreground before applying feature cap.
    eligible = np.flatnonzero(
        mask[iy, ix] == 255
    )

    # Stable descending score order.
    order = np.argsort(
        -score[eligible],
        kind="stable"
    )

    keep = eligible[
        order[:MAX_FEATURES]
    ]

    xy = xy[keep]
    desc = desc[keep]
    score = score[keep]

    ix = ix[keep]
    iy = iy[keep]

    # Include image borders in boundary diagnostics.
    padded = np.pad(
        mask,
        1,
        constant_values=0
    )

    distance = cv2.distanceTransform(
        padded,
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE
    )[1:-1, 1:-1]

    boundary_distance = distance[
        iy, ix
    ].astype(np.float32)

    boundary_risk = (
        boundary_distance <= BOUNDARY_THRESHOLD
    )

    data = {
        "xy": xy,
        "descriptors": desc,
        "keypoint_scores": score,
        "boundary_distance_px": boundary_distance,
        "boundary_risk": boundary_risk,
        "image_size_wh": np.array(
            [w, h],
            dtype=np.int32
        ),
    }

    diagnostics = {
        "detected": int(n),
        "foreground": int(len(eligible)),
        "retained": int(len(keep)),
        "background_removed": int(
            n - len(eligible)
        ),
        "cap_removed": int(
            len(eligible) - len(keep)
        ),
        "extraction_seconds": elapsed,
        "peak_gpu_mib": peak_mib,
    }

    return data, diagnostics


def grid_coverage(xy, mask):

    h, w = mask.shape

    x_edges = np.linspace(
        0, w, 9, dtype=int
    )

    y_edges = np.linspace(
        0, h, 9, dtype=int
    )

    foreground_cells = 0
    occupied_cells = 0

    for r in range(8):
        for c in range(8):

            x0, x1 = x_edges[c:c + 2]
            y0, y1 = y_edges[r:r + 2]

            region = mask[y0:y1, x0:x1]

            if not np.any(region == 255):
                continue

            foreground_cells += 1

            occupied = np.any(
                (xy[:, 0] >= x0)
                & (xy[:, 0] < x1)
                & (xy[:, 1] >= y0)
                & (xy[:, 1] < y1)
            )

            occupied_cells += int(occupied)

    return (
        occupied_cells / foreground_cells
        if foreground_cells else 0.0
    )


def make_overlay(image, mask, data):

    overlay = image.copy()

    # Dim background for clearer visual review.
    overlay[mask == 0] = (
        overlay[mask == 0] * 0.25
    ).astype(np.uint8)

    for xy, risk in zip(
        data["xy"],
        data["boundary_risk"]
    ):

        x, y = np.floor(
            xy + 0.5
        ).astype(int)

        # BGR: orange = boundary risk.
        color = (
            (0, 165, 255)
            if risk
            else (0, 255, 0)
        )

        cv2.circle(
            overlay,
            (int(x), int(y)),
            2,
            color,
            -1,
            cv2.LINE_AA
        )

    return overlay


def verify_saved_features(path, original, mask):

    with np.load(
        path,
        allow_pickle=False
    ) as saved:

        require(
            set(saved.files) == set(original),
            "Saved NPZ schema mismatch"
        )

        for key, value in original.items():

            require(
                saved[key].dtype == value.dtype
                and np.array_equal(
                    saved[key], value
                ),
                f"Saved array mismatch: {key}"
            )

        xy = saved["xy"]
        desc = saved["descriptors"]
        scores = saved["keypoint_scores"]

        n = len(xy)

        require(
            xy.shape == (n, 2)
            and desc.shape == (n, 256)
            and scores.shape == (n,),
            "Saved tensor alignment failed"
        )

        require(
            n <= MAX_FEATURES,
            "Feature cap exceeded"
        )

        ix = np.floor(
            xy[:, 0] + 0.5
        ).astype(int)

        iy = np.floor(
            xy[:, 1] + 0.5
        ).astype(int)

        require(
            np.all(mask[iy, ix] == 255),
            "Saved background keypoints"
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["pilot", "full"],
        required=True
    )

    args = parser.parse_args()

    started = time.perf_counter()

    rows = load_inputs()

    if args.mode == "pilot":

        rows = [
            r for r in rows
            if r["preview_id"] in PILOT_IDS
        ]

        require(
            len(rows) == 3,
            "Pilot selection failed"
        )

    rows.sort(
        key=lambda r: r["preview_id"]
    )

    model = initialize_model()

    prefix = (
        "superpoint-pilot"
        if args.mode == "pilot"
        else "superpoint-features"
    )

    run = (
        ROOT / "runs"
        / (
            prefix + "-"
            + datetime.now().strftime(
                "%Y%m%d-%H%M%S-%f"
            )
        )
    )

    run.mkdir(
        parents=True,
        exist_ok=False
    )

    (run / "features").mkdir()
    (run / "overlays").mkdir()

    parameters = {
        "mode": args.mode,
        "model": "SuperPoint",
        "model_configuration": vars(model.conf),
        "weights_sha256": WEIGHTS_HASH,
        "lightglue_revision": LIGHTGLUE_REVISION,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "device": torch.cuda.get_device_name(0),
        "input_manifest": relative(INPUT),
        "input_manifest_sha256": INPUT_HASH,
        "script_sha256": sha256(
            Path(__file__).resolve()
        ),
        "max_features": MAX_FEATURES,
        "weak_threshold": WEAK_THRESHOLD,
        "boundary_threshold_px": BOUNDARY_THRESHOLD,
        "boundary_policy": "Diagnostic only",
        "grid": [8, 8],
        "resize": None,
        "seed": 42,
        "cudnn_deterministic": True,
        "tf32": False,
        "coordinates": "Working PNG, zero-based x/y",
        "descriptor_dimension": 256,
        "descriptor_dtype": "float32",
        "mask_review": "PENDING",
    }

    write_json(
        run / "parameters.json",
        parameters
    )

    records = []
    failures = []

    print("===== SUPERPOINT EXTRACTION =====")
    print("Mode:", args.mode)
    print("Images:", len(rows))
    print("GPU:", parameters["device"])
    print("Run:", relative(run))

    for index, row in enumerate(rows, 1):

        preview_id = row["preview_id"]

        try:

            image, mask = load_image_and_mask(
                row
            )

            data, metrics = extract_features(
                image,
                mask,
                model
            )

            npz_path = (
                run / "features"
                / f"{preview_id}.npz"
            )

            np.savez_compressed(
                npz_path,
                **data
            )

            verify_saved_features(
                npz_path,
                data,
                mask
            )

            overlay = make_overlay(
                image,
                mask,
                data
            )

            overlay_path = (
                run / "overlays"
                / f"{preview_id}.jpg"
            )

            require(
                cv2.imwrite(
                    str(overlay_path),
                    overlay,
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        90
                    ]
                ),
                "Overlay writing failed"
            )

            decoded = cv2.imread(
                str(overlay_path)
            )

            require(
                decoded is not None
                and decoded.shape == image.shape,
                "Overlay decoding failed"
            )

            n = metrics["retained"]

            coverage = grid_coverage(
                data["xy"],
                mask
            )

            risk_count = int(
                data["boundary_risk"].sum()
            )

            record = {
                **row,
                **metrics,
                "grid_coverage": coverage,
                "boundary_risk_count": risk_count,
                "boundary_risk_ratio": (
                    risk_count / n if n else 0.0
                ),
                "mean_detection_score": (
                    float(
                        data["keypoint_scores"].mean()
                    ) if n else None
                ),
                "median_detection_score": (
                    float(
                        np.median(
                            data["keypoint_scores"]
                        )
                    ) if n else None
                ),
                "weak_features": n < WEAK_THRESHOLD,
                "feature_path": relative(npz_path),
                "feature_sha256": sha256(npz_path),
                "overlay_path": relative(overlay_path),
                "overlay_sha256": sha256(overlay_path),
                "status": "PASS",
            }

            records.append(record)

            print(
                f"[{index}/{len(rows)}] "
                f"{preview_id} | "
                f"detected={metrics['detected']} | "
                f"foreground={metrics['foreground']} | "
                f"retained={n} | "
                f"coverage={coverage:.2%} | "
                f"GPU={metrics['peak_gpu_mib']:.1f} MiB"
            )

        except Exception as exc:

            failures.append({
                "preview_id": preview_id,
                "error": repr(exc),
            })

            print(
                f"FAILED {preview_id}: {exc}"
            )

    manifest = run / "feature_manifest.csv"

    if records:

        with manifest.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(records[0])
            )

            writer.writeheader()
            writer.writerows(records)

    counts = [
        r["retained"]
        for r in records
    ]

    total = sum(counts)

    risk_total = sum(
        r["boundary_risk_count"]
        for r in records
    )

    summary = {
        "status": (
            "PASS"
            if not failures
            and len(records) == len(rows)
            else "FAIL"
        ),
        "mode": args.mode,
        "run": relative(run),
        "expected_images": len(rows),
        "passed_images": len(records),
        "failed_images": len(failures),
        "total_detected": sum(
            r["detected"] for r in records
        ),
        "total_foreground": sum(
            r["foreground"] for r in records
        ),
        "total_keypoints": total,
        "keypoints_min": min(counts) if counts else None,
        "keypoints_median": (
            float(np.median(counts))
            if counts else None
        ),
        "keypoints_max": max(counts) if counts else None,
        "weak_feature_images": sum(
            r["weak_features"] for r in records
        ),
        "zero_feature_images": counts.count(0),
        "median_grid_coverage": (
            float(np.median([
                r["grid_coverage"]
                for r in records
            ])) if records else None
        ),
        "boundary_risk_count": risk_total,
        "boundary_risk_percent": (
            100 * risk_total / total
            if total else None
        ),
        "extraction_seconds": sum(
            r["extraction_seconds"]
            for r in records
        ),
        "peak_gpu_mib": max(
            (
                r["peak_gpu_mib"]
                for r in records
            ),
            default=0.0
        ),
        "elapsed_seconds": (
            time.perf_counter() - started
        ),
        "automatic_exclusions": 0,
        "mask_review": "PENDING",
        "overlay_visual_review": "PENDING",
        "geometric_verification": "NOT_RUN",
        "feature_manifest_sha256": (
            sha256(manifest)
            if manifest.exists() else None
        ),
        "parameters_sha256": sha256(
            run / "parameters.json"
        ),
        "failures": failures,
    }

    write_json(
        run / "summary.json",
        summary
    )

    print("\n===== SUPERPOINT SUMMARY =====")
    print(json.dumps(summary, indent=2))

    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
