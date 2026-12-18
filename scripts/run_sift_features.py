"""Level 4 - Masked SIFT feature extraction."""

import csv
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "runs"
    / "pairing-inputs-20261218-161151-801359"
    / "input_manifest.csv"
)

EXPECTED_HASH = (
    "d14ed10555199daf32aea96e2eebf64a804"
    "aee3e05cd24506ee34c9a359b2204"
)

PARAMS = {
    "nfeatures": 0,
    "nOctaveLayers": 3,
    "contrastThreshold": 0.04,
    "edgeThreshold": 10,
    "sigma": 1.6,
}

MAX_FEATURES = 4096
WEAK_THRESHOLD = 100


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def extract_features(image, mask, sift):

    require(
        image.shape[:2] == mask.shape,
        "Image/mask dimension mismatch"
    )

    require(
        np.all((mask == 0) | (mask == 255)),
        "Mask is not binary"
    )

    require(
        np.any(mask == 255) and np.any(mask == 0),
        "Degenerate mask"
    )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    keypoints, descriptors = sift.detectAndCompute(
        gray, mask
    )

    detected = len(keypoints)

    h, w = mask.shape

    valid = []

    for i, kp in enumerate(keypoints):

        x, y = kp.pt

        ix = int(np.floor(x + 0.5))
        iy = int(np.floor(y + 0.5))

        if (
            0 <= x < w
            and 0 <= y < h
            and 0 <= ix < w
            and 0 <= iy < h
            and mask[iy, ix] == 255
        ):
            valid.append(i)

    eligible = len(valid)

    valid.sort(
        key=lambda i: (-keypoints[i].response, i)
    )

    keep = valid[:MAX_FEATURES]

    selected = [keypoints[i] for i in keep]

    xy = np.array(
        [kp.pt for kp in selected],
        dtype=np.float32
    ).reshape(-1, 2)

    if descriptors is None:

        require(
            detected == 0,
            "Missing descriptors"
        )

        descriptors = np.empty(
            (0, 128),
            dtype=np.float32
        )

    require(
        descriptors.shape == (detected, 128),
        "Descriptor count mismatch"
    )

    descriptors = descriptors[
        np.array(keep, dtype=np.int64)
    ].astype(np.float32)

    sizes = np.array(
        [kp.size for kp in selected],
        dtype=np.float32
    )

    padded = np.pad(mask, 1, constant_values=0)

    distance = cv2.distanceTransform(
        padded,
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE
    )[1:-1, 1:-1]

    ix = np.floor(xy[:, 0] + 0.5).astype(int)
    iy = np.floor(xy[:, 1] + 0.5).astype(int)

    boundary_distance = distance[iy, ix]

    boundary_risk = (
        boundary_distance <= 5.3 * sizes + 1
    )

    data = {
        "xy": xy,

        "descriptors": descriptors,

        "size": sizes,

        "angle": np.array(
            [kp.angle for kp in selected],
            dtype=np.float32
        ),

        "response": np.array(
            [kp.response for kp in selected],
            dtype=np.float32
        ),

        "octave": np.array(
            [kp.octave for kp in selected],
            dtype=np.int32
        ),

        "class_id": np.array(
            [kp.class_id for kp in selected],
            dtype=np.int32
        ),

        "boundary_distance_px": boundary_distance,

        "boundary_risk": boundary_risk,

        "image_size_wh": np.array(
            [w, h],
            dtype=np.int32
        ),
    }

    require(
        descriptors.shape == (len(xy), 128),
        "Invalid descriptor shape"
    )

    require(
        np.isfinite(descriptors).all()
        and np.isfinite(xy).all(),
        "Non-finite feature values"
    )

    require(
        np.all(mask[iy, ix] == 255),
        "Background keypoints detected"
    )

    return data, detected, eligible


def grid_coverage(xy, mask):

    h, w = mask.shape

    x_edges = np.linspace(
        0, w, 9, dtype=int
    )

    y_edges = np.linspace(
        0, h, 9, dtype=int
    )

    eligible = 0
    occupied = 0

    ix = np.floor(xy[:, 0] + 0.5).astype(int)
    iy = np.floor(xy[:, 1] + 0.5).astype(int)

    for r in range(8):
        for c in range(8):

            x1, x2 = x_edges[c:c + 2]
            y1, y2 = y_edges[r:r + 2]

            region = mask[y1:y2, x1:x2]

            if not np.any(region):
                continue

            eligible += 1

            inside = (
                (ix >= x1)
                & (ix < x2)
                & (iy >= y1)
                & (iy < y2)
            )

            if np.any(inside):
                occupied += 1

    return occupied / max(eligible, 1)


def save_overlay(image, mask, data, path):

    output = image.copy()

    output[mask == 0] //= 3

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        output,
        contours,
        -1,
        (255, 220, 0),
        2
    )

    for point, risk in zip(
        data["xy"],
        data["boundary_risk"]
    ):

        color = (
            (0, 130, 255)
            if risk
            else (0, 255, 0)
        )

        centre = tuple(
            np.rint(point).astype(int)
        )

        cv2.circle(
            output,
            centre,
            2,
            color,
            -1
        )

    factor = min(
        1.0,
        1100 / max(output.shape[:2])
    )

    if factor < 1:

        output = cv2.resize(
            output,
            None,
            fx=factor,
            fy=factor,
            interpolation=cv2.INTER_AREA
        )

    require(
        cv2.imwrite(str(path), output),
        "Overlay save failed"
    )


def main():

    start = time.perf_counter()

    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)

    require(
        sha256(INPUT) == EXPECTED_HASH,
        "Input manifest hash mismatch"
    )

    with INPUT.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    require(
        len(rows) == 96
        and len({r["image_id"] for r in rows}) == 96
        and len({r["preview_id"] for r in rows}) == 96,
        "Unexpected image identities"
    )

    require(
        Counter(r["ring"] for r in rows)
        == {"bottom": 35, "mid": 33, "top": 28},
        "Incorrect ring counts"
    )

    require(
        {r["session_id"] for r in rows}
        == {"Buddha-S01"},
        "Incorrect capture session"
    )

    print("Input manifest: PASS")

    sift = cv2.SIFT_create(**PARAMS)

    # Synthetic self-test.

    rng = np.random.default_rng(42)

    synthetic = rng.integers(
        0, 256,
        (480, 640, 3),
        dtype=np.uint8
    )

    test_mask = np.zeros(
        (480, 640),
        dtype=np.uint8
    )

    test_mask[80:400, 100:540] = 255

    test_data, _, _ = extract_features(
        synthetic,
        test_mask,
        sift
    )

    require(
        len(test_data["xy"]) > 0,
        "Synthetic self-test failed"
    )

    print("Synthetic SIFT test: PASS")

    run = ROOT / "runs" / datetime.now().strftime(
        "sift-features-%Y%m%d-%H%M%S-%f"
    )

    run.mkdir(parents=True, exist_ok=False)

    (run / "features").mkdir()
    (run / "overlays").mkdir()

    config = {
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "parameters": PARAMS,
        "max_features": MAX_FEATURES,
        "weak_threshold": WEAK_THRESHOLD,
        "input_manifest_sha256": EXPECTED_HASH,
        "input_manifest": INPUT.relative_to(ROOT).as_posix(),
        "script_sha256": sha256(Path(__file__)),
        "coordinates": "Working PNG, zero-based x/y",
        "boundary_policy": "Diagnostic only",
        "mask_review": "PENDING",
    }

    (run / "parameters.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

    results = []

    print("\nExtracting features...")

    for index, row in enumerate(rows, 1):

        view = row["preview_id"]

        record = {
            "image_id": row["image_id"],
            "preview_id": view,
            "ring": row["ring"],
            "status": "FAILED",
            "error": "",
            "detected": "",
            "eligible": "",
            "retained": "",
            "weak": "",
            "boundary_risk_count": "",
            "grid_coverage": "",
            "seconds": "",
            "feature_file": "",
            "feature_sha256": "",
            "mask_review_flags": row["review_flags"],
        }

        try:

            image_path = (
                ROOT / row["png_path"]
            ).resolve()

            mask_path = (
                ROOT / row["mask_path"]
            ).resolve()

            require(
                image_path.is_relative_to(ROOT)
                and mask_path.is_relative_to(ROOT),
                "Unsafe input path"
            )

            require(
                sha256(image_path) == row["sha256"],
                "Image hash mismatch"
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
                "Image or mask decode failure"
            )

            expected = (
                int(row["height"]),
                int(row["width"])
            )

            require(
                image.shape[:2] == mask.shape == expected,
                "Incorrect dimensions"
            )

            t = time.perf_counter()

            data, detected, eligible = extract_features(
                image, mask, sift
            )

            elapsed = time.perf_counter() - t

            retained = len(data["xy"])

            risk = int(data["boundary_risk"].sum())

            coverage = grid_coverage(
                data["xy"], mask
            )

            feature_path = (
                run / "features" / f"{view}.npz"
            )

            np.savez_compressed(
                feature_path, **data
            )

            with np.load(
                feature_path,
                allow_pickle=False
            ) as saved:

                for key, value in data.items():

                    require(
                        np.array_equal(saved[key], value),
                        f"Saved feature mismatch: {key}"
                    )

            save_overlay(
                image,
                mask,
                data,
                run / "overlays" / f"{view}.jpg"
            )

            record.update({
                "status": "PASS",
                "detected": detected,
                "eligible": eligible,
                "retained": retained,
                "weak": retained < WEAK_THRESHOLD,
                "boundary_risk_count": risk,
                "grid_coverage": coverage,
                "seconds": elapsed,
                "feature_file": feature_path.relative_to(
                    run
                ).as_posix(),
                "feature_sha256": sha256(feature_path),
            })

        except Exception as exc:

            record["error"] = str(exc)

            print(f"FAILED {view}: {exc}")

        results.append(record)

        if index % 12 == 0:

            print(f"Processed {index}/96")

    manifest = run / "feature_manifest.csv"

    with manifest.open(
        "x",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0])
        )

        writer.writeheader()
        writer.writerows(results)

    good = [
        r for r in results
        if r["status"] == "PASS"
    ]

    counts = [
        r["retained"] for r in good
    ]

    total = sum(counts)

    risk = sum(
        r["boundary_risk_count"] for r in good
    )

    summary = {

        "status": "PASS" if len(good) == 96 else "FAIL",

        "images_expected": 96,

        "images_passed": len(good),

        "images_failed": 96 - len(good),

        "failed_views": [
            r["preview_id"] for r in results
            if r["status"] != "PASS"
        ],

        "total_keypoints": total,

        "keypoints_min_median_max": [
            min(counts),
            float(np.median(counts)),
            max(counts)
        ] if counts else [],

        "weak_views": [
            r["preview_id"] for r in good
            if r["weak"]
        ],

        "zero_feature_views": [
            r["preview_id"] for r in good
            if r["retained"] == 0
        ],

        "median_grid_coverage": float(
            np.median([
                r["grid_coverage"] for r in good
            ])
        ) if good else None,

        "boundary_risk_percent": round(
            100 * risk / total, 2
        ) if total else None,

        "extraction_seconds": round(
            sum(r["seconds"] for r in good), 3
        ),

        "elapsed_seconds": round(
            time.perf_counter() - start, 3
        ),

        "automatic_exclusions": 0,

        "mask_review": "PENDING",

        "geometric_verification": "NOT_RUN",

        "feature_manifest_sha256": sha256(manifest),

        "parameters_sha256": sha256(
            run / "parameters.json"
        ),
    }

    (run / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n===== LEVEL 4 MASKED SIFT =====")

    print(json.dumps(summary, indent=2))

    print("\nRun:", run.relative_to(ROOT))

    if summary["status"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
