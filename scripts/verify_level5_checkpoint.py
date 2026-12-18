
"""Independent Level 5 SuperPoint output audit."""

import csv
import hashlib
import json
from pathlib import Path
from collections import Counter

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

RUN = ROOT / "runs/superpoint-features-20261218-173738-896445"

PILOT = ROOT / "runs/superpoint-pilot-20261218-173521-788846"

INPUT = ROOT / (
    "runs/pairing-inputs-20261218-161151-801359/"
    "input_manifest.csv"
)

SIFT = ROOT / "runs/sift-features-20261218-170559-065929"

INPUT_HASH = (
    "d14ed10555199daf32aea96e2eebf64a804"
    "aee3e05cd24506ee34c9a359b2204"
)

MANIFEST_HASH = (
    "6b16a04324d67989adda75c18008157daa"
    "c0167125b0da0f64e73d056a6db037"
)

PARAMETERS_HASH = (
    "5ab9e99e18a1073047190c9cc2feee04f"
    "8417579381d8eec1af14e29db1d0533"
)

SIFT_MANIFEST_HASH = (
    "ca579d365fdcf5bcfc4f421bd42fe2d132"
    "f29124e4eefdc5e4b5604c8d4099f5"
)

PILOT_MANIFEST_HASH = (
    "0be2b283b15bd44df6e866b400d6e8236"
    "8122316ec6dfe088226d16dc196f909"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def read_csv(path):
    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def safe_file(value, expected_hash, parent=ROOT):
    path = (ROOT / value).resolve()

    require(
        path.is_relative_to(parent.resolve()),
        f"Unexpected path: {path}"
    )

    require(
        path.is_file(),
        f"Missing file: {path}"
    )

    require(
        digest(path) == expected_hash,
        f"Hash mismatch: {path}"
    )

    return path


def independent_coverage(xy, mask):

    h, w = mask.shape

    x_edges = np.linspace(0, w, 9, dtype=int)
    y_edges = np.linspace(0, h, 9, dtype=int)

    foreground = set()

    for r in range(8):
        for c in range(8):
            region = mask[
                y_edges[r]:y_edges[r + 1],
                x_edges[c]:x_edges[c + 1]
            ]

            if np.any(region == 255):
                foreground.add((r, c))

    columns = np.searchsorted(
        x_edges[1:], xy[:, 0], side="right"
    )

    rows = np.searchsorted(
        y_edges[1:], xy[:, 1], side="right"
    )

    occupied = set(zip(rows.tolist(), columns.tolist()))

    return len(occupied & foreground) / len(foreground)


def main():

    print("===== LEVEL 5 INDEPENDENT AUDIT =====")

    require(
        digest(INPUT) == INPUT_HASH,
        "Input manifest mismatch"
    )

    require(
        digest(RUN / "feature_manifest.csv")
        == MANIFEST_HASH,
        "Feature manifest mismatch"
    )

    require(
        digest(RUN / "parameters.json")
        == PARAMETERS_HASH,
        "Parameters mismatch"
    )

    require(
        digest(SIFT / "feature_manifest.csv")
        == SIFT_MANIFEST_HASH,
        "SIFT manifest changed"
    )

    require(
        digest(PILOT / "feature_manifest.csv")
        == PILOT_MANIFEST_HASH,
        "Pilot manifest mismatch"
    )

    params = read_json(RUN / "parameters.json")
    summary = read_json(RUN / "summary.json")

    # Independently verify Level 4 input provenance.
    sift_parameters_path = SIFT / "parameters.json"

    require(
        digest(sift_parameters_path)
        == "10e6543f6c4aced713190177992740ff9f6dc68b06185bc48256fc15042a8ad1",
        "SIFT parameters changed"
    )

    sift_params = read_json(sift_parameters_path)

    require(
        sift_params["input_manifest_sha256"] == INPUT_HASH
        and (ROOT / sift_params["input_manifest"]).resolve()
        == INPUT.resolve(),
        "SIFT and SuperPoint input provenance differs"
    )


    require(
        params["mode"] == "full"
        and params["model"] == "SuperPoint"
        and params["max_features"] == 4096
        and params["descriptor_dimension"] == 256
        and params["resize"] is None
        and params["input_manifest_sha256"] == INPUT_HASH,
        "Unexpected extraction configuration"
    )

    require(
        params["lightglue_revision"]
        == "5a650c444718caffc2669dc0094cde908f42dd73",
        "LightGlue revision mismatch"
    )

    require(
        params["weights_sha256"]
        == (
            "52b6708629640ca883673b5d5c097c4ddad"
            "37d8048b33f09c8ca0d69db12c40e"
        ),
        "Model weight identity mismatch"
    )

    require(
        digest(ROOT / "scripts/run_superpoint_features.py")
        == params["script_sha256"],
        "Extractor source changed"
    )

    source = read_csv(INPUT)
    features = read_csv(RUN / "feature_manifest.csv")
    sift_rows = read_csv(SIFT / "feature_manifest.csv")
    pilot_rows = read_csv(PILOT / "feature_manifest.csv")

    inputs = {r["preview_id"]: r for r in source}
    outputs = {r["preview_id"]: r for r in features}
    sift = {r["preview_id"]: r for r in sift_rows}
    pilot = {r["preview_id"]: r for r in pilot_rows}

    require(
        len(source) == len(features) == len(sift_rows)
        == len(inputs) == len(outputs) == len(sift) == 96,
        "Missing or duplicate image records"
    )

    require(
        set(inputs) == set(outputs) == set(sift),
        "Branch image IDs differ"
    )

    require(
        Counter(r["ring"] for r in source)
        == {"bottom": 35, "mid": 33, "top": 28},
        "Ring distribution mismatch"
    )

    counts = []
    coverages = []
    risks = []
    detected_total = 0
    foreground_total = 0
    pilot_exact = []
    pilot_differences = []
    comparisons = []

    expected_arrays = {
        "xy",
        "descriptors",
        "keypoint_scores",
        "boundary_distance_px",
        "boundary_risk",
        "image_size_wh"
    }

    for index, image_id in enumerate(sorted(inputs), 1):

        original = inputs[image_id]
        record = outputs[image_id]
        classical = sift[image_id]

        require(
            record["status"] == "PASS",
            f"{image_id}: extraction failed"
        )

        # Verify identical source provenance.
        for key in (
            "png_path", "mask_path",
            "sha256", "mask_sha256",
            "width", "height", "ring"
        ):
            require(
                record[key] == original[key],
                f"{image_id}: source mismatch {key}"
            )

        require(
            classical["image_id"] == original["image_id"]
            and classical["preview_id"] == original["preview_id"]
            and classical["ring"] == original["ring"]
            and classical["status"] == "PASS",
            f"{image_id}: SIFT identity mismatch"
        )

        image_path = safe_file(
            original["png_path"],
            original["sha256"]
        )

        mask_path = safe_file(
            original["mask_path"],
            original["mask_sha256"]
        )

        image = cv2.imread(str(image_path))
        mask = cv2.imread(
            str(mask_path), cv2.IMREAD_UNCHANGED
        )

        h = int(original["height"])
        w = int(original["width"])

        require(
            image is not None
            and mask is not None
            and image.shape[:2] == mask.shape == (h, w),
            f"{image_id}: invalid image/mask grid"
        )

        require(
            mask.dtype == np.uint8
            and np.all((mask == 0) | (mask == 255))
            and np.any(mask == 0)
            and np.any(mask == 255),
            f"{image_id}: invalid binary mask"
        )

        archive = safe_file(
            record["feature_path"],
            record["feature_sha256"],
            RUN / "features"
        )

        overlay_path = safe_file(
            record["overlay_path"],
            record["overlay_sha256"],
            RUN / "overlays"
        )

        overlay = cv2.imread(str(overlay_path))

        require(
            overlay is not None
            and overlay.shape == image.shape,
            f"{image_id}: invalid overlay"
        )

        with np.load(archive, allow_pickle=False) as f:

            require(
                set(f.files) == expected_arrays,
                f"{image_id}: NPZ schema mismatch"
            )

            xy = f["xy"]
            desc = f["descriptors"]
            scores = f["keypoint_scores"]
            distances = f["boundary_distance_px"]
            risk = f["boundary_risk"]
            size = f["image_size_wh"]

            n = len(xy)

            require(
                0 < n <= 4096
                and xy.shape == (n, 2)
                and desc.shape == (n, 256)
                and scores.shape == (n,)
                and distances.shape == (n,)
                and risk.shape == (n,),
                f"{image_id}: invalid array dimensions"
            )

            require(
                all(
                    a.dtype == np.float32
                    for a in (xy, desc, scores, distances)
                )
                and risk.dtype == np.bool_
                and size.dtype == np.int32,
                f"{image_id}: invalid array dtype"
            )

            require(
                all(
                    np.isfinite(a).all()
                    for a in (xy, desc, scores, distances)
                ),
                f"{image_id}: non-finite values"
            )

            require(
                size.shape == (2,)
                and size.tolist() == [w, h],
                f"{image_id}: incorrect image size"
            )

            require(
                np.all((scores >= 0) & (scores <= 1))
                and np.all(scores[:-1] >= scores[1:]),
                f"{image_id}: invalid score ordering"
            )

            require(
                np.allclose(
                    np.linalg.norm(desc, axis=1),
                    1.0, atol=1e-3
                ),
                f"{image_id}: descriptor norm mismatch"
            )

            ix = np.floor(xy[:, 0] + 0.5).astype(int)
            iy = np.floor(xy[:, 1] + 0.5).astype(int)

            require(
                np.all(
                    (xy[:, 0] >= 0) & (xy[:, 0] < w)
                    & (xy[:, 1] >= 0) & (xy[:, 1] < h)
                    & (ix >= 0) & (ix < w)
                    & (iy >= 0) & (iy < h)
                ),
                f"{image_id}: out-of-bounds coordinates"
            )

            require(
                np.all(mask[iy, ix] == 255),
                f"{image_id}: background keypoints"
            )

            require(
                len(np.unique(xy, axis=0)) == n,
                f"{image_id}: duplicate coordinates"
            )

            padded = np.pad(mask, 1, constant_values=0)

            distance_map = cv2.distanceTransform(
                padded,
                cv2.DIST_L2,
                cv2.DIST_MASK_PRECISE
            )[1:-1, 1:-1]

            expected_distance = distance_map[iy, ix]

            require(
                np.allclose(
                    distances, expected_distance,
                    atol=1e-4
                ),
                f"{image_id}: boundary distance mismatch"
            )

            require(
                np.array_equal(risk, expected_distance <= 32),
                f"{image_id}: boundary flag mismatch"
            )

            coverage = independent_coverage(xy, mask)
            risk_count = int(risk.sum())

            detected = int(record["detected"])
            foreground = int(record["foreground"])

            require(
                detected >= foreground >= n
                and n == min(foreground, 4096)
                and n == int(record["retained"])
                and detected - foreground
                == int(record["background_removed"])
                and foreground - n
                == int(record["cap_removed"]),
                f"{image_id}: inconsistent feature counts"
            )

            require(
                np.isclose(
                    coverage,
                    float(record["grid_coverage"])
                )
                and risk_count
                == int(record["boundary_risk_count"]),
                f"{image_id}: diagnostic mismatch"
            )

            # Check pilot/full numerical repeatability.
            if image_id in pilot:

                p = pilot[image_id]

                pilot_path = safe_file(
                    p["feature_path"],
                    p["feature_sha256"],
                    PILOT / "features"
                )

                with np.load(
                    pilot_path, allow_pickle=False
                ) as pf:

                    differences = [
                        key for key in expected_arrays
                        if not np.array_equal(f[key], pf[key])
                    ]

                    if differences:
                        pilot_differences.append({
                            "image": image_id,
                            "arrays": sorted(differences)
                        })
                    else:
                        pilot_exact.append(image_id)

            counts.append(n)
            coverages.append(coverage)
            risks.append(risk_count)

            detected_total += detected
            foreground_total += foreground

        # Recheck saved SIFT archive identity and dimensions.
        sift_path = safe_file(
            (SIFT / classical["feature_file"])
            .relative_to(ROOT).as_posix(),
            classical["feature_sha256"],
            SIFT / "features"
        )

        with np.load(sift_path, allow_pickle=False) as sf:

            sift_n = len(sf["xy"])

            require(
                sift_n == int(classical["retained"])
                and 0 < sift_n <= 4096,
                f"{image_id}: SIFT retained count mismatch"
            )


            require(
                sf["descriptors"].shape == (sift_n, 128),
                f"{image_id}: SIFT descriptor mismatch"
            )

        comparisons.append({
            "preview_id": image_id,
            "ring": original["ring"],
            "sift_keypoints": sift_n,
            "superpoint_keypoints": n,
            "difference": n - sift_n,
            "superpoint_grid_coverage": coverage
        })

        if index % 12 == 0:
            print(f"Audited {index}/96")

    require(
        len(list((RUN / "features").glob("*.npz"))) == 96
        and len(list((RUN / "overlays").glob("*.jpg"))) == 96,
        "Unexpected output file count"
    )

    total = sum(counts)

    require(
        summary["status"] == "PASS"
        and summary["mode"] == "full"
        and summary["passed_images"] == 96
        and summary["failed_images"] == 0
        and summary["automatic_exclusions"] == 0
        and summary["total_detected"] == detected_total
        and summary["total_foreground"] == foreground_total
        and summary["total_keypoints"] == total
        and summary["keypoints_min"] == min(counts)
        and summary["keypoints_max"] == max(counts)
        and np.isclose(
            summary["keypoints_median"],
            np.median(counts)
        )
        and np.isclose(
            summary["median_grid_coverage"],
            np.median(coverages)
        )
        and summary["boundary_risk_count"] == sum(risks)
        and np.isclose(
            summary["boundary_risk_percent"],
            100 * sum(risks) / total
        )
        and summary["weak_feature_images"]
        == sum(n < 100 for n in counts)
        and summary["zero_feature_images"] == counts.count(0),
        "Summary aggregate mismatch"
    )

    sift_total = sum(
        r["sift_keypoints"] for r in comparisons
    )

    require(
        sift_total == 371946,
        "SIFT total differs from Level 4 checkpoint"
    )

    require(
        set(pilot) == {"BOTTOM-018", "MID-017", "TOP-015"}
        and len(pilot_rows) == 3,
        "Unexpected pilot IDs"
    )

    # Write derived reports without changing extraction data.
    comparison_path = RUN / "sift_comparison.csv"

    with comparison_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(comparisons[0])
        )
        writer.writeheader()
        writer.writerows(comparisons)

    report = {
        "technical_integrity": "PASS",
        "run": RUN.relative_to(ROOT).as_posix(),
        "images_audited": len(counts),
        "feature_archives_audited": len(counts),
        "decodable_overlays": len(counts),
        "sift_archives_rechecked": len(counts),
        "sift_total": sift_total,
        "superpoint_total": total,
        "superpoint_min": min(counts),
        "superpoint_median": float(np.median(counts)),
        "superpoint_max": max(counts),
        "median_grid_coverage": float(np.median(coverages)),
        "boundary_risk_percent": 100 * sum(risks) / total,
        "pilot_exact_array_matches": len(pilot_exact),
        "pilot_exact_images": pilot_exact,
        "pilot_array_differences": pilot_differences,
        "input_manifest_sha256": INPUT_HASH,
        "feature_manifest_sha256": MANIFEST_HASH,
        "parameters_sha256": PARAMETERS_HASH,
        "extractor_sha256": params["script_sha256"],
        "mask_review": "PENDING",
        "overlay_visual_review": "PENDING",
        "geometric_verification": "NOT_RUN"
    }

    (RUN / "checkpoint.json").write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    lines = [
        "# Level 5 - Local checkpoint",
        "",
        "Technical output integrity: PASS",
        "",
        "```json",
        json.dumps(report, indent=2),
        "```",
        "",
        "This audit verifies saved feature integrity.",
        "It does not establish matching or 3D accuracy.",
        "Pilot numerical differences, if any, are recorded",
        "separately from saved-output integrity.",
        "Mask and overlay visual approval remain pending."
    ]

    (ROOT / "docs/LEVEL_5_RUN.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    print("\n===== LEVEL 5 CHECKPOINT: PASS =====")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
