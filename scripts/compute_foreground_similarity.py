"""Compute reproducible foreground similarity for Buddha image pairs."""

import csv
import hashlib
import json
import sys
import time

from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from aakriti.foreground_similarity import (
    WEIGHTS,
    extract_descriptor,
    compare_descriptors,
)


INPUT_RUN = (
    ROOT / "runs"
    / "pairing-inputs-20261218-161151-801359"
)

EXPECTED_HASH = (
    "d14ed10555199daf32aea96e2eebf64a804"
    "aee3e05cd24506ee34c9a359b2204"
)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def main():

    start = time.perf_counter()

    manifest = INPUT_RUN / "input_manifest.csv"

    if sha256(manifest) != EXPECTED_HASH:
        raise RuntimeError("Input manifest hash mismatch")

    with manifest.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    if len(rows) != 96:
        raise RuntimeError("Expected exactly 96 images")

    if len({r["image_id"] for r in rows}) != 96:
        raise RuntimeError("Duplicate image IDs")

    if {r["session_id"] for r in rows} != {"Buddha-S01"}:
        raise RuntimeError("Unexpected capture session")

    rows.sort(key=lambda r: r["image_id"])

    run = ROOT / "runs" / (
        "foreground-similarity-"
        + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )

    run.mkdir(parents=True, exist_ok=False)

    descriptors = {}

    print("Extracting foreground descriptors...")

    for index, row in enumerate(rows, 1):

        image_path = ROOT / row["png_path"]
        mask_path = ROOT / row["mask_path"]

        if sha256(image_path) != row["sha256"]:
            raise RuntimeError(
                f"Image hash mismatch: {image_path}"
            )

        if sha256(mask_path) != row["mask_sha256"]:
            raise RuntimeError(
                f"Mask hash mismatch: {mask_path}"
            )

        image = cv2.imread(
            str(image_path), cv2.IMREAD_COLOR
        )

        mask = cv2.imread(
            str(mask_path), cv2.IMREAD_GRAYSCALE
        )

        if image is None or mask is None:
            raise RuntimeError(
                f"Cannot decode {row['preview_id']}"
            )

        expected_shape = (
            int(row["height"]),
            int(row["width"]),
        )

        if image.shape[:2] != expected_shape:
            raise RuntimeError("Image dimensions changed")

        descriptors[row["image_id"]] = (
            extract_descriptor(image, mask)
        )

        if index % 12 == 0:
            print(f"Processed {index}/96")

    # Preserve descriptors for future retrieval experiments.
    ordered = [
        descriptors[r["image_id"]] for r in rows
    ]

    np.savez_compressed(
        run / "descriptors.npz",
        image_ids=np.array([r["image_id"] for r in rows]),
        hsv=np.stack([d["hsv"] for d in ordered]),
        dhash=np.stack([d["dhash"] for d in ordered]),
        hog=np.stack([d["hog"] for d in ordered]),
        aspect=np.array([d["aspect"] for d in ordered]),
    )

    print("Comparing all unordered image pairs...")

    results = []
    ring_counts = Counter()

    for a, b in combinations(rows, 2):

        scores = compare_descriptors(
            descriptors[a["image_id"]],
            descriptors[b["image_id"]],
        )

        ring_pair = "-".join(
            sorted([a["ring"], b["ring"]])
        )

        ring_counts[ring_pair] += 1

        results.append({
            "image_id_a": a["image_id"],
            "image_id_b": b["image_id"],
            "preview_id_a": a["preview_id"],
            "preview_id_b": b["preview_id"],
            "ring_a": a["ring"],
            "ring_b": b["ring"],
            "ring_pair": ring_pair,
            "same_ring": a["ring"] == b["ring"],
            "hsv_similarity": scores["hsv"],
            "dhash_similarity": scores["dhash"],
            "hog_similarity": scores["hog"],
            "aspect_similarity": scores["aspect"],
            "combined_similarity": scores["combined"],
        })

    if len(results) != 4560:
        raise RuntimeError("Unexpected pair count")

    results.sort(
        key=lambda r: (
            -r["combined_similarity"],
            r["image_id_a"],
            r["image_id_b"],
        )
    )

    pair_file = run / "foreground_similarity.csv"

    with pair_file.open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(results[0])
        )

        writer.writeheader()
        writer.writerows(results)

    values = np.array([
        r["combined_similarity"] for r in results
    ])

    if not np.isfinite(values).all():
        raise RuntimeError("Non-finite similarity scores")

    summary = {
        "status": "PASS",
        "input_run": str(INPUT_RUN.relative_to(ROOT)),
        "input_manifest_sha256": sha256(manifest),
        "images": len(rows),
        "pairs": len(results),
        "ring_pair_counts": dict(ring_counts),
        "weights": WEIGHTS,
        "minimum_similarity": float(values.min()),
        "median_similarity": float(np.median(values)),
        "maximum_similarity": float(values.max()),
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "pair_file_sha256": sha256(pair_file),
        "elapsed_seconds": time.perf_counter() - start,
        "visual_review": "PENDING",
        "geometric_overlap_verified": False,
        "note": "Appearance retrieval, not geometric verification",
    }

    (run / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n===== LEVEL 3.2 FOREGROUND SIMILARITY =====")
    print("Status: PASS")
    print("Images:", len(rows))
    print("Pairs:", len(results))
    print("Ring pairs:", dict(ring_counts))

    print(
        "Similarity min/median/max:",
        round(float(values.min()), 4),
        round(float(np.median(values)), 4),
        round(float(values.max()), 4),
    )

    print("\nTop 10 cross-ring candidates:")

    cross_ring = [
        r for r in results if not r["same_ring"]
    ]

    for row in cross_ring[:10]:
        print(
            row["preview_id_a"],
            row["preview_id_b"],
            round(row["combined_similarity"], 4),
        )

    print(
        "\nElapsed seconds:",
        round(summary["elapsed_seconds"], 2),
    )

    print("Run:", run.relative_to(ROOT))


if __name__ == "__main__":
    main()
    