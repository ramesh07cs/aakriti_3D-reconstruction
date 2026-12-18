"""Foreground-aware appearance descriptors for candidate retrieval."""

import cv2
import numpy as np


WEIGHTS = {
    "hog": 0.40,
    "dhash": 0.30,
    "hsv": 0.20,
    "aspect": 0.10,
}


def extract_descriptor(image, mask):
    """Extract appearance descriptors from the foreground region."""

    if image.shape[:2] != mask.shape:
        raise ValueError("Image and mask dimensions differ")

    if not np.all((mask == 0) | (mask == 255)):
        raise ValueError("Mask is not binary")

    ys, xs = np.where(mask > 0)

    if len(xs) == 0:
        raise ValueError("Empty foreground mask")

    x1, x2 = xs.min(), xs.max() + 1
    y1, y2 = ys.min(), ys.max() + 1

    crop = image[y1:y2, x1:x2].copy()
    crop_mask = mask[y1:y2, x1:x2]

    aspect = crop.shape[1] / crop.shape[0]

    # Colour histogram: foreground pixels only.
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    histogram = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        crop_mask,
        [12, 8, 8],
        [0, 180, 0, 256, 0, 256],
    ).flatten()

    histogram /= max(float(histogram.sum()), 1e-12)

    # Neutralize excluded pixels for coarse retrieval.
    # Original images remain unchanged.
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray[crop_mask == 0] = np.median(
        gray[crop_mask > 0]
    )

    # Foreground difference hash: 256 bits.
    small = cv2.resize(
        gray, (17, 16),
        interpolation=cv2.INTER_AREA
    )

    dhash = (small[:, 1:] > small[:, :-1]).flatten()

    # Histogram of Oriented Gradients.
    normalized = cv2.resize(
        gray, (128, 128),
        interpolation=cv2.INTER_AREA
    )

    hog_extractor = cv2.HOGDescriptor(
        (128, 128),
        (16, 16),
        (8, 8),
        (8, 8),
        9,
    )

    hog = hog_extractor.compute(normalized).flatten()

    hog /= max(float(np.linalg.norm(hog)), 1e-12)

    return {
        "hsv": histogram,
        "dhash": dhash,
        "hog": hog,
        "aspect": float(aspect),
    }


def compare_descriptors(a, b):
    """Return individual similarities and weighted retrieval score."""

    hsv_similarity = float(
        np.minimum(a["hsv"], b["hsv"]).sum()
    )

    dhash_similarity = float(
        np.mean(a["dhash"] == b["dhash"])
    )

    hog_similarity = float(
        np.dot(a["hog"], b["hog"])
    )

    aspect_similarity = float(
        min(a["aspect"], b["aspect"])
        / max(a["aspect"], b["aspect"])
    )

    scores = {
        "hsv": hsv_similarity,
        "dhash": dhash_similarity,
        "hog": hog_similarity,
        "aspect": aspect_similarity,
    }

    scores = {
        key: float(np.clip(value, 0, 1))
        for key, value in scores.items()
    }

    combined = sum(
        WEIGHTS[key] * scores[key]
        for key in WEIGHTS
    )

    return {
        **scores,
        "combined": float(combined),
    }