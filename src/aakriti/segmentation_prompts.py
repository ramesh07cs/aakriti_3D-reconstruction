"""Adaptive background-color evidence and spatial seeds for SAM.

This module estimates colors from presumed background outside an object box.
It is object-independent but assumes an object can be separated from some
background samples. Its seeds are hypotheses, not ground-truth annotations.
"""
from __future__ import annotations

import math
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree


def weighted_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB to CIE Lab (D65), reducing lightness sensitivity."""
    s = np.asarray(rgb, dtype=np.float32) / 255.0
    linear = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array(
        [[0.4124564, 0.2126729, 0.0193339],
         [0.3575761, 0.7151522, 0.1191920],
         [0.1804375, 0.0721750, 0.9503041]], dtype=np.float32)
    xyz /= np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    delta = 6 / 29
    f = np.where(xyz > delta**3, np.cbrt(xyz), xyz / (3 * delta**2) + 4 / 29)
    return np.stack((0.4 * (116*f[..., 1] - 16),
                     500*(f[..., 0]-f[..., 1]),
                     200*(f[..., 1]-f[..., 2])), axis=-1)


def color_novelty(lab: np.ndarray, samples: np.ndarray, seed: int = 42) -> np.ndarray:
    """Distance to nearby observed background colors; high = less background-like."""
    if len(samples) < 20:
        raise ValueError("Insufficient candidate background pixels.")
    rng = np.random.default_rng(seed)
    count = min(10000, len(samples))
    chosen = samples[rng.choice(len(samples), size=count, replace=False)]
    tree = cKDTree(chosen)
    dist, _ = tree.query(lab.reshape(-1, 3), k=min(5, count), workers=1)
    if dist.ndim == 2:
        dist = dist[:, -1]
    return dist.reshape(lab.shape[:2]).astype(np.float32)


def generate_points(rgb: np.ndarray, coarse_mask: np.ndarray, box, *,
                    preview_edge: int = 512, seed: int = 42) -> dict:
    """Return original-grid XY points and SAM labels 1=foreground, 0=background."""
    h, w = rgb.shape[:2]
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB image.")
    if coarse_mask.shape != (h, w) or not np.all((coarse_mask == 0) | (coarse_mask == 255)):
        raise ValueError("Coarse mask does not match the working grid.")
    x0, y0, x1, y1 = map(int, box)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("Invalid half-open bounding box.")

    scale = min(1.0, preview_edge / max(h, w))
    pw, ph = max(1, round(w*scale)), max(1, round(h*scale))
    image = np.array(Image.fromarray(rgb).resize((pw, ph), Image.Resampling.LANCZOS))
    fg = np.array(Image.fromarray(coarse_mask).resize((pw, ph), Image.Resampling.NEAREST)) != 0
    a, b = math.floor(x0*pw/w), math.floor(y0*ph/h)
    c, d = math.ceil(x1*pw/w), math.ceil(y1*ph/h)
    inside = np.zeros((ph, pw), bool)
    inside[b:d, a:c] = True

    lab = weighted_lab(image)
    bg_sample = lab[~inside]
    novelty = color_novelty(lab, bg_sample, seed)
    core = fg & inside
    if not core.any():
        raise ValueError("No coarse foreground available for prompt estimation.")
    # Pad explicitly so image boundaries do not receive artificial infinite clearance.
    clearance = distance_transform_edt(np.pad(core, 1))[1:-1, 1:-1]
    xx = np.arange(pw, dtype=np.float32)[None, :]
    centered = np.clip(1 - np.abs(xx - (a+c-1)/2) / max((c-a)/2, 1), 0, 1)
    # Prefer color evidence and interiors, with a mild center preference.
    score = novelty * (0.25 + 0.75*np.clip(clearance/10, 0, 1)) * (0.75 + 0.25*centered)
    background_novelty = float(np.percentile(novelty[~inside], 95))
    positive, negative, evidence = [], [], []

    def full_point(px, py):
        return [min(w-1, max(0, int((float(px)+0.5)*w/pw))),
                min(h-1, max(0, int((float(py)+0.5)*h/ph)))]

    # One positive hypothesis from each vertical third; do not use RGB gold thresholds.
    boundaries = np.linspace(b, d, 4).round().astype(int)
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        region = core.copy()
        region[:lo] = False
        region[hi:] = False
        if not region.any():
            continue
        # Drop one-pixel/near-boundary candidates when a better interior is present.
        interior = region & (clearance >= 2.0)
        if interior.any():
            region = interior
        flat = int(np.argmax(np.where(region, score, -np.inf)))
        py, px = np.unravel_index(flat, region.shape)
        positive.append(full_point(px, py))
        evidence.append({"novelty": float(novelty[py, px]),
                         "interior_clearance_preview_px": float(clearance[py, px]),
                         "above_background_q95": bool(novelty[py, px] > background_novelty)})

    # Negative hypotheses outside the recorded box (safe even when the subject
    # touches one image edge). The available sides depend on actual framing.
    mx, my = (a+c-1)//2, (b+d-1)//2
    if a >= 2:
        negative.append(full_point(a//2, my))
    if pw-c >= 2:
        negative.append(full_point(c+(pw-c)//2, my))
    if b >= 2:
        negative.append(full_point(mx, b//2))
    if ph-d >= 2:
        negative.append(full_point(mx, d+(ph-d)//2))
    # A very tight box may leave only a narrow stripe. Retain one confirmed
    # exterior point rather than force an uncertain negative inside the box.
    if not negative and (~inside).any():
        py, px = np.argwhere(~inside)[len(np.argwhere(~inside))//2]
        negative.append(full_point(px, py))

    # Map back and verify exact coordinates rather than assume scaled pixels.
    positive = list(dict.fromkeys(tuple(p) for p in positive))
    positive = [list(p) for p in positive if x0 <= p[0] < x1 and y0 <= p[1] < y1]
    negative = list(dict.fromkeys(tuple(p) for p in negative))
    negative = [list(p) for p in negative if not (x0 <= p[0] < x1 and y0 <= p[1] < y1)]
    if not positive or not negative:
        raise ValueError("Unable to obtain both foreground and background prompts.")
    return {"points": positive + negative, "labels": [1]*len(positive)+[0]*len(negative),
            "positive_count": len(positive), "negative_count": len(negative),
            "positive_evidence": evidence, "background_novelty_q95": background_novelty,
            "seed": seed, "preview_size": [pw, ph],
            "review_low_evidence": len(positive) != 3 or any(not item["above_background_q95"] for item in evidence)}


def prompt_consistency(mask, points, labels):
    """Count agreement with estimated prompts (not independent accuracy)."""
    if len(points) != len(labels):
        raise ValueError("Point and label counts differ.")
    checks = [bool(mask[int(y), int(x)] != 0) == bool(label)
              for (x, y), label in zip(points, labels)]
    return int(sum(checks)), len(checks)
