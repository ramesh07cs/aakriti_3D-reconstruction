"""Object-independent, box-prompted GrabCut for RGB working images."""
from __future__ import annotations

import math
import time

import cv2
import numpy as np


def validate_box(box, width: int, height: int) -> tuple[int, int, int, int]:
    """Full working-image pixel coordinates: [x0, y0, x1, y1), XYXY."""
    if len(box) != 4 or any(not isinstance(v, int) for v in box):
        raise ValueError("Box must contain four integers.")
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"Box outside image or empty: {box}")
    if (x1 - x0) * (y1 - y0) == width * height:
        raise ValueError("Box covers whole image; GrabCut needs background samples.")
    if min(x1 - x0, y1 - y0) < 3:
        raise ValueError("Box is too small.")
    return x0, y0, x1, y1


def preview_box_to_full(roi, preview_size, full_size):
    """Scale a selectROI XYWH rectangle back to the full-resolution grid."""
    x, y, w, h = map(int, roi)
    pw, ph = preview_size
    fw, fh = full_size
    if w <= 0 or h <= 0:
        raise ValueError("No bounding box selected.")
    # Round outwards and include full image edges when the selection touches
    # or comes within one preview pixel of an edge.
    x0 = 0 if x <= 1 else math.floor(x * fw / pw)
    y0 = 0 if y <= 1 else math.floor(y * fh / ph)
    x1 = fw if x + w >= pw - 1 else math.ceil((x + w) * fw / pw)
    y1 = fh if y + h >= ph - 1 else math.ceil((y + h) * fh / ph)
    return validate_box((x0, y0, x1, y1), fw, fh)


def select_box(rgb: np.ndarray, preview_id: str, preview_edge: int = 760):
    """Interactively select a foreground bounding box on a scaled preview."""
    height, width = rgb.shape[:2]
    scale = min(1.0, preview_edge / max(width, height))
    pw, ph = max(1, round(width * scale)), max(1, round(height * scale))
    preview = cv2.resize(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (pw, ph),
        interpolation=cv2.INTER_AREA,
    )
    title = f"GrabCut prompt | {preview_id}"
    print("Drag a box around the whole statue, then press ENTER or SPACE.", flush=True)
    print("Press C to cancel. Include a small margin where visible.", flush=True)
    while True:
        try:
            roi = cv2.selectROI(title, preview, showCrosshair=True, fromCenter=False)
        finally:
            cv2.destroyAllWindows()
        if roi[2] == 0 or roi[3] == 0:
            return None
        try:
            return preview_box_to_full(roi, (pw, ph), (width, height))
        except ValueError as exc:
            print(f"{exc} Please select again.", flush=True)


def grabcut_mask(rgb: np.ndarray, box, *, iterations: int = 3, seed: int = 42):
    """Return exact-size binary uint8 foreground mask and elapsed CPU time."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB image.")
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = validate_box(box, width, height)
    if not 1 <= iterations <= 20:
        raise ValueError("iterations must be between 1 and 20.")
    labels = np.zeros((height, width), dtype=np.uint8)
    bg_model = np.zeros((1, 65), dtype=np.float64)
    fg_model = np.zeros((1, 65), dtype=np.float64)
    cv2.setRNGSeed(seed)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    start = time.perf_counter()
    cv2.grabCut(
        bgr, labels, (x0, y0, x1 - x0, y1 - y0), bg_model,
        fg_model, iterations, cv2.GC_INIT_WITH_RECT,
    )
    foreground = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    mask = foreground.astype(np.uint8) * 255
    elapsed = time.perf_counter() - start
    return mask, elapsed


def describe_mask(mask: np.ndarray) -> dict:
    """Diagnostics only. No area thresholds or automatic rejection."""
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError("Expected a single-channel uint8 mask.")
    if not np.all((mask == 0) | (mask == 255)):
        raise ValueError("Non-binary mask.")
    foreground = (mask != 0).astype(np.uint8)
    n = int(foreground.sum())
    count, _, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    largest = int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0
    return {
        "foreground_pixels": n,
        "foreground_percent": 100.0 * n / mask.size,
        "components": count - 1,
        "largest_component_percent_of_foreground": 100.0 * largest / n if n else 0.0,
        "touches_top": bool(foreground[0, :].any()),
        "touches_bottom": bool(foreground[-1, :].any()),
        "touches_left": bool(foreground[:, 0].any()),
        "touches_right": bool(foreground[:, -1].any()),
        "degenerate": n == 0 or n == mask.size,
    }


def overlay_background(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Tint excluded pixels red in a separate visual inspection image."""
    if rgb.shape[:2] != mask.shape:
        raise ValueError("Mask and image dimensions differ.")
    result = rgb.copy()
    background = mask == 0
    result[background] = np.rint(
        0.55 * rgb[background].astype(np.float32)
        + 0.45 * np.array([255, 0, 0], dtype=np.float32)
    ).astype(np.uint8)
    return result
