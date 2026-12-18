"""Reusable, box-prompted Segment Anything ViT-B inference."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np


def mask_agreement(first: np.ndarray, second: np.ndarray) -> dict:
    """Compare two binary masks without treating either as ground truth."""
    if first.ndim != 2 or first.shape != second.shape:
        raise ValueError("Mask shapes differ or are not 2D.")
    for mask in (first, second):
        if not np.all((mask == 0) | (mask == 255)):
            raise ValueError("Expected binary 0/255 masks.")
    a, b = first != 0, second != 0
    overlap = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    only_a = int(np.count_nonzero(a & ~b))
    only_b = int(np.count_nonzero(b & ~a))
    return {
        "mask_agreement_iou": overlap / union if union else None,
        "first_only_pixels": only_a,
        "second_only_pixels": only_b,
        "intersection_pixels": overlap,
        "union_pixels": union,
    }


class SAMSegmenter:
    """Load one checkpoint once; process images individually."""

    def __init__(self, checkpoint: Path, device: str = "cuda"):
        import torch
        from segment_anything import SamPredictor, sam_model_registry

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check PyTorch or explicitly use --device cpu.")
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

        # Official ViT-B weights contain a model state_dict.
        start = time.perf_counter()
        model = sam_model_registry["vit_b"](checkpoint=str(checkpoint))
        model = model.to(self.device).eval()
        self.predictor = SamPredictor(model)
        self.synchronize()
        self.load_seconds = time.perf_counter() - start

    def synchronize(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def predict(self, rgb: np.ndarray, box: tuple[int, int, int, int], *,
                multimask: bool = False, points=None, point_labels=None):
        """Input box uses full-size, half-open XYXY; output uses same pixel grid."""
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected RGB uint8 photograph.")
        height, width = rgb.shape[:2]
        x0, y0, x1, y1 = map(int, box)
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("Invalid object prompt box.")
        # Translate half-open bounds to the extents of included image pixels.
        prompt = np.array([x0, y0, x1 - 1, y1 - 1], dtype=np.float32)
        torch = self.torch
        cuda = self.device.type == "cuda"
        self.predictor.reset_image()
        self.synchronize()
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            self.predictor.set_image(np.ascontiguousarray(rgb), image_format="RGB")
            masks, scores, _ = self.predictor.predict(
                point_coords=None if points is None else np.asarray(points, dtype=np.float32),
                point_labels=None if point_labels is None else np.asarray(point_labels, dtype=np.int32),
                box=prompt, multimask_output=multimask, return_logits=False,
            )
        self.synchronize()
        elapsed = time.perf_counter() - start
        if masks.ndim != 3 or masks.shape[1:] != (height, width) or len(scores) != len(masks) or not np.isfinite(scores).all():
            raise RuntimeError("Unexpected model mask or score output.")
        selected = int(np.argmax(scores))
        binary = masks[selected].astype(np.uint8) * 255
        metrics = {
            "seconds": elapsed,
            "sam_predicted_iou": float(scores[selected]),
            "sam_candidate_scores": [float(score) for score in scores],
            "selected_candidate": selected,
            "sam_box_xyxy_inclusive": prompt.astype(int).tolist(),
            "peak_torch_allocated_mib": torch.cuda.max_memory_allocated(self.device) / 2**20 if cuda else None,
            "peak_torch_reserved_mib": torch.cuda.max_memory_reserved(self.device) / 2**20 if cuda else None,
        }
        self.predictor.reset_image()
        return binary, metrics
