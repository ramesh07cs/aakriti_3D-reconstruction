"""Reusable CPU Rembg mask inference. Imported only in its isolated environment."""
from __future__ import annotations

import time
import numpy as np
from PIL import Image


def binarize_score(score: np.ndarray, threshold: int = 128) -> np.ndarray:
    """Threshold grayscale model output; do not interpret scores as calibrated probabilities."""
    if score.dtype != np.uint8 or score.ndim != 2:
        raise ValueError("Expected a grayscale uint8 model score image.")
    if not 1 <= threshold <= 255:
        raise ValueError("threshold must be between 1 and 255.")
    return (score >= threshold).astype(np.uint8) * 255


class RembgSegmenter:
    def __init__(self, model: str):
        from rembg import new_session
        from onnxruntime import get_available_providers
        if model not in {"u2net", "isnet-general-use", "birefnet-general-lite", "birefnet-general"}:
            raise ValueError(f"Model not in approved pilot set: {model}")
        if "CPUExecutionProvider" not in get_available_providers():
            raise RuntimeError("CPU execution provider unavailable.")
        started = time.perf_counter()
        self.session = new_session(model, providers=["CPUExecutionProvider"])
        self.providers = self.session.inner_session.get_providers()
        if self.providers != ["CPUExecutionProvider"]:
            raise RuntimeError(f"Unexpected inference providers: {self.providers}")
        self.load_seconds = time.perf_counter() - started

    def predict(self, image: Image.Image, threshold: int = 128):
        from rembg import remove
        if image.mode != "RGB":
            raise ValueError("Working image must be RGB.")
        start = time.perf_counter()
        score_image = remove(image, session=self.session, only_mask=True,
                             alpha_matting=False, post_process_mask=False)
        elapsed = time.perf_counter() - start
        if not isinstance(score_image, Image.Image) or score_image.mode != "L" or score_image.size != image.size:
            raise RuntimeError("Rembg mask did not preserve the expected grayscale image grid.")
        score = np.array(score_image)
        return score, binarize_score(score, threshold), elapsed
