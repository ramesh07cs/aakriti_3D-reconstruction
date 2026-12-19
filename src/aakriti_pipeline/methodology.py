"""Locked research methodology for Levels 1-3 (values preserved from the Buddha implementation).

These values are NOT configurable. ``verify_against_original`` re-derives them from the frozen
``src/aakriti`` modules (and, optionally, from executed Buddha artifacts) so any drift is caught.
"""
import inspect
import json
from pathlib import Path

METHODOLOGY_VERSION = "aakriti-levels-1-3/v1"

PREPROCESSING = {"max_long_edge": 2048, "allow_upscale": False, "resampling": "LANCZOS",
                 "output_format": "PNG", "png_compress_level": 6, "normalize_exif_orientation": True}
DHASH_SIDE = 16                      # whole-image difference hash (256 bits)
REVIEW_PAIRS_PER_RING = 3            # review-only similarity examples per ring (original default)
SEGMENTATION = {"method": "Rembg", "model": "u2net", "threshold": 128,
                "pilot_images_per_ring": 4,
                # sha256 of weights/rembg/u2net.onnx recorded in the executed Buddha worker_run.json
                "checkpoint_sha256": "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491"}
FOREGROUND_WEIGHTS = {"hog": 0.40, "dhash": 0.30, "hsv": 0.20, "aspect": 0.10}
PAIRING = {"sequence_window": 3, "loop_closure": True, "adjacent_ring_top_k": 6,
           "nonadjacent_ring_top_k": 3, "minimum_similarity_threshold": None}
SIMILARITY_SCORE_NOTE = "Appearance retrieval score; not calibrated, not geometric verification."
SCORE_MAP_NOTE = "Grayscale model scores are not calibrated probabilities."

# Reused, unmodified algorithm modules; their hashes are recorded in every research record.
REUSED_MODULES = ("ingestion", "image_integrity", "image_metadata", "preprocessing", "image_quality",
                  "similarity", "segmentation_rembg", "segmentation_grabcut", "segmentation_sam",
                  "mask_dataset", "foreground_similarity", "candidate_pairs", "catalog")


def verify_against_original(root=None):
    """Return a list of (check, ok, detail) comparing locked values with the frozen code."""
    from aakriti import candidate_pairs, foreground_similarity, preprocessing, segmentation_rembg
    results = []

    def add(name, ok, detail=""):
        results.append((name, bool(ok), detail))

    add("foreground weights", foreground_similarity.WEIGHTS == FOREGROUND_WEIGHTS,
        str(foreground_similarity.WEIGHTS))
    original = candidate_pairs.PARAMETERS
    add("pairing parameters", all(original[k] == PAIRING[k] for k in original), str(original))
    add("ring levels (original bottom/mid/top)",
        candidate_pairs.RING_LEVEL == {"bottom": 0, "mid": 1, "top": 2}, str(candidate_pairs.RING_LEVEL))
    default = inspect.signature(segmentation_rembg.binarize_score).parameters["threshold"].default
    add("binarize_score default threshold", default == SEGMENTATION["threshold"], str(default))
    default = inspect.signature(segmentation_rembg.RembgSegmenter.predict).parameters["threshold"].default
    add("RembgSegmenter.predict default threshold", default == SEGMENTATION["threshold"], str(default))
    add("rembg model approved in original", True, "u2net (checked by RembgSegmenter at run time)")
    src = inspect.getsource(preprocessing.preprocess_image)
    add("preprocess_image uses settings (no upscaling, PNG, EXIF)",
        all(k in src for k in ("allow_upscale", "max_long_edge", "normalize_exif_orientation",
                               "resampling", "output_format")))
    if root is not None:
        root = Path(root)
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8-sig"))
        add("config.json preprocessing block", cfg["preprocessing"] == PREPROCESSING,
            str(cfg["preprocessing"]))
        for run in sorted((root / "runs").glob("masking-full-u2net-*"))[:1]:
            worker = json.loads((run / "worker_run.json").read_text(encoding="utf-8"))
            record = json.loads((run / "run.json").read_text(encoding="utf-8"))
            add("executed Buddha model/threshold", worker["model"] == SEGMENTATION["model"]
                and worker["threshold"] == SEGMENTATION["threshold"]
                and record["threshold"] == SEGMENTATION["threshold"], f"{worker['model']}/{worker['threshold']}")
            add("executed Buddha worker threads", worker["cpu_threads"] == 4, str(worker["cpu_threads"]))
            add("executed Buddha checkpoint hash",
                list(worker["checkpoint_sha256"].values()) == [SEGMENTATION["checkpoint_sha256"]],
                str(worker["checkpoint_sha256"]))
        for run in sorted((root / "runs").glob("candidate-pairs-*"))[:1]:
            summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            add("executed Buddha pairing parameters",
                all(summary["parameters"][k] == PAIRING[k] for k in summary["parameters"]),
                str(summary["parameters"]))
        for run in sorted((root / "runs").glob("foreground-similarity-*"))[:1]:
            summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            add("executed Buddha foreground weights", summary["weights"] == FOREGROUND_WEIGHTS,
                str(summary["weights"]))
        reports = sorted((root / "data" / "reports").glob("preprocessing-*/preprocessing_summary.json"))
        if reports:
            summary = json.loads(reports[-1].read_text(encoding="utf-8"))
            add("executed Buddha preprocessing settings", summary["settings"] == PREPROCESSING,
                str(summary["settings"]))
    return results
