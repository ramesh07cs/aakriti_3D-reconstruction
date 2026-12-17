"""
Aakriti - Learned Feature Matching Verification
Step 0.16.3

Pretrained SuperPoint and LightGlue GPU inference.
Synthetic geometric correspondence evaluation.
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import kornia
import numpy as np
import pandas as pd
import torch

from lightglue import LightGlue, SuperPoint
from lightglue.utils import rbd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_IMAGE = (
    PROJECT_ROOT
    / "runs"
    / "environment_test"
    / "20261217_081608_113195"
    / "test_image.png"
)

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "runs"
    / "lightglue_test"
    / RUN_ID
)

MAX_KEYPOINTS = 1024

ROTATION = 15.0
SCALE = 0.90

TRANSLATION_X = 20
TRANSLATION_Y = 10

ERROR_THRESHOLD = 3.0

RANDOM_SEED = 42

DEVICE = torch.device("cuda:0")


# ============================================================
# 2. VERIFY ENVIRONMENT
# ============================================================

def verify_environment():

    print("\n===== SYSTEM INFORMATION =====")

    print("Python:", sys.version.split()[0])
    print("PyTorch:", torch.__version__)
    print("Kornia:", kornia.__version__)
    print("OpenCV:", cv2.__version__)
    print("CUDA runtime:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())

    expected_env = (PROJECT_ROOT / ".venv").resolve()

    if Path(sys.prefix).resolve() != expected_env:
        raise RuntimeError(
            "Use the Aakriti virtual environment."
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable.")

    gpu = torch.cuda.get_device_properties(0)

    print("GPU:", gpu.name)

    print(
        "Total VRAM:",
        round(gpu.total_memory / 1024**2, 2),
        "MiB"
    )

    if not SOURCE_IMAGE.is_file():
        raise FileNotFoundError(SOURCE_IMAGE)

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("[PASS] Environment verified.")


# ============================================================
# 3. PREPARE IMAGE PAIR
# ============================================================

def prepare_images():

    print("\n===== IMAGE PREPARATION =====")

    image0 = cv2.imread(
        str(SOURCE_IMAGE),
        cv2.IMREAD_GRAYSCALE
    )

    if image0 is None:
        raise RuntimeError("Could not read source image.")

    height, width = image0.shape

    center = (width / 2, height / 2)

    matrix = cv2.getRotationMatrix2D(
        center,
        ROTATION,
        SCALE
    )

    matrix[0, 2] += TRANSLATION_X
    matrix[1, 2] += TRANSLATION_Y

    image1 = cv2.warpAffine(
        image0,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255
    )

    for name, image in [
        ("image_A.png", image0),
        ("image_B.png", image1)
    ]:

        if not cv2.imwrite(str(OUTPUT_DIR / name), image):
            raise RuntimeError(f"Could not save {name}")

    np.save(
        OUTPUT_DIR / "transformation_matrix.npy",
        matrix
    )

    print("Image A shape:", image0.shape)
    print("Image B shape:", image1.shape)
    print("Rotation:", ROTATION)
    print("Scale:", SCALE)
    print("Transformation matrix:\n", matrix)

    print("[PASS] Image pair generated.")

    return image0, image1, matrix


# ============================================================
# 4. CONVERT IMAGE TO PYTORCH TENSOR
# ============================================================

def image_to_tensor(image):

    tensor = torch.from_numpy(
        np.ascontiguousarray(image)
    ).float()

    tensor = tensor / 255.0

    # Convert H x W to 1 x H x W.
    tensor = tensor.unsqueeze(0)

    return tensor.to(DEVICE)


# ============================================================
# 5. LOAD PRETRAINED NETWORKS
# ============================================================

def load_models():

    print("\n===== LOADING PRETRAINED MODELS =====")

    print("Loading SuperPoint...")

    extractor = SuperPoint(
        max_num_keypoints=MAX_KEYPOINTS
    ).eval().to(DEVICE)

    print("[PASS] SuperPoint loaded.")

    print("Loading LightGlue...")

    matcher = LightGlue(
        features="superpoint"
    ).eval().to(DEVICE)

    print("[PASS] LightGlue loaded.")

    print(
        "SuperPoint device:",
        next(extractor.parameters()).device
    )

    print(
        "LightGlue device:",
        next(matcher.parameters()).device
    )

    return extractor, matcher


# ============================================================
# 6. GPU FEATURE EXTRACTION AND MATCHING
# ============================================================

@torch.inference_mode()
def run_matching(image0, image1, extractor, matcher):

    print("\n===== GPU FEATURE MATCHING =====")

    tensor0 = image_to_tensor(image0)
    tensor1 = image_to_tensor(image1)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    features0 = extractor.extract(
        tensor0,
        resize=None
    )

    features1 = extractor.extract(
        tensor1,
        resize=None
    )

    torch.cuda.synchronize()

    extraction_time = time.perf_counter() - start

    if (
        features0["keypoints"].shape[1] == 0
        or features1["keypoints"].shape[1] == 0
    ):
        raise RuntimeError("No keypoints detected.")

    start = time.perf_counter()

    matches01 = matcher({
        "image0": features0,
        "image1": features1
    })

    torch.cuda.synchronize()

    matching_time = time.perf_counter() - start

    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**2
    )

    features0 = rbd(features0)
    features1 = rbd(features1)
    matches01 = rbd(matches01)

    keypoints0 = features0["keypoints"].cpu().numpy()
    keypoints1 = features1["keypoints"].cpu().numpy()

    descriptors0 = features0["descriptors"].cpu().numpy()
    descriptors1 = features1["descriptors"].cpu().numpy()

    matches = matches01["matches"].cpu().numpy()
    scores = matches01["scores"].cpu().numpy()

    print("Image A keypoints:", len(keypoints0))
    print("Image B keypoints:", len(keypoints1))

    print("Image A descriptor shape:", descriptors0.shape)
    print("Image B descriptor shape:", descriptors1.shape)

    print("Total matches:", len(matches))

    print(
        "Feature extraction time:",
        round(extraction_time, 4),
        "seconds"
    )

    print(
        "Matching time:",
        round(matching_time, 4),
        "seconds"
    )

    print(
        "Peak PyTorch GPU allocation:",
        round(peak_memory, 2),
        "MiB"
    )

    np.savez_compressed(
        OUTPUT_DIR / "learned_features.npz",
        keypoints0=keypoints0,
        keypoints1=keypoints1,
        descriptors0=descriptors0,
        descriptors1=descriptors1,
        detection_scores0=features0[
            "keypoint_scores"
        ].cpu().numpy(),
        detection_scores1=features1[
            "keypoint_scores"
        ].cpu().numpy(),
        matches=matches,
        match_scores=scores
    )

    if len(matches) == 0:
        raise RuntimeError(
            "LightGlue returned zero matches. "
            "Feature data has been saved."
        )

    points0 = keypoints0[matches[:, 0]]
    points1 = keypoints1[matches[:, 1]]

    return {
        "keypoints0": keypoints0,
        "keypoints1": keypoints1,
        "points0": points0,
        "points1": points1,
        "matches": matches,
        "scores": scores,
        "extraction_time": extraction_time,
        "matching_time": matching_time,
        "peak_memory": peak_memory
    }


# ============================================================
# 7. INDEPENDENT ACCURACY EVALUATION
# ============================================================

def evaluate_matches(result, matrix):

    print("\n===== MATCHING QUALITY =====")

    points0 = result["points0"]
    points1 = result["points1"]
    scores = result["scores"]

    # Apply the known transformation to Image A points.
    expected_points = cv2.transform(
        points0.reshape(-1, 1, 2),
        matrix
    ).reshape(-1, 2)

    errors = np.linalg.norm(
        expected_points - points1,
        axis=1
    )

    if not np.isfinite(errors).all():
        raise RuntimeError("Invalid matching errors.")

    correct = errors <= ERROR_THRESHOLD

    precision_1px = np.mean(errors <= 1.0) * 100
    precision_3px = np.mean(errors <= 3.0) * 100
    precision_5px = np.mean(errors <= 5.0) * 100

    print("Total matches:", len(errors))
    print("Correct matches at 3px:", int(correct.sum()))
    print("Incorrect matches at 3px:", int((~correct).sum()))

    print("Precision at 1px:", round(precision_1px, 2), "%")
    print("Precision at 3px:", round(precision_3px, 2), "%")
    print("Precision at 5px:", round(precision_5px, 2), "%")

    print("Mean error:", round(float(errors.mean()), 4), "px")
    print("Median error:", round(float(np.median(errors)), 4), "px")
    print("Maximum error:", round(float(errors.max()), 4), "px")

    print(
        "Mean matching score:",
        round(float(scores.mean()), 4)
    )

    dataframe = pd.DataFrame({
        "keypoint_A_id": result["matches"][:, 0],
        "keypoint_B_id": result["matches"][:, 1],
        "x_A": points0[:, 0],
        "y_A": points0[:, 1],
        "x_B": points1[:, 0],
        "y_B": points1[:, 1],
        "expected_x_B": expected_points[:, 0],
        "expected_y_B": expected_points[:, 1],
        "matching_score": scores,
        "error_pixels": errors,
        "correct_at_3px": correct
    })

    dataframe.to_csv(
        OUTPUT_DIR / "match_details.csv",
        index=False
    )

    result["errors"] = errors
    result["correct"] = correct

    return result


# ============================================================
# 8. MATCH VISUALIZATION
# ============================================================

def visualize_matches(image0, image1, result):

    print("\n===== MATCH VISUALIZATION =====")

    left = cv2.cvtColor(
        image0,
        cv2.COLOR_GRAY2BGR
    )

    right = cv2.cvtColor(
        image1,
        cv2.COLOR_GRAY2BGR
    )

    canvas = np.hstack((left, right))

    width = image0.shape[1]

    points0 = result["points0"]
    points1 = result["points1"]
    correct = result["correct"]

    # Draw incorrect matches last for visibility.
    indices = np.argsort(~correct)

    for index in indices:

        x0, y0 = np.rint(points0[index]).astype(int)
        x1, y1 = np.rint(points1[index]).astype(int)

        x1 += width

        if correct[index]:
            color = (0, 160, 0)
        else:
            color = (0, 0, 255)

        cv2.line(
            canvas,
            (x0, y0),
            (x1, y1),
            color,
            1,
            cv2.LINE_AA
        )

        cv2.circle(canvas, (x0, y0), 3, color, -1)
        cv2.circle(canvas, (x1, y1), 3, color, -1)

    label = (
        f"SuperPoint + LightGlue | "
        f"Matches: {len(correct)} | "
        f"Within 3px: {int(correct.sum())}"
    )

    canvas = cv2.copyMakeBorder(
        canvas,
        55, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255)
    )

    cv2.putText(
        canvas,
        label,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (30, 30, 30),
        2,
        cv2.LINE_AA
    )

    success = cv2.imwrite(
        str(OUTPUT_DIR / "lightglue_matches.png"),
        canvas
    )

    if not success:
        raise RuntimeError("Could not save visualization.")

    print("[PASS] Match visualization saved.")


# ============================================================
# 9. SAVE EXPERIMENT REPORT
# ============================================================

def save_report(result, matrix):

    errors = result["errors"]
    correct = result["correct"]

    report = {
        "project": "Aakriti",
        "run_id": RUN_ID,
        "experiment": "Synthetic learned matching",
        "extractor": "SuperPoint",
        "matcher": "LightGlue",
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "kornia_version": kornia.__version__,
        "max_keypoints": MAX_KEYPOINTS,
        "rotation_degrees": ROTATION,
        "scale": SCALE,
        "translation": [TRANSLATION_X, TRANSLATION_Y],
        "transformation_matrix": matrix.tolist(),
        "keypoints_A": len(result["keypoints0"]),
        "keypoints_B": len(result["keypoints1"]),
        "total_matches": len(correct),
        "correct_matches_3px": int(correct.sum()),
        "incorrect_matches_3px": int((~correct).sum()),
        "precision_1px_percent": float(
            np.mean(errors <= 1.0) * 100
        ),
        "precision_3px_percent": float(
            np.mean(errors <= 3.0) * 100
        ),
        "precision_5px_percent": float(
            np.mean(errors <= 5.0) * 100
        ),
        "mean_error_px": float(errors.mean()),
        "median_error_px": float(np.median(errors)),
        "maximum_error_px": float(errors.max()),
        "mean_matching_score": float(
            result["scores"].mean()
        ),
        "extraction_seconds": result["extraction_time"],
        "matching_seconds": result["matching_time"],
        "peak_torch_memory_MiB": result["peak_memory"]
    }

    with (OUTPUT_DIR / "matching_report.json").open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("[PASS] Matching report saved.")


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 60)
    print("AAKRITI - LEARNED FEATURE MATCHING")
    print("=" * 60)

    verify_environment()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    image0, image1, matrix = prepare_images()

    extractor, matcher = load_models()

    result = run_matching(
        image0,
        image1,
        extractor,
        matcher
    )

    result = evaluate_matches(result, matrix)

    visualize_matches(image0, image1, result)

    save_report(result, matrix)

    print("\n" + "=" * 60)
    print("LEARNED MATCHING EXPERIMENT COMPLETED")
    print("=" * 60)

    print("\nResults saved inside:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()