"""
Aakriti - Core Environment Verification
Step 0.11.5

Checks core dependencies and performs a synthetic SIFT test.
"""

import json
import platform
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL
import scipy
import tqdm
from PIL import Image
from scipy.spatial.distance import euclidean


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "runs"
    / "environment_test"
    / RUN_ID
)


# ============================================================
# 2. VERIFY PYTHON ENVIRONMENT
# ============================================================

def verify_environment():

    print("\n===== PYTHON ENVIRONMENT =====")

    architecture = struct.calcsize("P") * 8
    virtual_environment = sys.prefix != sys.base_prefix

    print("Python version:", platform.python_version())
    print("Executable:", sys.executable)
    print("Architecture:", architecture, "bit")
    print("Virtual environment:", virtual_environment)
    print("Operating system:", platform.system())
    print("Project root:", PROJECT_ROOT)

    expected_environment = (PROJECT_ROOT / ".venv").resolve()

    if Path(sys.prefix).resolve() != expected_environment:
        raise RuntimeError(
            "Please use the Aakriti .venv Python interpreter."
        )

    if architecture != 64:
        raise RuntimeError("64-bit Python is required.")

    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Expected Python 3.11.")

    print("[PASS] Python environment verified.")


# ============================================================
# 3. VERIFY LIBRARIES
# ============================================================

def verify_libraries():

    print("\n===== CORE LIBRARIES =====")

    versions = {
        "NumPy": np.__version__,
        "OpenCV": cv2.__version__,
        "Pillow": PIL.__version__,
        "Matplotlib": matplotlib.__version__,
        "Pandas": pd.__version__,
        "SciPy": scipy.__version__,
        "tqdm": tqdm.__version__,
    }

    for library, version in versions.items():
        print(f"[PASS] {library:<15} {version}")

    # Small numerical computation test
    distance = euclidean([0, 0], [3, 4])

    if not np.isclose(distance, 5.0):
        raise RuntimeError("SciPy numerical test failed.")

    print("[PASS] Numerical computation verified.")

    return versions


# ============================================================
# 4. GENERATE SYNTHETIC IMAGE
# ============================================================

def create_test_image():

    print("\n===== GENERATING TEST IMAGE =====")

    image = np.full(
        (600, 900),
        255,
        dtype=np.uint8
    )

    # Rectangle
    cv2.rectangle(
        image,
        (50, 50),
        (300, 250),
        0,
        6
    )

    # Circle
    cv2.circle(
        image,
        (475, 150),
        100,
        0,
        6
    )

    # Triangle
    triangle = np.array(
        [
            [650, 250],
            [750, 50],
            [850, 250]
        ],
        dtype=np.int32
    )

    cv2.polylines(
        image,
        [triangle],
        True,
        0,
        6
    )

    # Project name
    cv2.putText(
        image,
        "AAKRITI",
        (200, 410),
        cv2.FONT_HERSHEY_SIMPLEX,
        3.5,
        0,
        7,
        cv2.LINE_AA
    )

    # Checkerboard pattern
    for row in range(4):
        for col in range(16):

            if (row + col) % 2 == 0:

                x = 50 + col * 50
                y = 460 + row * 30

                cv2.rectangle(
                    image,
                    (x, y),
                    (x + 49, y + 29),
                    0,
                    -1
                )

    image_path = OUTPUT_DIR / "test_image.png"

    Image.fromarray(image).save(image_path)

    with Image.open(image_path) as saved_image:

        if saved_image.size != (900, 600):
            raise RuntimeError("Image validation failed.")

    print("Image shape:", image.shape)
    print("Image data type:", image.dtype)
    print("[PASS] Test image generated.")

    return image


# ============================================================
# 5. SIFT FEATURE DETECTION
# ============================================================

def run_sift(image):

    print("\n===== SIFT FEATURE DETECTION =====")

    sift = cv2.SIFT_create()

    keypoints, descriptors = sift.detectAndCompute(
        image,
        None
    )

    if not keypoints or descriptors is None:
        raise RuntimeError("No SIFT features detected.")

    if descriptors.shape != (len(keypoints), 128):
        raise RuntimeError(
            "Unexpected SIFT descriptor dimensions."
        )

    if not np.isfinite(descriptors).all():
        raise RuntimeError(
            "Invalid numerical values in descriptors."
        )

    print("Detected keypoints:", len(keypoints))
    print("Descriptor shape:", descriptors.shape)
    print("Descriptor data type:", descriptors.dtype)

    print("[PASS] SIFT feature extraction successful.")

    # Save numerical descriptors
    np.save(
        OUTPUT_DIR / "sift_descriptors.npy",
        descriptors
    )

    # Save keypoint information
    records = []

    for index, kp in enumerate(keypoints):

        records.append({
            "keypoint_id": index,
            "x": kp.pt[0],
            "y": kp.pt[1],
            "size": kp.size,
            "angle": kp.angle,
            "response": kp.response,
            "octave": kp.octave
        })

    dataframe = pd.DataFrame(records)

    dataframe.to_csv(
        OUTPUT_DIR / "sift_keypoints.csv",
        index=False
    )

    return keypoints, descriptors


# ============================================================
# 6. VISUALIZE KEYPOINTS
# ============================================================

def visualize_features(image, keypoints):

    print("\n===== VISUALIZATION =====")

    feature_image = cv2.drawKeypoints(
        image,
        keypoints,
        None,
        color=(0, 0, 255),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    output_path = OUTPUT_DIR / "sift_keypoints.png"

    if not cv2.imwrite(str(output_path), feature_image):
        raise RuntimeError("Could not save keypoint image.")

    feature_rgb = cv2.cvtColor(
        feature_image,
        cv2.COLOR_BGR2RGB
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 6)
    )

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original Test Image")
    axes[0].axis("off")

    axes[1].imshow(feature_rgb)
    axes[1].set_title(
        f"SIFT Features - {len(keypoints)} Keypoints"
    )
    axes[1].axis("off")

    fig.suptitle(
        "Aakriti | SIFT Environment Verification",
        fontsize=16,
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "sift_comparison.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("[PASS] Visualization saved.")


# ============================================================
# 7. SAVE VERIFICATION REPORT
# ============================================================

def save_report(versions, keypoints, descriptors):

    report = {
        "project": "Aakriti",
        "run_id": RUN_ID,
        "test": "core_environment_verification",
        "input_type": "synthetic",
        "python_version": platform.python_version(),
        "architecture_bits": struct.calcsize("P") * 8,
        "libraries": versions,
        "sift": {
            "keypoint_count": len(keypoints),
            "descriptor_shape": list(descriptors.shape),
            "descriptor_dtype": str(descriptors.dtype)
        },
        "status": "PASS"
    }

    report_path = OUTPUT_DIR / "verification_report.json"

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("[PASS] Verification report saved.")


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 60)
    print("AAKRITI - CORE ENVIRONMENT VERIFICATION")
    print("=" * 60)

    verify_environment()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    versions = verify_libraries()

    image = create_test_image()

    keypoints, descriptors = run_sift(image)

    visualize_features(image, keypoints)

    save_report(versions, keypoints, descriptors)

    print("\n" + "=" * 60)
    print("CORE ENVIRONMENT TESTS PASSED")
    print("=" * 60)

    print("\nResults saved inside:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()