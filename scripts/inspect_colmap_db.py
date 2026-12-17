"""
Aakriti - COLMAP Database Inspection
Step 0.14.2

Inspect the synthetic GPU feature extraction experiment.
The original database is preserved.
"""

from pathlib import Path
import sqlite3
import tempfile

import numpy as np
import pycolmap


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATABASE_PATH = (
    PROJECT_ROOT
    / "runs"
    / "colmap_gpu_test"
    / "20261217_144010_770"
    / "database.db"
)


# ============================================================
# 2. DATABASE INSPECTION
# ============================================================

def inspect_database(database_path):

    print("\n===== DATABASE INFORMATION =====")

    print("PyCOLMAP version:", pycolmap.__version__)
    print("Database:", DATABASE_PATH)

    db = pycolmap.Database.open(str(database_path))

    try:

        print("\n===== DATABASE STATISTICS =====")

        print("Cameras:", db.num_cameras())
        print("Images:", db.num_images())
        print("Keypoints:", db.num_keypoints())
        print("Descriptors:", db.num_descriptors())
        print("Raw matches:", db.num_matches())
        print("Verified matches:", db.num_inlier_matches())
        print("Verified image pairs:", db.num_verified_image_pairs())

        images = db.read_all_images()

        if len(images) != 1:
            raise RuntimeError(
                "Expected exactly one synthetic test image."
            )

        for image in images:

            print("\n===== IMAGE INFORMATION =====")

            print("Image ID:", image.image_id)
            print("Image name:", image.name)
            print("Camera ID:", image.camera_id)

            camera = db.read_camera(image.camera_id)

            print("\n===== CAMERA INFORMATION =====")

            print("Camera model:", camera.model)
            print("Width:", camera.width)
            print("Height:", camera.height)
            print("Camera parameters:", camera.params)

            # Read keypoints
            keypoints = db.read_keypoints(image.image_id)

            print("\n===== KEYPOINT INFORMATION =====")

            print("Keypoint shape:", keypoints.shape)
            print("Keypoint data type:", keypoints.dtype)

            print("\nFirst five keypoints:")
            print(keypoints[:5])

            # Read descriptors
            descriptor_object = db.read_descriptors(
                image.image_id
            )

            descriptors = np.asarray(
                getattr(descriptor_object, "data", descriptor_object)
                if not isinstance(descriptor_object, np.ndarray)
                else descriptor_object
            )

            print("\n===== DESCRIPTOR INFORMATION =====")

            print("Descriptor shape:", descriptors.shape)
            print("Descriptor data type:", descriptors.dtype)

            print("\nFirst descriptor - first 20 values:")
            print(descriptors[0, :20])

            print("\n===== VALIDATION =====")

            if image.name != "test_image.png":
                raise RuntimeError("Unexpected image name.")

            if (camera.width, camera.height) != (900, 600):
                raise RuntimeError("Unexpected image dimensions.")

            if keypoints.shape[0] != 912:
                raise RuntimeError("Expected 912 keypoints.")

            if descriptors.shape != (912, 128):
                raise RuntimeError(
                    "Expected descriptor shape (912, 128)."
                )

            if not np.isfinite(keypoints).all():
                raise RuntimeError("Invalid keypoint values.")

            print("[PASS] Database opened successfully.")
            print("[PASS] Camera information retrieved.")
            print("[PASS] All 912 keypoints retrieved.")
            print("[PASS] Descriptor dimensions verified.")

    finally:

        db.close()

        print("\nDatabase connection closed.")


# ============================================================
# 3. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 60)
    print("AAKRITI - COLMAP DATABASE INSPECTION")
    print("=" * 60)

    if not DATABASE_PATH.is_file():
        raise FileNotFoundError(
            f"Database not found: {DATABASE_PATH}"
        )

    # Inspect a temporary snapshot to preserve the original.

    with tempfile.TemporaryDirectory() as temp_dir:

        snapshot = Path(temp_dir) / "inspection.db"

        source = sqlite3.connect(
            DATABASE_PATH.as_uri() + "?mode=ro",
            uri=True
        )

        destination = sqlite3.connect(snapshot)

        try:
            source.backup(destination)
        finally:
            destination.close()
            source.close()

        inspect_database(snapshot)

    print("\n" + "=" * 60)
    print("DATABASE INSPECTION PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()