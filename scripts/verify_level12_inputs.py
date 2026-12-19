"""Aakriti Level 12.1: Read-only sparse reconstruction verification."""

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import pycolmap as pc


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

AUDIT = RUNS / "sfm-audit-20261218-232439-7556065"

INVENTORY = (
    RUNS
    / "sfm-inputs-20261218-223444-8175657"
    / "mapper_image_inventory.json"
)

PINS = {
    AUDIT / "audit_summary.json":
        "c23076d9a9b85bd9f27c9cc8f850bfee0b5f7e2d7115a7bb7d932c44a7d3f740",
    AUDIT / "model_manifest.csv":
        "2ad8d89c71e9fcc1a58c678fbb47825c995d0c801db7b0d26ed87356fd828f2f",
    INVENTORY:
        "878a52028ada5f720f5d5ba1fa3c0167706234c59e3248d100b68fa98ad43d48",
}

BRANCHES = {
    "sift": {
        "run": "sfm-sift-primary-20261218-225820-3839775",
        "registered_images": 20,
        "sparse_points": 1410,
        "observations": 5040,
    },
    "learned": {
        "run": "sfm-learned-primary-20261218-224855-2115332",
        "registered_images": 96,
        "sparse_points": 42866,
        "observations": 220093,
    },
    "hybrid": {
        "run": "sfm-hybrid-primary-20261218-223734-7506173",
        "registered_images": 96,
        "sparse_points": 43459,
        "observations": 216420,
    },
}

REQUIRED_FILES = {
    "rigs.bin",
    "cameras.bin",
    "frames.bin",
    "images.bin",
    "points3D.bin",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_metadata():
    print("\n===== HISTORICAL METADATA =====")

    for path, expected in PINS.items():
        require(path.is_file(), f"Missing metadata: {path}")
        require(sha256(path) == expected, f"Hash mismatch: {path}")

        print(f"{path.name}: PASS")


def load_inventory():
    rows = read_json(INVENTORY)

    require(len(rows) == 96, "Incorrect inventory size")

    inventory = {
        int(row["image_id"]): row
        for row in rows
    }

    require(len(inventory) == 96, "Duplicate image IDs")

    require(
        len({row["working_name"] for row in rows}) == 96,
        "Duplicate image names",
    )

    ring_counts = Counter(row["ring"] for row in rows)

    require(
        ring_counts == {"bottom": 35, "mid": 33, "top": 28},
        "Unexpected ring distribution",
    )

    print("Image inventory: PASS")
    print("Ring distribution:", dict(ring_counts))

    return inventory


def load_audit():
    rows = read_json(AUDIT / "audit_summary.json")

    require(len(rows) == 3, "Unexpected audit size")

    audit = {row["branch"]: row for row in rows}

    require(
        set(audit) == set(BRANCHES),
        "Audit branch mismatch",
    )

    for branch, expected in BRANCHES.items():
        row = audit[branch]

        for field in ("registered_images", "sparse_points"):
            require(
                int(row[field]) == expected[field],
                f"Audit mismatch: {branch}/{field}",
            )

        for field in (
            "required_files",
            "database_hash",
            "model_validation",
        ):
            require(
                row[field] == "PASS",
                f"Historical audit failed: {branch}/{field}",
            )

    print("Historical audit results: PASS")


def load_manifest():
    with (AUDIT / "model_manifest.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    require(len(rows) == 15, "Expected 15 manifest entries")

    manifest = {}

    for row in rows:
        branch = row["branch"]

        require(branch in BRANCHES, "Unknown branch")

        path = row["file"].replace("\\", "/")
        name = Path(path).name

        expected_path = (
            f"runs/{BRANCHES[branch]['run']}/sparse/0/{name}"
        )

        require(
            name in REQUIRED_FILES and path == expected_path,
            f"Unexpected manifest path: {path}",
        )

        key = (branch, name)

        require(key not in manifest, f"Duplicate manifest: {key}")

        manifest[key] = {
            "path": path,
            "bytes": int(row["bytes"]),
            "sha256": row["sha256"].lower(),
        }

    expected_keys = {
        (branch, name)
        for branch in BRANCHES
        for name in REQUIRED_FILES
    }

    require(
        set(manifest) == expected_keys,
        "Incorrect manifest coverage",
    )

    return manifest


def verify_model_files(manifest):
    for record in manifest.values():
        path = ROOT / record["path"]

        require(path.is_file(), f"Missing file: {path}")

        require(
            path.stat().st_size == record["bytes"],
            f"File size mismatch: {path}",
        )

        require(
            sha256(path) == record["sha256"],
            f"Model SHA256 mismatch: {path}",
        )


def verify_branch(branch, inventory):
    expected = BRANCHES[branch]

    path = RUNS / expected["run"] / "sparse" / "0"

    actual_files = {
        p.name for p in path.glob("*.bin")
        if p.is_file()
    }

    require(
        actual_files == REQUIRED_FILES,
        f"Unexpected binary files: {branch}",
    )

    reconstruction = pc.Reconstruction(str(path))

    require(
        reconstruction.is_valid(),
        f"Invalid reconstruction structure: {branch}",
    )

    actual = {
        "registered_images": reconstruction.num_reg_images(),
        "sparse_points": reconstruction.num_points3D(),
        "observations": reconstruction.compute_num_observations(),
    }

    for field, value in actual.items():
        require(
            value == expected[field],
            f"{branch}: {field} mismatch: {value}",
        )

    registered_ids = list(reconstruction.reg_image_ids())

    require(
        len(registered_ids)
        == len(set(registered_ids))
        == actual["registered_images"],
        f"Registered image ID mismatch: {branch}",
    )

    for image_id in registered_ids:
        require(
            image_id in inventory,
            f"Unknown registered image: {image_id}",
        )

        image = reconstruction.images[image_id]
        original = inventory[image_id]

        require(
            image.name == original["working_name"],
            f"Image name mismatch: {image_id}",
        )

        camera = reconstruction.cameras[image.camera_id]

        require(
            (camera.width, camera.height)
            == (original["width"], original["height"]),
            f"Image dimensions mismatch: {image_id}",
        )

    actual.update({
        "model_path": relative(path),
        "registration_rate_percent":
            100.0 * actual["registered_images"] / len(inventory),
        "registered_image_ids": sorted(registered_ids),
        "mean_track_length":
            float(reconstruction.compute_mean_track_length()),
        "mean_reprojection_error_px":
            float(reconstruction.compute_mean_reprojection_error()),
        "integrity": "PASS",
    })

    print(
        f"{branch.upper()}: PASS | "
        f"images={actual['registered_images']} | "
        f"points={actual['sparse_points']} | "
        f"observations={actual['observations']}"
    )

    return actual


def main():
    print("===== LEVEL 12.1 INPUT VERIFICATION =====")

    require(
        pc.__version__ == "4.2.1",
        f"Unexpected PyCOLMAP version: {pc.__version__}",
    )

    print("PyCOLMAP:", pc.__version__)
    print("CUDA:", pc.has_cuda)

    verify_metadata()

    inventory = load_inventory()
    load_audit()

    manifest = load_manifest()
    verify_model_files(manifest)

    print("Historical model fingerprints: 15/15 PASS")

    print("\n===== RECONSTRUCTION INTEGRITY =====")

    results = {
        branch: verify_branch(branch, inventory)
        for branch in BRANCHES
    }

    # Recheck file fingerprints after reading the models.
    verify_model_files(manifest)
    verify_metadata()

    out = RUNS / (
        "sparse-quality-inputs-"
        + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )

    out.mkdir(exist_ok=False)

    summary = {
        "stage": "12.1",
        "status": "PASS",
        "object": "Buddha-S01",
        "created_at": datetime.now().astimezone().isoformat(),
        "pycolmap_version": pc.__version__,
        "pycolmap_has_cuda": bool(pc.has_cuda),
        "source_audit": relative(AUDIT),
        "source_metadata": {
            relative(path): digest
            for path, digest in PINS.items()
        },
        "verifier_sha256": sha256(Path(__file__)),
        "input_images": len(inventory),
        "binary_files_verified": len(manifest),
        "model_manifest": list(manifest.values()),
        "branches": results,
        "original_models_unchanged": True,
        "absolute_geometric_accuracy": "NOT_ESTABLISHED",
        "dense_reconstruction_readiness": "NOT_ASSESSED",
    }

    summary_path = out / "summary.json"

    with summary_path.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")

    print("\n===== LEVEL 12.1 INPUT VERIFICATION: PASS =====")
    print("Models verified:", len(results))
    print("Binary files verified:", len(manifest))
    print("Registered image records:",
          sum(r["registered_images"] for r in results.values()))
    print("Sparse points:",
          sum(r["sparse_points"] for r in results.values()))
    print("Observations:",
          sum(r["observations"] for r in results.values()))
    print("Historical fingerprints: PASS")
    print("Original models unchanged: PASS")
    print("Run:", relative(out))
    print("Summary SHA256:", sha256(summary_path))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n===== LEVEL 12.1 INPUT VERIFICATION: FAIL =====")
        raise