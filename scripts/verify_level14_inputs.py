"""Aakriti Level 14.1 - Read-only dense reconstruction preflight."""

import argparse
import csv
import json
import re
import sqlite3
import sys

from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np
import pycolmap as pc

from verify_level12_inputs import (
    ROOT, RUNS, BRANCHES, REQUIRED_FILES,
    require, sha256, relative, read_json,
    verify_metadata, load_inventory,
    load_manifest, verify_model_files,
)

from verify_level13_checkpoint import (
    NORMALIZATION, PINS as L13_PINS,
    verify_artifacts,
)

from verify_level2_checkpoint import verify as verify_masks


AUDIT = (
    RUNS / "coordinate-alignment-audit-20261219-110828-680270"
    / "summary.json"
)

AUDIT_HASH = (
    "75888aa8104f6e302368bec9d298b119d"
    "1b15e70dc5e93d8b1b0b2fb284185bf"
)

MASK_RUN = RUNS / "masking-full-u2net-20261218-145549-645721"

CATALOG = (
    ROOT / "data/metadata/catalog-20261218-111125-674518"
    / "aakriti.sqlite"
)

CATALOG_HASH = (
    "bbe8447b96e3ddd30bf3e1b8d674185103e42080a9"
    "ec5edf24b92f3e0eb8a955"
)

MASK_RUN_HASH = (
    "4c0969de62c54f5f1ffce96ad3ea83bf1095bb75"
    "c25f309f16b0c12e5cf36c99"
)

IMAGE_ROOT = ROOT / "data/processed"


def checked(path, digest):
    path = path.resolve()

    require(
        path.is_relative_to(ROOT.resolve()),
        f"Unsafe input path: {path}",
    )

    require(
        path.is_file() and sha256(path) == digest,
        f"Missing file or fingerprint mismatch: {path}",
    )

    return path


def save_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def verify_environment(out):
    print("\n===== ENVIRONMENT VERIFICATION =====")

    require(
        pc.__version__ == "4.2.1",
        f"Unexpected PyCOLMAP version: {pc.__version__}",
    )

    banner = (out / "colmap_help.txt").read_text(
        encoding="utf-8-sig", errors="replace"
    )

    require(
        re.search(r"COLMAP\s+4\.2\.1\b", banner),
        "Native COLMAP 4.2.1 not confirmed",
    )

    cuda_lines = [
        line.strip()
        for line in banner.splitlines()
        if "cuda" in line.lower()
    ]

    print("COLMAP banner CUDA evidence:", cuda_lines)
    print("PyCOLMAP:", pc.__version__)
    print("PyCOLMAP CUDA:", pc.has_cuda)

    expected_options = {
        "image_undistorter": {
            "image_path", "input_path",
            "output_path", "output_type",
            "max_image_size",
        },
        "patch_match_stereo": {
            "workspace_path",
            "PatchMatchStereo.max_image_size",
            "PatchMatchStereo.gpu_index",
            "PatchMatchStereo.geom_consistency",
        },
        "stereo_fusion": {
            "workspace_path",
            "output_path",
            "input_type",
        },
    }

    all_options = {}
    mask_options = {}

    for command, needed in expected_options.items():
        help_file = out / f"{command}_help.txt"

        help_text = help_file.read_text(
            encoding="utf-8-sig", errors="replace"
        )

        options = set(re.findall(
            r"(?m)^\s*--([\w.]+)", help_text
        ))

        missing = needed - options

        require(
            not missing,
            f"{command}: missing expected options {sorted(missing)}",
        )

        all_options[command] = sorted(options)

        mask_options[command] = sorted(
            name for name in options
            if "mask" in name.lower()
        )

        print(
            f"{command}: PASS | options={len(options)}"
        )

        print("  Mask-related options:", mask_options[command])

    resources = read_json(out / "resources.json")

    gpu_text = (out / "gpu.csv").read_text(
        encoding="utf-8-sig", errors="replace"
    )

    require(
        "RTX 4050" in gpu_text,
        "Expected NVIDIA GPU not identified",
    )

    warnings = []

    if resources["FreeDiskGiB"] < 15:
        warnings.append("Less than 15 GiB free disk space")

    if resources["FreeRAMGiB"] < 6:
        warnings.append("Less than 6 GiB available system RAM")

    cuda_confirmed = any(
        re.search(r"\bwith CUDA\b", s, re.I)
        for s in cuda_lines
    )

    if not cuda_confirmed:
        warnings.append(
            "Explicit CUDA build evidence requires manual banner review"
        )

    return {
        "colmap_path": (
            out / "colmap_path.txt"
        ).read_text(encoding="utf-8-sig").strip(),
        "pycolmap_version": pc.__version__,
        "pycolmap_has_cuda": bool(pc.has_cuda),
        "cli_cuda_banner_lines": cuda_lines,
        "explicit_cuda_banner_confirmed": cuda_confirmed,
        "actual_patchmatch_execution": "NOT_RUN",
        "resources": resources,
        "gpu_information": gpu_text,
        "options": all_options,
        "mask_options": mask_options,
        "warnings": warnings,
    }


def verify_provenance():
    print("\n===== LEVEL 13 PROVENANCE =====")

    audit = read_json(checked(AUDIT, AUDIT_HASH))

    require(
        audit["stage"] == "13.5"
        and audit["status"] == "PASS"
        and audit["object"] == "Buddha-S01",
        "Invalid Level 13 audit",
    )

    expected = {
        "transformations_verified": 5,
        "original_binary_files_verified": 15,
        "generated_artifacts_verified": 37,
        "point_transformation_checks": 132011,
        "observation_transformation_checks": 666686,
        "direct_projection_samples": 656,
        "points_removed": 0,
    }

    for key, value in expected.items():
        require(audit[key] == value, f"Audit mismatch: {key}")

    require(
        audit["original_models_unchanged"]
        and audit["normalized_models_unchanged"],
        "Model preservation audit failed",
    )

    require(
        audit["source_summaries"] == {
            relative(p): digest
            for p, digest in L13_PINS.items()
        },
        "Level 13 source summary pins differ",
    )

    count = verify_artifacts()

    verify_metadata()
    manifest = load_manifest()
    verify_model_files(manifest)

    normal = read_json(NORMALIZATION)

    checked(
        ROOT / normal["config_path"],
        normal["config_sha256"],
    )

    checked(
        ROOT / normal["source_inputs"],
        normal["source_inputs_sha256"],
    )

    print("Level 13 independent audit: PASS")
    print("Original binary fingerprints:", len(manifest))
    print("Generated artifact fingerprints:", count)

    return manifest, normal


def verify_model(branch, path, inventory):
    require(
        {p.name for p in path.glob("*.bin")} == REQUIRED_FILES,
        f"Unexpected model file set: {path}",
    )

    rec = pc.Reconstruction(str(path))

    require(rec.is_valid(), f"Invalid reconstruction: {path}")

    counts = {
        "registered_images": int(rec.num_reg_images()),
        "sparse_points": int(rec.num_points3D()),
        "observations": int(rec.compute_num_observations()),
    }

    for key, value in counts.items():
        require(
            value == BRANCHES[branch][key],
            f"{branch}: {key} mismatch: {value}",
        )

    ids = set(rec.reg_image_ids())

    require(
        ids == set(inventory),
        f"Registered image identity mismatch: {branch}",
    )

    camera_models = Counter()

    for i in ids:
        image = rec.images[i]
        camera = rec.cameras[image.camera_id]
        row = inventory[i]

        require(
            image.name == row["working_name"],
            f"Image name mismatch: {i}",
        )

        require(
            (camera.width, camera.height)
            == (row["width"], row["height"]),
            f"Camera grid mismatch: {image.name}",
        )

        require(
            np.isfinite(camera.params).all(),
            f"Nonfinite camera parameters: {image.name}",
        )

        require(
            np.isfinite(image.projection_center()).all(),
            f"Nonfinite camera center: {image.name}",
        )

        camera_models[str(camera.model)] += 1

    require(
        all(
            np.isfinite(p.xyz).all()
            for p in rec.points3D.values()
        ),
        f"Nonfinite point coordinates: {branch}",
    )

    print(
        f"{branch}: PASS | images={counts['registered_images']} "
        f"| points={counts['sparse_points']} "
        f"| observations={counts['observations']}"
    )

    return {
        **counts,
        "path": relative(path),
        "camera_models": dict(camera_models),
        "binary_sha256": {
            p.name: sha256(p)
            for p in sorted(path.glob("*.bin"))
        },
    }


def verify_images(inventory):
    print("\n===== IMAGE AND MASK VERIFICATION =====")

    checked(CATALOG, CATALOG_HASH)
    checked(MASK_RUN / "run.json", MASK_RUN_HASH)

    # Existing Level 2 verifier checks the catalog, mask manifest,
    # PNG hashes, image dimensions and binary mask values.
    mask_report = verify_masks(ROOT, MASK_RUN)
    print(mask_report)

    with (MASK_RUN / "mask_manifest.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        mask_rows = {
            row["image_id"]: row
            for row in csv.DictReader(f)
        }

    with closing(sqlite3.connect(
        CATALOG.as_uri() + "?mode=ro&immutable=1",
        uri=True
    )) as db:
        db.row_factory = sqlite3.Row

        catalog_rows = {
            r["image_id"]: dict(r)
            for r in db.execute(
                """
                SELECT image_id, preview_id, ring,
                       raw_path, raw_sha256
                FROM images
                WHERE session_id = 'Buddha-S01'
                """
            )
        }

    require(
        len(mask_rows) == len(catalog_rows) == 96,
        "Unexpected catalog or mask inventory size",
    )

    rows = []

    for n, (i, row) in enumerate(
        sorted(inventory.items()), 1
    ):
        uid = row["project_image_id"]

        cat = catalog_rows[uid]
        mask = mask_rows[uid]

        png = checked(
            ROOT / row["png_path"],
            row["png_sha256"],
        )

        mask_path = checked(
            ROOT / row["mask_path"],
            row["mask_sha256"],
        )

        raw = checked(
            ROOT / cat["raw_path"],
            cat["raw_sha256"],
        )

        require(
            png.relative_to(IMAGE_ROOT.resolve()).as_posix()
            == row["working_name"],
            "Incorrect mapper-relative working image path",
        )

        require(
            mask_path == (MASK_RUN / mask["mask_path"]).resolve()
            and row["mask_sha256"] == mask["mask_sha256"]
            and row["png_sha256"] == mask["sha256"],
            f"Mask provenance differs: {uid}",
        )

        require(
            cat["ring"] == row["ring"] == mask["ring"],
            f"Ring identity differs: {uid}",
        )

        rows.append({
            **row,
            "raw_path": relative(raw),
            "raw_sha256": cat["raw_sha256"],
            "preview_id": cat["preview_id"],
            "mask_review_status": mask["review_status"],
            "mask_review_flags": mask["review_flags"],
        })

        if n % 12 == 0 or n == 96:
            print(f"Photograph and mask hashes: {n}/96", flush=True)

    require(
        len({r["raw_path"] for r in rows}) == 96,
        "Duplicate original photograph path",
    )

    flagged = sum(bool(r["mask_review_flags"]) for r in rows)

    return rows, flagged, mask_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    out = parser.parse_args().run_dir.resolve()

    require(
        out.parent == RUNS.resolve()
        and out.name.startswith("dense-inputs-")
        and out.is_dir(),
        "Use a fresh runs/dense-inputs-* directory",
    )

    require(
        not (out / "summary.json").exists(),
        "Verification run already completed",
    )

    print("===== AAKRITI LEVEL 14.1 =====")

    environment = verify_environment(out)
    manifest, normalization = verify_provenance()
    inventory = load_inventory()

    print("\n===== DENSE INPUT MODELS =====")

    models = {}

    for branch in ("hybrid", "learned"):
        normalized = ROOT / (
            normalization["branches"][branch]["normalized_model"]
        )

        original = (
            RUNS / BRANCHES[branch]["run"] / "sparse" / "0"
        )

        models[f"{branch}_normalized"] = verify_model(
            branch, normalized, inventory
        )

        models[f"{branch}_original"] = verify_model(
            branch, original, inventory
        )

    rows, flagged, mask_report = verify_images(inventory)

    save_json(out / "dense_image_inventory.json", rows)

    (out / "mask_verification.txt").write_text(
        mask_report, encoding="utf-8"
    )

    # Recheck model bytes after all read operations.
    verify_model_files(manifest)
    verify_artifacts()

    status = (
        "PASS"
        if environment["explicit_cuda_banner_confirmed"]
        else "REVIEW_REQUIRED"
    )

    summary = {
        "stage": "14.1",
        "status": status,
        "object": "Buddha-S01",
        "created_at": datetime.now().astimezone().isoformat(),
        "source_audit": relative(AUDIT),
        "source_audit_sha256": AUDIT_HASH,
        "source_normalization_sha256": L13_PINS[NORMALIZATION],
        "source_inventory_image_root": relative(IMAGE_ROOT),
        "primary_model": models["hybrid_normalized"]["path"],
        "fallback_model": models["hybrid_original"]["path"],
        "comparison_model": models["learned_normalized"]["path"],
        "models": models,
        "original_binary_files_verified": len(manifest),
        "generated_artifacts_verified": 37,
        "working_images_verified": len(rows),
        "original_photographs_verified": len(rows),
        "masks_verified": len(rows),
        "mask_review_flagged": flagged,
        "mask_visual_approval": "PENDING",
        "environment": environment,
        "original_models_unchanged": True,
        "dense_reconstruction": "NOT_RUN",
        "absolute_geometric_accuracy": "NOT_ESTABLISHED",
        "verifier_sha256": sha256(Path(__file__)),
        "output_sha256": {
            p.name: sha256(p)
            for p in sorted(out.iterdir())
            if p.is_file()
        },
    }

    path = out / "summary.json"
    save_json(path, summary)

    print(f"\n===== LEVEL 14.1 PREFLIGHT: {status} =====")
    print("Original model binaries: 15/15")
    print("Level 13 generated artifacts: 37/37")
    print("Dense candidate models inspected:", len(models))
    print("Working photographs:", len(rows))
    print("Original photographs:", len(rows))
    print("Masks:", len(rows))
    print("Mask review flagged:", flagged)
    print("Mask visual approval: PENDING")
    print("Original models unchanged: PASS")
    print("Dense reconstruction: NOT_RUN")
    print("Environment warnings:", environment["warnings"])
    print("Primary model:", summary["primary_model"])
    print("Run:", relative(out))
    print("Summary SHA256:", sha256(path))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print(
            "\n===== LEVEL 14.1 PREFLIGHT: FAIL =====",
            file=sys.stderr,
        )
        raise
