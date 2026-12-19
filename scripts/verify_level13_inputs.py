"""Aakriti Level 13.1: read-only input and API compatibility checkpoint."""
import json
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pycolmap as pc

# Reuse the actual Level 12 helpers; importing does not run its main().
from verify_level12_inputs import (
    ROOT, RUNS, BRANCHES, PINS, REQUIRED_FILES,
    require, sha256, relative, read_json, verify_metadata,
    load_inventory, load_audit, load_manifest, verify_model_files,
)

AUDIT = RUNS / "sparse-quality-audit-20261219-102922-654474" / "summary.json"
AUDIT_HASH = "ccec1052ca1613887d88083ba1cfbd588df2d89fbcc3c9e4a0556b884d8d523a"
INPUTS = RUNS / "sparse-quality-inputs-20261219-101219-364760" / "summary.json"
INPUTS_HASH = "6e5ef39bda91442e4db27bd32d65e5cfc108a0f3a8dd00a0b66316712491baac"
EXPECTED_RINGS = {
    "sift": {"bottom": 0, "mid": 12, "top": 8},
    "learned": {"bottom": 35, "mid": 33, "top": 28},
    "hybrid": {"bottom": 35, "mid": 33, "top": 28},
}


def verify_provenance():
    require(AUDIT.is_file() and sha256(AUDIT) == AUDIT_HASH,
            "Pinned Level 12.7 audit missing or changed")
    audit = read_json(AUDIT)
    require(audit["stage"] == "12.7" and audit["status"] == "PASS"
            and audit["object"] == "Buddha-S01", "Invalid audit")
    require(audit["binary_files_verified"] == 15
            and audit["artifacts_verified"] == 75
            and audit["plots_decoded"] == 10
            and audit["original_models_unchanged"] is True
            and audit["points_removed"] == 0, "Audit counts mismatch")
    require(set(audit["branches"]) == set(BRANCHES), "Audit branches mismatch")
    pins = audit["source_summaries"]
    require(len(pins) == 6 and pins.get(relative(INPUTS)) == INPUTS_HASH,
            "Level 12 summary provenance mismatch")
    stages = set()
    for rel, digest in pins.items():
        p = ROOT / rel
        require(p.resolve().is_relative_to(RUNS.resolve())
                and p.name == "summary.json", "Unexpected summary path")
        require(p.is_file() and sha256(p) == digest, f"Summary changed: {rel}")
        data = read_json(p)
        require(data["status"] == "PASS", f"Summary not PASS: {rel}")
        stages.add(data["stage"])
    require(stages == {f"12.{n}" for n in range(1, 7)}, "Stage coverage mismatch")
    for branch, expected in BRANCHES.items():
        row = audit["branches"][branch]
        require(row["status"] == "PASS", f"Audit branch failed: {branch}")
        for key in ("registered_images", "sparse_points", "observations"):
            require(row[key] == expected[key], f"Audit mismatch: {branch}/{key}")
    print("Level 12.7 audit and six source summaries: PASS")
    return pins


def check_api():
    require(pc.__version__ == "4.2.1", f"Unexpected PyCOLMAP: {pc.__version__}")
    matrix = np.array([[0., -2., 0., 1.],
                       [2., 0., 0., 3.],
                       [0., 0., 2., -4.]])
    sim = pc.Sim3d(matrix)
    def homogeneous(m):
        return np.vstack((m, [0., 0., 0., 1.]))
    require(np.allclose(sim.matrix(), matrix, atol=1e-12, rtol=0),
            "Sim3d constructor/matrix mismatch")
    require(np.allclose(homogeneous(sim.inverse().matrix()) @
                        homogeneous(sim.matrix()), np.eye(4), atol=1e-12, rtol=0),
            "Sim3d inverse mismatch")
    empty = pc.Reconstruction()
    empty.transform(sim)
    require(callable(empty.write), "Reconstruction.write unavailable")
    print(f"PyCOLMAP {pc.__version__}; CUDA={pc.has_cuda}")
    print("Sim3d matrix/inverse and empty-model transform smoke test: PASS")


def inspect_branch(branch, inventory):
    expected = BRANCHES[branch]
    path = RUNS / expected["run"] / "sparse" / "0"
    require({p.name for p in path.glob("*.bin") if p.is_file()} == REQUIRED_FILES,
            f"Unexpected binary file set: {branch}")
    rec = pc.Reconstruction(str(path))
    require(rec.is_valid(), f"Invalid reconstruction: {branch}")
    counts = dict(registered_images=rec.num_reg_images(),
                  sparse_points=rec.num_points3D(),
                  observations=rec.compute_num_observations())
    for key, value in counts.items():
        require(value == expected[key], f"{branch}/{key}: {value}")
    ids = sorted(int(i) for i in rec.reg_image_ids())
    require(len(set(ids)) == len(ids) == counts["registered_images"],
            f"Duplicate or missing registered IDs: {branch}")
    rings = Counter()
    names = []
    for i in ids:
        require(i in inventory, f"Unknown image ID: {i}")
        image = rec.images[i]
        row = inventory[i]
        camera = rec.cameras[image.camera_id]
        require(image.name == row["working_name"], f"Name mismatch: {i}")
        require((camera.width, camera.height) == (row["width"], row["height"]),
                f"Dimensions mismatch: {i}")
        require(np.isfinite(camera.params).all(), f"Nonfinite intrinsics: {i}")
        pose = image.cam_from_world()
        R = np.asarray(pose.rotation.matrix(), dtype=float)
        t = np.asarray(pose.translation, dtype=float).reshape(3)
        C = np.asarray(image.projection_center(), dtype=float).reshape(3)
        require(all(np.isfinite(x).all() for x in (R, t, C)),
                f"Nonfinite pose: {i}")
        require(R.shape == (3, 3)
                and np.allclose(R @ R.T, np.eye(3), atol=1e-8, rtol=0)
                and np.isclose(np.linalg.det(R), 1., atol=1e-8, rtol=0)
                and np.allclose(C, -R.T @ t, atol=1e-8, rtol=1e-8),
                f"Inconsistent pose: {i}")
        rings[row["ring"]] += 1
        names.append(image.name)
    rings = {r: rings[r] for r in ("bottom", "mid", "top")}
    require(rings == EXPECTED_RINGS[branch], f"Ring coverage mismatch: {branch}")
    require(len(set(names)) == len(ids), f"Duplicate image names: {branch}")
    require(all(np.isfinite(rec.points3D[i].xyz).all() for i in rec.points3D.keys()),
            f"Nonfinite sparse point: {branch}")
    print(f"{branch.upper()}: PASS | images={len(ids)} | "
          f"points={counts['sparse_points']} | observations={counts['observations']} "
          f"| rings={rings}")
    return dict(**counts, model_path=relative(path), registered_image_ids=ids,
                registered_image_names=names, ring_counts=rings, status="PASS")


def main():
    print("===== LEVEL 13.1 INPUT VERIFICATION =====")
    check_api()
    pins = verify_provenance()
    verify_metadata()
    inventory = load_inventory()
    load_audit()
    manifest = load_manifest()
    verify_model_files(manifest)
    previous = read_json(INPUTS)
    expected_manifest = {r["path"]: (r["bytes"], r["sha256"])
                         for r in previous["model_manifest"]}
    current_manifest = {r["path"]: (r["bytes"], r["sha256"])
                        for r in manifest.values()}
    require(len(previous["model_manifest"]) == 15
            and expected_manifest == current_manifest,
            "Level 11 and Level 12 model fingerprints disagree")
    print("Original model fingerprints: 15/15 PASS")
    branches = {b: inspect_branch(b, inventory) for b in BRANCHES}
    overlaps = {}
    for a, b in combinations(branches, 2):
        common = sorted(set(branches[a]["registered_image_names"]) &
                        set(branches[b]["registered_image_names"]))
        expected = 96 if {a, b} == {"learned", "hybrid"} else 20
        require(len(common) == expected, f"Unexpected camera overlap: {a}/{b}")
        overlaps[f"{a}__{b}"] = {"count": len(common), "image_names": common}
        print(f"Common registered cameras {a}/{b}: {len(common)}")
    # Recheck original input bytes after all model reads.
    verify_model_files(manifest)
    verify_metadata()
    require(sha256(AUDIT) == AUDIT_HASH, "Audit changed during verification")
    for rel, digest in pins.items():
        require(sha256(ROOT / rel) == digest, f"Summary changed: {rel}")
    out = RUNS / ("alignment-inputs-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(exist_ok=False)
    summary = {
        "stage": "13.1", "status": "PASS", "object": "Buddha-S01",
        "created_at": datetime.now().astimezone().isoformat(),
        "pycolmap_version": pc.__version__, "pycolmap_has_cuda": bool(pc.has_cuda),
        "api_smoke_test": "PASS",
        "source_audit": relative(AUDIT), "source_audit_sha256": AUDIT_HASH,
        "source_summaries": pins,
        "source_metadata": {relative(p): h for p, h in PINS.items()},
        "verifier_sha256": sha256(Path(__file__)),
        "reused_helper_sha256": sha256(Path(__file__).with_name("verify_level12_inputs.py")),
        "binary_files_verified": len(manifest), "model_manifest": list(manifest.values()),
        "input_images": len(inventory), "branches": branches, "camera_overlaps": overlaps,
        "original_models_unchanged": True, "points_removed": 0,
        "normalization": "NOT_RUN", "cross_branch_alignment": "NOT_RUN",
        "metric_scale": "NOT_ESTABLISHED"
    }
    target = out / "summary.json"
    with target.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    print("\n===== LEVEL 13.1 INPUT VERIFICATION: PASS =====")
    print("Models:", len(branches))
    print("Binary files:", len(manifest))
    for key in ("registered_images", "sparse_points", "observations"):
        print(f"Total {key}:", sum(r[key] for r in branches.values()))
    print("Original models unchanged: PASS")
    print("Points removed: 0")
    print("Normalization: NOT_RUN")
    print("Run:", relative(out))
    print("Summary SHA256:", sha256(target))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n===== LEVEL 13.1 INPUT VERIFICATION: FAIL =====")
        raise
