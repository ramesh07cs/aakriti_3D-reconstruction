"""Read-only verification of the selected Level 2 run; optional provenance record."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CATALOG_DIGEST = "bbe8447b96e3ddd30bf3e1b8d674185103e42080a9ec5edf24b92f3e0eb8a955"
EXPECTED_RINGS = {"bottom": 35, "mid": 33, "top": 28}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def child(base, relative):
    p = Path(relative)
    check(not p.is_absolute(), f"Expected relative path: {p}")
    p = (base / p).resolve()
    check(p.is_relative_to(base) and p.is_file(), f"Missing or unsafe file: {p}")
    return p


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify(root, dest):
    root, dest = root.resolve(), dest.resolve()
    check(dest.is_relative_to(root / "runs") and dest.is_dir(), "Select a run under runs/")
    run = read_json(child(dest, "run.json"))
    check(run["status"] == "generated_pending_review", "Unexpected run status")
    check(run["object"] == "Buddha" and run["model"] == "u2net", "Unexpected object/model")
    check(run["expected_images"] == run["completed_images"] == 96, "Incomplete run")

    catalog = child(root, run["catalog"])
    catalog_hash = sha(catalog)
    check(catalog_hash == run["catalog_sha256"] == CATALOG_DIGEST, "Catalog digest mismatch")
    for filename, key in [
        ("input_manifest.csv", "input_manifest_sha256"),
        ("mask_manifest.csv", "mask_manifest_sha256"),
        ("summary.json", "summary_sha256"),
        ("worker_run.json", "worker_run_sha256"),
        ("worker_results.csv", "worker_results_sha256"),
    ]:
        check(sha(child(dest, filename)) == run[key], f"Digest mismatch: {filename}")
    summary = read_json(child(dest, "summary.json"))
    worker = read_json(child(dest, "worker_run.json"))
    check(summary["generated"] == summary["foreground_quality_records"] == 96, "Incomplete summary")
    check(summary["degenerate_masks"] == summary["automatically_rejected"] == 0, "Unexpected rejection/degenerate masks")
    check(summary["ring_counts"] == EXPECTED_RINGS, "Summary ring mismatch")
    check(worker["status"] == "generated" and worker["completed_images"] == 96, "Incomplete worker")
    check(worker["model"] == run["model"] and worker["threshold"] == run["threshold"], "Worker configuration mismatch")

    with closing(sqlite3.connect(catalog.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        check(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "Catalog integrity check failed")
        check(not db.execute("PRAGMA foreign_key_check").fetchall(), "Foreign key violations")
        catalog_rows = {
            r["image_id"]: dict(r)
            for r in db.execute("""
                SELECT w.image_id,w.preview_id,w.ring,w.png_path,w.width,w.height,p.sha256
                FROM working_images w JOIN processed p USING(image_id)
                JOIN images i USING(image_id) JOIN sessions s ON i.session_id=s.session_id
                JOIN objects o ON s.object_id=o.object_id WHERE o.object_id='Buddha'
            """)
        }
    with child(dest, "mask_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = {r["image_id"] for r in rows}
    check(len(rows) == len(ids) == len(catalog_rows) == 96 and ids == catalog_rows.keys(), "Catalog/manifest ID mismatch")
    check(dict(Counter(r["ring"] for r in rows)) == EXPECTED_RINGS, "Manifest ring mismatch")
    masks = set()
    flags = Counter()
    flagged = 0
    for r in rows:
        ref = catalog_rows[r["image_id"]]
        for key in ("preview_id", "ring", "png_path", "width", "height", "sha256"):
            check(str(ref[key]) == str(r[key]), f"Catalog disagreement {r['preview_id']}: {key}")
        size = (int(r["width"]), int(r["height"]))
        image = child(root, r["png_path"])
        mask = child(dest, r["mask_path"])
        check(mask.is_relative_to(dest / "masks") and mask not in masks, f"Unsafe/duplicate mask {mask}")
        masks.add(mask)
        check(sha(image) == r["sha256"], f"Working image changed: {image}")
        check(sha(mask) == r["mask_sha256"], f"Mask changed: {mask}")
        with Image.open(image) as im:
            check(im.format == "PNG" and im.mode == "RGB" and im.size == size, f"Image grid mismatch {image}")
            im.load()
        with Image.open(mask) as im:
            check(im.format == "PNG" and im.mode == "L" and im.size == size, f"Mask grid mismatch {mask}")
            hist = im.histogram()
            check(hist[0] > 0 and hist[255] > 0 and not any(hist[1:255]), f"Invalid/degenerate binary mask: {mask}")
        row_flags = [flag for flag in r["review_flags"].split(";") if flag]
        flags.update(row_flags)
        flagged += bool(row_flags)
    check(flagged == summary["flagged_images"] and dict(flags) == summary["flag_counts"], "Review flag mismatch")

    evidence = [
        "# Aakriti — Pinned Level 2 run", "",
        "**Local technical checks: PASS. Provisional mask use only; visual approval is not established.**", "",
        f"- Run: `{dest.relative_to(root).as_posix()}`",
        f"- Run status: `{run['status']}`",
        f"- Run JSON SHA-256: `{sha(dest / 'run.json')}`",
        f"- Catalog: `{catalog.relative_to(root).as_posix()}`",
        f"- Catalog SHA-256: `{catalog_hash}`",
        f"- Mask manifest SHA-256: `{run['mask_manifest_sha256']}`",
        f"- Summary SHA-256: `{run['summary_sha256']}`",
        f"- Worker run SHA-256: `{run['worker_run_sha256']}`",
        f"- Images and masks with matching hashes, dimensions and valid binary masks: {len(rows)}",
        f"- Rings: {EXPECTED_RINGS}",
        f"- Review-flagged images: {flagged}; flags: {dict(sorted(flags.items()))}",
        f"- Source visual review status: {summary['visual_review']}",
        f"- Model: {worker['model']}; threshold: {worker['threshold']}",
        f"- Rembg: {worker['rembg_version']}; ONNX Runtime: {worker['onnxruntime_version']}",
        f"- Active providers: {worker['providers']}",
        f"- Weights SHA-256: {worker['checkpoint_sha256']}",
        f"- Mean inference seconds/image: {summary['mean_inference_seconds']:.5f}",
        f"- Repeated pilot agreement: {summary['pilot_pixel_identical']}/{summary['pilot_retested']}; minimum repeat IoU {summary['pilot_min_agreement_iou']}",
        "", "This record pins the supplied run but does not establish mask accuracy, final visual approval or downstream SfM success.",
    ]
    return "\n".join(evidence) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help="Explicit full Level 2 run directory")
    ap.add_argument("--record", action="store_true", help="Save a provenance-only docs/LEVEL_2_RUN.md")
    args = ap.parse_args()
    report = verify(ROOT, args.run)
    if args.record:
        path = ROOT / "docs" / "LEVEL_2_RUN.md"
        if path.exists():
            check(path.read_text(encoding="utf-8") == report, f"Different checkpoint already exists: {path}; review rather than overwrite.")
        else:
            with path.open("x", encoding="utf-8") as f:
                f.write(report)
        print(f"Saved: {path}")
    print(report)


if __name__ == "__main__":
    main()
