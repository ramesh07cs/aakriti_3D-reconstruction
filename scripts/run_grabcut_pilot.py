"""Run a timestamped, read-only-input GrabCut pilot from the Level 2 manifest."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aakriti.catalog import sha
from aakriti.segmentation_grabcut import (
    describe_mask, grabcut_mask, overlay_background, preview_box_to_full,
    select_box, validate_box,
)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def self_test():
    # Synthetic illustration, not an artifact accuracy measurement.
    rgb = np.full((160, 200, 3), (35, 90, 65), dtype=np.uint8)
    rgb[40:120, 60:140] = (220, 155, 70)
    box = (45, 25, 155, 135)
    mask, _ = grabcut_mask(rgb, box)
    assert mask.shape == rgb.shape[:2]
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) == {0, 255}
    assert mask[80, 100] == 255 and mask[0, 0] == 0
    assert describe_mask(mask)["components"] >= 1
    assert overlay_background(rgb, mask).shape == rgb.shape
    assert preview_box_to_full((10, 20, 50, 60), (100, 100), (200, 200)) == (20, 40, 120, 160)
    assert preview_box_to_full((0, 10, 60, 90), (100, 100), (200, 200)) == (0, 20, 120, 200)
    print(f"OpenCV: {cv2.__version__}")
    print("PASS - synthetic GrabCut, binary mask, alignment and preview mapping.")


def make_review(rows, destination):
    """Original and red background overlay, four images per ring."""
    cell_w, cell_h = 560, 380
    for ring in sorted({row["ring"] for row in rows}):
        group = [row for row in rows if row["ring"] == ring]
        sheet = Image.new("RGB", (2 * cell_w, ((len(group) + 1) // 2) * cell_h + 40), "#20242a")
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 12), f"{ring.upper()} | Original (left) / excluded pixels in red (right)", fill="white")
        for i, row in enumerate(group):
            x = (i % 2) * cell_w
            y = 40 + (i // 2) * cell_h
            draw.text((x + 10, y + 8), f"{row['preview_id']} | FG {row['foreground_percent']:.1f}% | {row['components']} component(s)", fill="white")
            for j, file in enumerate((ROOT / row["png_path"], destination / row["overlay_path"])):
                with Image.open(file) as im:
                    thumb = im.convert("RGB")
                    thumb.thumbnail((cell_w // 2 - 14, cell_h - 42), Image.Resampling.LANCZOS)
                    left = x + j * (cell_w // 2) + (cell_w // 2 - thumb.width) // 2
                    sheet.paste(thumb, (left, y + 32 + (cell_h - 42 - thumb.height) // 2))
        sheet.save(destination / f"review_{ring}.jpg", quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, help="Path to pilot_manifest.csv")
    parser.add_argument("--prompts", type=Path, help="Replay boxes from previous prompts.json")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--preview-edge", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.pilot is None:
        parser.error("--pilot is required")

    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8-sig"))
    grab_cfg = cfg.get("segmentation", {}).get("grabcut", {})
    iterations = args.iterations if args.iterations is not None else int(grab_cfg.get("iterations", 3))
    preview_edge = args.preview_edge if args.preview_edge is not None else int(grab_cfg.get("preview_edge", 760))
    seed = args.seed if args.seed is not None else int(grab_cfg.get("seed", 42))
    if not 1 <= iterations <= 20 or not 320 <= preview_edge <= 1600 or not 0 <= seed <= 2147483647:
        raise ValueError("Invalid iteration count, preview edge or seed.")
    manifest = args.pilot.resolve()
    processed_root = (ROOT / cfg["processed_folder"]).resolve()
    if not processed_root.is_relative_to(ROOT):
        raise ValueError("Processed folder must be inside the project.")
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    required = {"image_id", "preview_id", "ring", "png_path", "width", "height", "sha256"}
    if not rows or required - rows[0].keys():
        raise ValueError("Missing pilot manifest rows or columns.")
    if len({r["image_id"] for r in rows}) != len(rows) or len({r["preview_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate pilot identities.")
    # Verify all source files before starting interactive work.
    files = {}
    for row in rows:
        path = (ROOT / row["png_path"]).resolve()
        if Path(row["png_path"]).is_absolute() or not path.is_relative_to(processed_root):
            raise ValueError(f"Unsafe working path: {row['png_path']}")
        if not path.is_file() or sha(path) != row["sha256"]:
            raise ValueError(f"Missing or modified image: {path}")
        # Preview IDs/rings are used as filenames.
        if any(not s or not all(c.isascii() and (c.isalnum() or c in "-_") for c in s)
               for s in (row["ring"], row["preview_id"])):
            raise ValueError("Invalid preview identifier or ring.")
        files[row["image_id"]] = path
    if len(set(files.values())) != len(files):
        raise ValueError("Duplicate resolved working paths.")

    previous = {}
    if args.prompts:
        previous = json.loads(args.prompts.read_text(encoding="utf-8"))["images"]
    now = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest = ROOT / "runs" / f"segmentation-grabcut-{now}"
    dest.mkdir(parents=True, exist_ok=False)
    for directory in ("masks", "overlays"):
        (dest / directory).mkdir()
    run = {
        "method": "OpenCV GrabCut", "opencv_version": cv2.__version__, "numpy_version": np.__version__,
        "source_manifest": manifest.relative_to(ROOT).as_posix() if manifest.is_relative_to(ROOT) else str(manifest),
        "source_manifest_sha256": sha(manifest), "source_config_sha256": sha(ROOT / "config.json"),
        "runner_sha256": sha(Path(__file__)),
        "module_sha256": sha(ROOT / "src/aakriti/segmentation_grabcut.py"),
        "iterations": iterations, "preview_edge": preview_edge, "seed": seed,
        "expected_images": len(rows), "completed_images": 0, "status": "running",
    }
    write_json(dest / "run.json", run)
    prompts = {"coordinate_convention": "full-resolution pixel XYXY, right/bottom exclusive", "images": {}}
    write_json(dest / "prompts.json", prompts)
    results = []
    print(f"Run folder: {dest}", flush=True)

    try:
        for i, row in enumerate(rows, 1):
            uid, preview_id = row["image_id"], row["preview_id"]
            path = files[uid]
            with Image.open(path) as im:
                if im.format != "PNG" or im.mode != "RGB" or im.size != (int(row["width"]), int(row["height"])):
                    raise ValueError(f"Working PNG format, mode or size mismatch: {path}")
                rgb = np.array(im)
            print(f"\n[{i}/{len(rows)}] {preview_id}", flush=True)
            if uid in previous:
                entry = previous[uid]
                if entry["source_sha256"] != row["sha256"] or entry["size"] != [rgb.shape[1], rgb.shape[0]]:
                    raise ValueError(f"Prompt belongs to another image: {preview_id}")
                box = validate_box(entry["box"], rgb.shape[1], rgb.shape[0])
            else:
                box = select_box(rgb, preview_id, preview_edge)
                if box is None:
                    raise KeyboardInterrupt("Prompt selection cancelled")
            prompts["images"][uid] = {
                "preview_id": preview_id, "source_sha256": row["sha256"],
                "size": [rgb.shape[1], rgb.shape[0]], "box": list(box),
            }
            write_json(dest / "prompts.json", prompts)
            mask, elapsed = grabcut_mask(rgb, box, iterations=iterations, seed=seed)
            info = describe_mask(mask)
            if mask.shape != rgb.shape[:2]:
                raise ValueError("Mask dimensions mismatch.")
            # Mirror the processed image tree, appending .png to the image name.
            relative = path.relative_to(processed_root)
            mask_path = dest / "masks" / relative.parent / (relative.name + ".png")
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask).save(mask_path, format="PNG")
            with Image.open(mask_path) as saved:
                if saved.mode != "L" or saved.size != (rgb.shape[1], rgb.shape[0]) or not np.array_equal(np.array(saved), mask):
                    raise ValueError("Saved mask verification failed.")
            overlay_path = dest / "overlays" / f"{preview_id}.jpg"
            Image.fromarray(overlay_background(rgb, mask)).save(overlay_path, quality=95)
            result = {
                **row,
                "mask_path": mask_path.relative_to(dest).as_posix(),
                "overlay_path": overlay_path.relative_to(dest).as_posix(),
                "mask_sha256": sha(mask_path),
                "bbox_xyxy": json.dumps(list(box)),
                "seconds": round(elapsed, 4),
                **info,
                "review_status": "PENDING",
            }
            results.append(result)
            # Keep a trace after every completed image, even if interrupted.
            with (dest / "results.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)
            run["completed_images"] = len(results)
            write_json(dest / "run.json", run)
            print(f"{preview_id} | FG {info['foreground_percent']:.1f}% | components {info['components']} | {elapsed:.2f}s", flush=True)
    except KeyboardInterrupt:
        run["status"] = "incomplete"
        print("\nCANCELLED - completed masks and prompts are preserved.", flush=True)
    except Exception as exc:
        run["status"] = "failed"
        run["error"] = str(exc)
        raise
    else:
        run["status"] = "generated_pending_review"
    finally:
        run["completed_images"] = len(results)
        run["degenerate_masks"] = sum(bool(row["degenerate"]) for row in results)
        write_json(dest / "run.json", run)
        if results:
            make_review(results, dest)
    print(f"Generated: {len(results)}/{len(rows)}")
    print(f"Degenerate masks: {run['degenerate_masks']}")
    print(f"Run folder: {dest}")
    if run["status"] == "generated_pending_review":
        print("PASS - masks generated and checked; visual quality review PENDING.")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
