"""Compare SAM ViT-B against the revised GrabCut pilot using identical prompts."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aakriti.catalog import sha
from aakriti.segmentation_grabcut import describe_mask, overlay_background, validate_box
from aakriti.segmentation_sam import SAMSegmenter, mask_agreement


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_mask(path, expected_size, expected_hash=None):
    if not path.is_file() or (expected_hash is not None and sha(path) != expected_hash):
        raise ValueError(f"Missing or changed mask: {path}")
    with Image.open(path) as im:
        if im.format != "PNG" or im.mode != "L" or im.size != expected_size:
            raise ValueError(f"Mask format or dimensions mismatch: {path}")
        mask = np.array(im)
    if not np.all((mask == 0) | (mask == 255)):
        raise ValueError(f"Non-binary mask: {path}")
    return mask


def thumb(image, canvas, x, y, width, height):
    im = Image.fromarray(image) if isinstance(image, np.ndarray) else image
    im = im.copy()
    im.thumbnail((width, height), Image.Resampling.LANCZOS)
    canvas.paste(im, (x + (width - im.width)//2, y + (height - im.height)//2))


def comparison_sheets(results, dest, old_run, processed_root):
    """Full pilot per ring: original, GrabCut, SAM; red pixels are excluded."""
    colw, rowh = 300, 385
    for ring in sorted({r["ring"] for r in results}):
        group = [r for r in results if r["ring"] == ring]
        canvas = Image.new("RGB", (colw * 3, 65 + rowh * len(group)), "#20242a")
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 10), f"{ring.upper()} | Red = excluded pixels | same box prompts", fill="white")
        for j, title in enumerate(("Original", "GrabCut", "SAM ViT-B")):
            draw.text((j * colw + 12, 38), title, fill="white")
        for i, row in enumerate(group):
            y = 65 + i * rowh
            similarity = row["mask_agreement_iou"]
            text = f"{row['preview_id']} | mask agreement {similarity:.3f}" if similarity is not None else f"{row['preview_id']} | agreement undefined"
            draw.text((10, y + 4), text, fill="white")
            path = (ROOT / row["png_path"]).resolve()
            if not path.is_relative_to(processed_root):
                raise ValueError("Image outside processed root.")
            with Image.open(path) as im:
                rgb = np.array(im.convert("RGB"))
            size = (rgb.shape[1], rgb.shape[0])
            a = read_mask(old_run / row["grabcut_mask_path"], size, row["grabcut_mask_sha256"])
            b = read_mask(dest / row["mask_path"], size, row["mask_sha256"])
            for j, img in enumerate((rgb, overlay_background(rgb, a), overlay_background(rgb, b))):
                thumb(img, canvas, j * colw + 7, y + 25, colw - 14, rowh - 35)
        canvas.save(dest / f"comparison_{ring}.jpg", quality=95)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grabcut-run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"])
    parser.add_argument("--multimask", action="store_true")
    args = parser.parse_args()

    cfg = read_json(ROOT / "config.json")
    sam_cfg = cfg.get("segmentation", {}).get("sam", {})
    checkpoint = (args.checkpoint or ROOT / sam_cfg.get("checkpoint", "weights/sam_vit_b_01ec64.pth")).resolve()
    device = args.device or sam_cfg.get("device", "cuda")
    if device not in ("cuda", "cpu"):
        raise ValueError("Device must be cuda or cpu.")
    multimask = args.multimask or bool(sam_cfg.get("multimask", False))
    processed_root = (ROOT / cfg["processed_folder"]).resolve()
    old_run = args.grabcut_run.resolve()
    if not old_run.is_relative_to((ROOT / "runs").resolve()) or not processed_root.is_relative_to(ROOT):
        raise ValueError("Expected project-relative run and processed data.")
    old = read_json(old_run / "run.json")
    if old.get("status") != "generated_pending_review" or old.get("completed_images") != 12:
        raise ValueError("Please select the completed corrected GrabCut pilot.")
    source = (ROOT / old["source_manifest"]).resolve()
    if not source.is_file() or sha(source) != old["source_manifest_sha256"]:
        raise ValueError("Pilot manifest changed.")
    rows = read_csv(source)
    prior_rows = read_csv(old_run / "results.csv")
    prior = {r["image_id"]: r for r in prior_rows}
    prompt_path = old_run / "prompts.json"
    prompts = read_json(prompt_path)
    entries = prompts["images"]
    ids = {r["image_id"] for r in rows}
    if len(rows) != 12 or len(ids) != len(prior_rows) or ids != prior.keys() or ids != entries.keys():
        raise ValueError("Pilot, GrabCut results and prompt identities disagree.")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    files = {}
    # Validate provenance and the saved comparison inputs before allocating the GPU.
    for row in rows:
        uid = row["image_id"]
        prev, entry = prior[uid], entries[uid]
        size = int(row["width"]), int(row["height"])
        box = validate_box(entry["box"], *size)
        if (entry["source_sha256"] != row["sha256"] or entry["size"] != list(size)
                or entry["preview_id"] != row["preview_id"] or prev["sha256"] != row["sha256"]
                or json.loads(prev["bbox_xyxy"]) != list(box)):
            raise ValueError(f"Input/prompt mismatch: {row['preview_id']}")
        path = (ROOT / row["png_path"]).resolve()
        if Path(row["png_path"]).is_absolute() or not path.is_relative_to(processed_root) or not path.is_file() or sha(path) != row["sha256"]:
            raise ValueError(f"Image missing or modified: {path}")
        old_mask = (old_run / prev["mask_path"]).resolve()
        if not old_mask.is_relative_to(old_run / "masks"):
            raise ValueError("Invalid GrabCut mask path.")
        read_mask(old_mask, size, prev["mask_sha256"])
        for key in ("ring", "preview_id"):
            s = row[key]
            if not s or not all(c.isascii() and (c.isalnum() or c in "-_") for c in s):
                raise ValueError(f"Unsafe {key}: {s}")
        files[uid] = path

    dest = ROOT / "runs" / ("segmentation-sam-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "masks").mkdir()
    (dest / "overlays").mkdir()
    # Package provenance from pip's direct_url.json for git-based installation.
    dist = metadata.distribution("segment-anything")
    direct = dist.read_text("direct_url.json")
    package_source = json.loads(direct) if direct else None
    run = {
        "method": "SAM ViT-B", "package_version": dist.version, "package_source": package_source,
        "torch_version": torch.__version__, "torch_cuda_runtime": torch.version.cuda,
        "opencv_version": cv2.__version__, "numpy_version": np.__version__,
        "device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else None,
        "checkpoint": checkpoint.relative_to(ROOT).as_posix() if checkpoint.is_relative_to(ROOT) else str(checkpoint),
        "checkpoint_sha256": sha(checkpoint),
        "source_config_sha256": sha(ROOT / "config.json"),
        "runner_sha256": sha(Path(__file__)),
        "module_sha256": sha(ROOT / "src/aakriti/segmentation_sam.py"),
        "shared_grabcut_module_sha256": sha(ROOT / "src/aakriti/segmentation_grabcut.py"),
        "source_manifest": source.relative_to(ROOT).as_posix() if source.is_relative_to(ROOT) else str(source),
        "source_manifest_sha256": sha(source),
        "grabcut_run": old_run.relative_to(ROOT).as_posix(),
        "grabcut_run_sha256": sha(old_run / "run.json"),
        "grabcut_results_sha256": sha(old_run / "results.csv"),
        "prompt_file_sha256": sha(prompt_path), "multimask_output": multimask,
        "expected_images": len(rows), "completed_images": 0, "status": "running",
    }
    (dest / "prompts.json").write_bytes(prompt_path.read_bytes())
    write_json(dest / "run.json", run)
    results = []
    print(f"Run folder: {dest}", flush=True)
    print(f"Model: SAM ViT-B | Device: {device} | GPU: {run['gpu']}", flush=True)
    try:
        model = SAMSegmenter(checkpoint, device)
        run["model_load_seconds"] = model.load_seconds
        write_json(dest / "run.json", run)
        for i, row in enumerate(rows, 1):
            uid, preview_id = row["image_id"], row["preview_id"]
            path = files[uid]
            size = int(row["width"]), int(row["height"])
            with Image.open(path) as im:
                if im.format != "PNG" or im.mode != "RGB" or im.size != size:
                    raise ValueError("Invalid working PNG grid.")
                rgb = np.array(im)
            box = validate_box(entries[uid]["box"], *size)
            mask, metrics = model.predict(rgb, box, multimask=multimask)
            info = describe_mask(mask)
            rel = path.relative_to(processed_root)
            mask_path = dest / "masks" / rel.parent / (rel.name + ".png")
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask).save(mask_path, format="PNG")
            if not np.array_equal(read_mask(mask_path, size), mask):
                raise ValueError("Saved mask pixels differ.")
            overlay_path = dest / "overlays" / f"{preview_id}.jpg"
            Image.fromarray(overlay_background(rgb, mask)).save(overlay_path, quality=95)
            prev = prior[uid]
            old_mask = read_mask(old_run / prev["mask_path"], size, prev["mask_sha256"])
            agreement = mask_agreement(old_mask, mask)
            result = {
                **row, "mask_path": mask_path.relative_to(dest).as_posix(),
                "overlay_path": overlay_path.relative_to(dest).as_posix(),
                "mask_sha256": sha(mask_path), "bbox_xyxy": json.dumps(list(box)),
                "grabcut_mask_path": prev["mask_path"], "grabcut_mask_sha256": prev["mask_sha256"],
                "grabcut_seconds": float(prev["seconds"]), "grabcut_foreground_percent": float(prev["foreground_percent"]),
                "grabcut_components": int(prev["components"]),
                **info, **metrics, **agreement, "review_status": "PENDING",
            }
            results.append(result)
            with (dest / "results.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)
            run["completed_images"] = len(results)
            write_json(dest / "run.json", run)
            iou = agreement["mask_agreement_iou"]
            iou_text = f"{iou:.3f}" if iou is not None else "undefined"
            print(f"[{i}/{len(rows)}] {preview_id} | FG {info['foreground_percent']:.1f}% | "
                  f"score {metrics['sam_predicted_iou']:.3f} | agreement {iou_text} | "
                  f"{metrics['seconds']:.2f}s", flush=True)
        comparison_sheets(results, dest, old_run, processed_root)
        run["status"] = "generated_pending_review"
    except BaseException as exc:
        run["status"] = "incomplete" if isinstance(exc, KeyboardInterrupt) else "failed"
        run["error"] = str(exc)
        write_json(dest / "run.json", run)
        raise
    finally:
        run["completed_images"] = len(results)
        run["degenerate_masks"] = sum(bool(r["degenerate"]) for r in results)
        write_json(dest / "run.json", run)
    print(f"Generated: {len(results)}/{len(rows)}")
    print(f"Degenerate masks: {run['degenerate_masks']}")
    print(f"Mean SAM inference seconds: {np.mean([r['seconds'] for r in results]):.3f}")
    peaks = [r["peak_torch_allocated_mib"] for r in results if r["peak_torch_allocated_mib"] is not None]
    if peaks:
        print(f"Peak PyTorch GPU allocated: {max(peaks):.1f} MiB")
    print(f"Run folder: {dest}")
    print("PASS - same prompts, valid binary masks, comparison sheets generated; visual review PENDING.")


if __name__ == "__main__":
    main()
