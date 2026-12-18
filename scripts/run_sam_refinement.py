"""Test automatically estimated positive/negative prompts on the 12-image pilot."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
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
from aakriti.segmentation_prompts import generate_points, prompt_consistency
from run_sam_pilot import read_csv, read_json, read_mask, write_json, thumb


def review_sheets(rows, dest, baseline, grabcut):
    cw, rh = 284, 365
    for ring in sorted({r["ring"] for r in rows}):
        group = [r for r in rows if r["ring"] == ring]
        page = Image.new("RGB", (cw*3, 64+rh*len(group)), "#20242a")
        draw = ImageDraw.Draw(page)
        draw.text((10, 9), f"{ring.upper()} | Green points: FG | Cyan points: BG", fill="white")
        for j, title in enumerate(("Estimated prompts", "Box-only SAM", "Box + points SAM")):
            draw.text((j*cw+9, 35), title, fill="white")
        for i, r in enumerate(group):
            y = 64 + rh*i
            draw.text((10, y+4), f"{r['preview_id']} | point agreement {r['points_satisfied']}/{r['points_total']} | score {r['sam_predicted_iou']:.3f}", fill="white")
            with Image.open(ROOT/r["png_path"]) as im:
                rgb = np.array(im.convert("RGB"))
            h, w = rgb.shape[:2]
            marks = Image.fromarray(rgb.copy())
            pen = ImageDraw.Draw(marks)
            box = json.loads(r["bbox_xyxy"])
            rr = max(6, round(max(h, w)*0.012))
            pen.rectangle([box[0], box[1], box[2]-1, box[3]-1], outline="#f5cc00", width=max(2, rr//3))
            for (x, yy), label in zip(json.loads(r["points_xy"]), json.loads(r["point_labels"])):
                pen.ellipse((x-rr, yy-rr, x+rr, yy+rr), fill="#00ff66" if label else "#00d9ff", outline="white", width=max(2,rr//4))
            before = read_mask(baseline/r["box_only_mask_path"], (w,h), r["box_only_mask_sha256"])
            after = read_mask(dest/r["mask_path"], (w,h), r["mask_sha256"])
            for j, img in enumerate((marks, overlay_background(rgb,before), overlay_background(rgb,after))):
                thumb(img, page, j*cw+5, y+24, cw-10, rh-33)
        page.save(dest/f"refinement_{ring}.jpg", quality=95)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sam-run", type=Path, required=True)
    ap.add_argument("--device", choices=["cuda","cpu"], default=None)
    args = ap.parse_args()
    cfg = read_json(ROOT/"config.json")
    prompt_cfg = cfg.get("segmentation",{}).get("prompts",{})
    edge = int(prompt_cfg.get("preview_edge",512))
    seed = int(prompt_cfg.get("seed",42))
    if not 128 <= edge <= 1024:
        raise ValueError("preview_edge must be 128..1024")
    baseline = args.sam_run.resolve()
    if not baseline.is_relative_to((ROOT/"runs").resolve()):
        raise ValueError("Source experiment must be inside runs.")
    old = read_json(baseline/"run.json")
    if old.get("status") != "generated_pending_review" or old.get("completed_images") != 12:
        raise ValueError("Select the complete box-only SAM run.")
    if old.get("multimask_output"):
        raise ValueError("Select the registered single-mask box-only run.")
    grabcut = (ROOT/old["grabcut_run"]).resolve()
    if not grabcut.is_relative_to((ROOT/"runs").resolve()):
        raise ValueError("Invalid GrabCut run location.")
    if sha(grabcut/"results.csv") != old["grabcut_results_sha256"] or sha(baseline/"prompts.json") != old["prompt_file_sha256"]:
        raise ValueError("Source results or prompts changed.")
    source = (ROOT/old["source_manifest"]).resolve()
    if sha(source) != old["source_manifest_sha256"]:
        raise ValueError("Source manifest changed.")
    checkpoint = (ROOT/old["checkpoint"]).resolve()
    if sha(checkpoint) != old["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from box-only SAM.")
    rows = read_csv(source)
    oldrows = read_csv(baseline/"results.csv")
    gcrows = read_csv(grabcut/"results.csv")
    by_id = {r["image_id"]:r for r in oldrows}
    gc_by_id = {r["image_id"]:r for r in gcrows}
    boxes = read_json(baseline/"prompts.json")["images"]
    if len(rows)!=12 or len(oldrows)!=12 or len(gcrows)!=12 or len(boxes)!=12 or {r["image_id"] for r in rows} != by_id.keys() or by_id.keys()!=gc_by_id.keys() or by_id.keys()!=boxes.keys():
        raise ValueError("Pilot identities differ.")
    processed = (ROOT/cfg["processed_folder"]).resolve()
    if not processed.is_relative_to(ROOT):
        raise ValueError("Invalid processed folder.")
    for r in rows:
        uid = r["image_id"]
        s,g,p = by_id[uid],gc_by_id[uid],boxes[uid]
        size = int(r["width"]),int(r["height"])
        box = validate_box(p["box"],*size)
        if (r["sha256"] != s["sha256"] or r["sha256"] != g["sha256"] or r["sha256"] != p["source_sha256"]
            or p["size"] != list(size) or list(box)!=json.loads(s["bbox_xyxy"]) or list(box)!=json.loads(g["bbox_xyxy"])):
            raise ValueError(f"Prompt provenance mismatch: {r['preview_id']}")
        path = (ROOT/r["png_path"]).resolve()
        if not path.is_relative_to(processed) or sha(path)!=r["sha256"]:
            raise ValueError("Working photograph changed.")
        for base,row in [(baseline,s),(grabcut,g)]:
            mp = (base/row["mask_path"]).resolve()
            if not mp.is_relative_to(base/"masks"):
                raise ValueError("Mask path escapes run.")
            read_mask(mp,size,row["mask_sha256"])
    device = args.device or old["device"]
    dest = ROOT/"runs"/("segmentation-sam-points-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"masks").mkdir()
    (dest/"overlays").mkdir()
    run = {"method":"SAM ViT-B box + adaptive points","source_sam_run":baseline.relative_to(ROOT).as_posix(),
           "source_sam_run_sha256":sha(baseline/"run.json"),"source_sam_results_sha256":sha(baseline/"results.csv"),
           "source_grabcut_run":grabcut.relative_to(ROOT).as_posix(),"source_grabcut_results_sha256":sha(grabcut/"results.csv"),
           "source_manifest":old["source_manifest"],"source_manifest_sha256":sha(source),
           "source_box_prompts_sha256":sha(baseline/"prompts.json"),"checkpoint":old["checkpoint"],"checkpoint_sha256":sha(checkpoint),
           "module_sha256":sha(ROOT/"src/aakriti/segmentation_prompts.py"),
           "sam_module_sha256":sha(ROOT/"src/aakriti/segmentation_sam.py"),
           "runner_sha256":sha(Path(__file__)),"source_config_sha256":sha(ROOT/"config.json"),
           "device":device,"torch_version":torch.__version__,"opencv_version":cv2.__version__,
           "prompt_preview_edge":edge,"seed":seed,"expected_images":len(rows),"completed_images":0,"status":"running"}
    write_json(dest/"run.json",run)
    all_prompts = {"coordinate_convention":"full-resolution XY points, labels 1=FG, 0=BG; box XYXY right/bottom exclusive","images":{}}
    write_json(dest/"prompts.json",all_prompts)
    results = []
    print(f"Run folder: {dest}",flush=True)
    try:
        sam = SAMSegmenter(checkpoint,device)
        run["model_load_seconds"] = sam.load_seconds
        for i,r in enumerate(rows,1):
            uid,pid = r["image_id"],r["preview_id"]
            s,g,p = by_id[uid],gc_by_id[uid],boxes[uid]
            path = (ROOT/r["png_path"]).resolve()
            size = int(r["width"]),int(r["height"])
            with Image.open(path) as im:
                if im.format!="PNG" or im.mode!="RGB" or im.size!=size:
                    raise ValueError("Working PNG mismatch.")
                rgb=np.array(im)
            box = validate_box(p["box"],*size)
            prior = read_mask(baseline/s["mask_path"],size,s["mask_sha256"])
            coarse = read_mask(grabcut/g["mask_path"],size,g["mask_sha256"])
            start=time.perf_counter()
            prompts = generate_points(rgb,coarse,box,preview_edge=edge,seed=seed)
            prompt_seconds=time.perf_counter()-start
            all_prompts["images"][uid] = {**p, **prompts}
            write_json(dest/"prompts.json",all_prompts)
            mask,metrics = sam.predict(rgb,box,points=prompts["points"],point_labels=prompts["labels"],multimask=False)
            info=describe_mask(mask)
            satisfied,total=prompt_consistency(mask,prompts["points"],prompts["labels"])
            old_satisfied,_=prompt_consistency(prior,prompts["points"],prompts["labels"])
            rel=path.relative_to(processed)
            mp=dest/"masks"/rel.parent/(rel.name+".png")
            mp.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(mask).save(mp,format="PNG")
            if not np.array_equal(read_mask(mp,size),mask):
                raise ValueError("Saved refined mask differs.")
            op=dest/"overlays"/f"{pid}.jpg"
            Image.fromarray(overlay_background(rgb,mask)).save(op,quality=95)
            agree=mask_agreement(prior,mask)
            gc_agree=mask_agreement(coarse,mask)
            result={**r,"bbox_xyxy":json.dumps(list(box)),"points_xy":json.dumps(prompts["points"]),
                    "point_labels":json.dumps(prompts["labels"]),"point_generation_seconds":round(prompt_seconds,4),
                    "low_seed_evidence":prompts["review_low_evidence"],"points_satisfied":satisfied,"points_total":total,
                    "box_only_points_satisfied":old_satisfied,"box_only_mask_path":s["mask_path"],"box_only_mask_sha256":s["mask_sha256"],
                    "mask_path":mp.relative_to(dest).as_posix(),"mask_sha256":sha(mp),"overlay_path":op.relative_to(dest).as_posix(),
                    **info, **metrics,"agreement_with_box_only_iou":agree["mask_agreement_iou"],"agreement_with_grabcut_iou":gc_agree["mask_agreement_iou"],
                    "box_only_predicted_iou":s["sam_predicted_iou"],"review_status":"PENDING"}
            results.append(result)
            with (dest/"results.csv").open("w",newline="",encoding="utf-8") as f:
                writer=csv.DictWriter(f,fieldnames=results[0].keys())
                writer.writeheader();writer.writerows(results)
            run["completed_images"]=len(results)
            write_json(dest/"run.json",run)
            print(f"[{i}/{len(rows)}] {pid} | points {satisfied}/{total} | FG {info['foreground_percent']:.1f}% | model score {metrics['sam_predicted_iou']:.3f} | {metrics['seconds']:.2f}s",flush=True)
        review_sheets(results,dest,baseline,grabcut)
        run["status"]="generated_pending_review"
    except BaseException as e:
        run["status"]="incomplete" if isinstance(e,KeyboardInterrupt) else "failed"
        run["error"]=str(e)
        raise
    finally:
        run["completed_images"]=len(results)
        run["degenerate_masks"]=sum(bool(r["degenerate"]) for r in results)
        run["prompt_disagreements"]=sum(r["points_satisfied"]!=r["points_total"] for r in results)
        write_json(dest/"run.json",run)
    print(f"Generated: {len(results)}/{len(rows)}")
    print(f"Degenerate masks: {run['degenerate_masks']}")
    print(f"Masks disagreeing with at least one estimated point: {run['prompt_disagreements']}")
    print(f"Low seed evidence: {sum(bool(r['low_seed_evidence']) for r in results)}")
    print(f"Run folder: {dest}")
    print("PASS - refined pilot masks generated; visual review PENDING.")

if __name__=="__main__":
    main()
