"""Generate all catalog-linked masks using the selected Rembg pilot settings."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from aakriti.catalog import sha
from aakriti.mask_dataset import load_catalog_images,mask_quality_metrics,flag_counts
from aakriti.segmentation_grabcut import overlay_background
from aakriti.segmentation_sam import mask_agreement
from run_sam_pilot import read_csv,read_json,read_mask,write_json,thumb


def write_table(path,rows,columns=None):
    if not rows and columns is None:
        return
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=columns or rows[0].keys())
        writer.writeheader();writer.writerows(rows)


def review_sheets(rows,dest):
    cols,cw,rh=5,230,326
    review=dest/"review"
    review.mkdir()
    for ring in sorted({r["ring"] for r in rows}):
        subset=[r for r in rows if r["ring"]==ring]
        # Whole-ring overview (upload these three sheets) and larger pages
        # for inspection on the local laptop.
        def make(group,name,columns,cellw,cellh):
            canvas=Image.new("RGB",(columns*cellw,48+((len(group)+columns-1)//columns)*cellh),"#20242a")
            draw=ImageDraw.Draw(canvas)
            draw.text((9,9),f"{ring.upper()} | red = excluded pixels | ! = review flags (not rejection)",fill="white")
            for i,r in enumerate(group):
                x=(i%columns)*cellw;y=48+(i//columns)*cellh
                symbol="!" if r["review_flags"] else ""
                draw.text((x+6,y+3),f"{r['preview_id']} {symbol} | FG {r['foreground_percent']:.1f}%",fill="white")
                draw.text((x+6,y+17),f"Components: {r['components']}",fill="#d4d4d4")
                with Image.open(dest/r["overlay_path"]) as im:
                    thumb(im.convert("RGB"),canvas,x+5,y+33,cellw-10,cellh-40)
            canvas.save(review/name,quality=94)
        make(subset,f"overview_{ring}.jpg",cols,cw,rh)
        for page,start in enumerate(range(0,len(subset),12),1):
            make(subset[start:start+12],f"{ring}_{page:02d}.jpg",3,320,435)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog",type=Path,required=True)
    ap.add_argument("--catalog-sha256")
    ap.add_argument("--pilot-run",type=Path,required=True)
    ap.add_argument("--worker-python",type=Path,required=True)
    ap.add_argument("--object")
    ap.add_argument("--expected-count",type=int)
    args=ap.parse_args()
    cfg=read_json(ROOT/"config.json")
    object_name=args.object or cfg["first_object"]
    catalog=args.catalog.resolve()
    catalog_hash=sha(catalog)
    processed=(ROOT/cfg["processed_folder"]).resolve()
    rows=load_catalog_images(ROOT,catalog,processed,object_name,args.catalog_sha256,args.expected_count)
    ring_counts=dict(sorted(Counter(r["ring"] for r in rows).items()))
    print(f"Catalog: {catalog} | {object_name} | {len(rows)} images | {ring_counts}",flush=True)

    pilot=args.pilot_run.resolve()
    if not pilot.is_relative_to((ROOT/"runs").resolve()):
        raise ValueError("Pilot must reside inside the runs folder.")
    prior=read_json(pilot/"run.json")
    if prior.get("method")!="Rembg" or prior.get("status")!="generated_pending_review" or prior.get("completed_images")!=12:
        raise ValueError("Choose the completed Rembg pilot reviewed visually.")
    pw=read_json(pilot/"worker_run.json")
    if pw["status"]!="generated" or pw["completed_images"]!=12 or sha(pilot/"worker_run.json")!=prior["worker_run_sha256"] or sha(pilot/"worker_results.csv")!=prior["worker_results_sha256"]:
        raise ValueError("Pilot worker provenance check failed.")
    for key in ("model","threshold","cpu_threads"):
        if prior[key]!=pw[key]:
            raise ValueError(f"Pilot setting differs: {key}")
    for name,digest in pw["checkpoint_sha256"].items():
        weight=(ROOT/name).resolve()
        if not weight.is_relative_to((ROOT/"weights").resolve()) or not weight.is_file() or sha(weight)!=digest:
            raise ValueError(f"Pilot checkpoint is missing or changed: {name}")

    pr=read_csv(pilot/"results.csv")
    pilot_by_id={r["image_id"]:r for r in pr}
    ids={r["image_id"]:r for r in rows}
    if len(pr)!=12 or len(pilot_by_id)!=12 or not pilot_by_id.keys()<=ids.keys():
        raise ValueError("Pilot is not an exact subset of the selected catalog images.")
    for uid,r in pilot_by_id.items():
        if ids[uid]["sha256"]!=r["sha256"] or ids[uid]["png_path"]!=r["png_path"]:
            raise ValueError("Pilot image differs from catalog.")
        path=(pilot/r["mask_path"]).resolve()
        if not path.is_relative_to(pilot/"masks"):
            raise ValueError("Pilot mask outside its run.")
        read_mask(path,(int(r["width"]),int(r["height"])),r["mask_sha256"])
    bounds=[min(float(r["foreground_percent"]) for r in pr),max(float(r["foreground_percent"]) for r in pr)]
    worker=args.worker_python.resolve()
    if not worker.is_file() or worker==Path(sys.executable).resolve():
        raise ValueError("Provide the separate Rembg interpreter.")

    model=prior["model"];threshold=int(prior["threshold"]);threads=int(prior["cpu_threads"])
    dest=ROOT/"runs"/(f"masking-full-{model}-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"overlays").mkdir()
    job={"model":model,"threshold":threshold,"cpu_threads":threads,"processed_folder":cfg["processed_folder"],"images":rows}
    write_json(dest/"worker_request.json",job)
    write_table(dest/"input_manifest.csv",rows)
    run={"status":"running","object":object_name,"model":model,"threshold":threshold,"cpu_threads":threads,
         "catalog":catalog.relative_to(ROOT).as_posix(),"catalog_sha256":catalog_hash,
         "input_manifest_sha256":sha(dest/"input_manifest.csv"),"source_pilot":pilot.relative_to(ROOT).as_posix(),
         "source_pilot_run_sha256":sha(pilot/"run.json"),"source_pilot_results_sha256":sha(pilot/"results.csv"),
         "source_pilot_worker_sha256":sha(pilot/"worker_run.json"),"config_sha256":sha(ROOT/"config.json"),
         "runner_sha256":sha(Path(__file__)),"qa_module_sha256":sha(ROOT/"src/aakriti/mask_dataset.py"),
         "image_quality_module_sha256":sha(ROOT/"src/aakriti/image_quality.py"),
         "mask_qa_module_sha256":sha(ROOT/"src/aakriti/segmentation_grabcut.py"),
         "expected_images":len(rows),"completed_images":0,"ring_counts":ring_counts,"pilot_coverage_bounds_percent":bounds,
         "automatic_rejection":False}
    write_json(dest/"run.json",run)
    results=[];repeat_ious=[];repeat_identical=0
    print(f"Run folder: {dest}",flush=True)
    try:
        subprocess.run([str(worker),str(ROOT/"scripts/run_rembg_worker.py"),"--request",str(dest/"worker_request.json")],cwd=ROOT,check=True)
        state=read_json(dest/"worker_run.json")
        for key in ("model","threshold","cpu_threads","providers","checkpoint_sha256","rembg_version","onnxruntime_version","numpy_version","module_sha256","worker_sha256"):
            if state.get(key)!=pw.get(key):
                raise ValueError(f"Full run differs from pilot in {key}; review environmental change.")
        produced=read_csv(dest/"worker_results.csv")
        wk={r["image_id"]:r for r in produced}
        if state["status"]!="generated" or state["completed_images"]!=len(rows) or len(produced)!=len(rows) or wk.keys()!=ids.keys():
            raise ValueError("Worker output incomplete or duplicate.")
        with (dest/"foreground_quality.jsonl").open("w",encoding="utf-8") as qfile:
            for i,r in enumerate(rows,1):
                uid=r["image_id"];w=wk[uid]
                path=(ROOT/r["png_path"]).resolve()
                if w["source_sha256"]!=r["sha256"]:
                    raise ValueError("Worker source hash differs.")
                size=int(r["width"]),int(r["height"])
                mp=(dest/w["mask_path"]).resolve()
                sp=(dest/w["score_path"]).resolve()
                expected_rel=path.relative_to(processed)
                expected_mask=(dest/"masks"/expected_rel.parent/(expected_rel.name+".png")).resolve()
                expected_score=(dest/"scores"/expected_rel.parent/(expected_rel.name+".png")).resolve()
                if mp!=expected_mask or sp!=expected_score:
                    raise ValueError("Incorrect mirrored output path.")
                mask=read_mask(mp,size,w["mask_sha256"])
                if sha(sp)!=w["score_sha256"]:
                    raise ValueError("Score file hash mismatch.")
                with Image.open(sp) as im:
                    if im.format!="PNG" or im.mode!="L" or im.size!=size:
                        raise ValueError("Score grid mismatch.")
                    scores=np.array(im)
                if not np.array_equal((scores>=threshold).astype(np.uint8)*255,mask):
                    raise ValueError("Binary mask does not match stored score threshold.")
                info,quality=mask_quality_metrics(path,mask,scores,bounds)
                with Image.open(path) as im:
                    if im.format!="PNG" or im.mode!="RGB" or im.size!=size:
                        raise ValueError("Working PNG grid mismatch.")
                    rgb=np.array(im)
                op=dest/"overlays"/f"{r['preview_id']}.jpg"
                Image.fromarray(overlay_background(rgb,mask)).save(op,quality=95)
                repeat_iou=None
                if uid in pilot_by_id:
                    previous=pilot_by_id[uid]
                    p_mask=read_mask(pilot/previous["mask_path"],size,previous["mask_sha256"])
                    repeat_iou=mask_agreement(p_mask,mask)["mask_agreement_iou"]
                    if repeat_iou is not None:
                        repeat_ious.append(repeat_iou)
                    if np.array_equal(p_mask,mask):
                        repeat_identical+=1
                result={**r,**info,"seconds":float(w["seconds"]),"mask_path":w["mask_path"],"mask_sha256":w["mask_sha256"],
                        "score_path":w["score_path"],"score_sha256":w["score_sha256"],"overlay_path":op.relative_to(dest).as_posix(),
                        "repeat_pilot_mask_iou":repeat_iou,"method":model,"threshold":threshold}
                results.append(result)
                qfile.write(json.dumps({"image_id":uid,"preview_id":r["preview_id"],"source_sha256":r["sha256"],
                                       "mask_sha256":w["mask_sha256"],"quality":quality},allow_nan=False)+"\n")
                qfile.flush()
                write_table(dest/"mask_manifest.csv",results)
                if i%10==0 or i==len(rows):
                    print(f"QA {i}/{len(rows)}",flush=True)
        write_table(dest/"review_queue.csv",[r for r in results if r["review_flags"]],list(results[0].keys()))
        review_sheets(results,dest)
        sharp=[r["foreground_sharpness"] for r in results if r["foreground_sharpness"] is not None]
        cover=[r["foreground_percent"] for r in results]
        summary={"generated":len(results),"ring_counts":ring_counts,"degenerate_masks":sum(bool(r["degenerate"]) for r in results),
                 "flagged_images":sum(bool(r["review_flags"]) for r in results),"flag_counts":flag_counts(results),
                 "coverage_min_median_max":[float(np.min(cover)),float(np.median(cover)),float(np.max(cover))],
                 "foreground_sharpness_min_median_max":[float(np.min(sharp)),float(np.median(sharp)),float(np.max(sharp))] if sharp else None,
                 "foreground_quality_records":len(sharp),"pilot_retested":len(pilot_by_id),"pilot_pixel_identical":repeat_identical,
                 "pilot_min_agreement_iou":min(repeat_ious) if repeat_ious else None,
                 "mean_inference_seconds":float(np.mean([r["seconds"] for r in results])),
                 "visual_review":"PENDING","automatically_rejected":0}
        write_json(dest/"summary.json",summary)
        run["worker_run_sha256"]=sha(dest/"worker_run.json")
        run["worker_results_sha256"]=sha(dest/"worker_results.csv")
        run["mask_manifest_sha256"]=sha(dest/"mask_manifest.csv")
        run["summary_sha256"]=sha(dest/"summary.json")
        if sha(catalog)!=catalog_hash:
            raise RuntimeError("Level 1 catalog changed during the experiment.")
        run["status"]="generated_pending_review"
    except BaseException as e:
        run["status"]="incomplete" if isinstance(e,KeyboardInterrupt) else "failed"
        run["error"]=str(e)
        raise
    finally:
        run["completed_images"]=len(results)
        write_json(dest/"run.json",run)
    print("\n===== FULL MASKING SUMMARY =====")
    print(json.dumps(summary,indent=2))
    print(f"Run folder: {dest}")
    print("PASS - masks generated and checked; visual approval PENDING.")

if __name__=="__main__":
    main()
