"""Run isolated Rembg inference and compare to existing GrabCut and box-only SAM."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from aakriti.catalog import sha
from aakriti.segmentation_grabcut import describe_mask,overlay_background
from aakriti.segmentation_sam import mask_agreement
from run_sam_pilot import read_csv,read_json,read_mask,write_json,thumb


def sheets(rows,dest,grabcut,sam):
    cw,rh=270,355
    for ring in sorted({r["ring"] for r in rows}):
        group=[r for r in rows if r["ring"]==ring]
        page=Image.new("RGB",(4*cw,65+rh*len(group)),"#20242a")
        draw=ImageDraw.Draw(page)
        draw.text((10,10),f"{ring.upper()} | Red = excluded pixels | Same image grid",fill="white")
        for j,text in enumerate(("Original","GrabCut","Box-only SAM","Rembg")):
            draw.text((cw*j+8,35),text,fill="white")
        for i,r in enumerate(group):
            y=65+i*rh
            draw.text((10,y+3),f"{r['preview_id']} | Rembg foreground {r['foreground_percent']:.1f}% | {r['components']} component(s)",fill="white")
            with Image.open(ROOT/r["png_path"]) as im:
                rgb=np.array(im.convert("RGB"))
            size=(rgb.shape[1],rgb.shape[0])
            gc=read_mask(grabcut/r["grabcut_mask_path"],size,r["grabcut_mask_sha256"])
            sm=read_mask(sam/r["sam_mask_path"],size,r["sam_mask_sha256"])
            rb=read_mask(dest/r["mask_path"],size,r["mask_sha256"])
            for j,item in enumerate((rgb,overlay_background(rgb,gc),overlay_background(rgb,sm),overlay_background(rgb,rb))):
                thumb(item,page,j*cw+5,y+24,cw-10,rh-30)
        page.save(dest/f"rembg_comparison_{ring}.jpg",quality=94)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sam-run",type=Path,required=True)
    ap.add_argument("--worker-python",type=Path,required=True)
    ap.add_argument("--model",choices=["u2net","isnet-general-use","birefnet-general-lite","birefnet-general"])
    ap.add_argument("--threshold",type=int)
    ap.add_argument("--cpu-threads",type=int)
    args=ap.parse_args()
    cfg=read_json(ROOT/"config.json")
    rcfg=cfg.get("segmentation",{}).get("rembg",{})
    model=args.model or rcfg.get("model","u2net")
    threshold=args.threshold if args.threshold is not None else int(rcfg.get("threshold",128))
    threads=args.cpu_threads if args.cpu_threads is not None else int(rcfg.get("cpu_threads",4))
    if not 1<=threshold<=255 or not 1<=threads<=16:
        raise ValueError("Invalid threshold or thread count.")
    worker=args.worker_python.resolve()
    if not worker.is_file() or worker==Path(sys.executable).resolve():
        raise ValueError("Use the separate Rembg environment's Python executable.")
    sam=args.sam_run.resolve()
    if not sam.is_relative_to((ROOT/"runs").resolve()):
        raise ValueError("Expected SAM pilot folder in project.")
    old=read_json(sam/"run.json")
    if old.get("status")!="generated_pending_review" or old.get("completed_images")!=12 or old.get("multimask_output"):
        raise ValueError("Select the complete box-only SAM pilot.")
    grabcut=(ROOT/old["grabcut_run"]).resolve()
    if not grabcut.is_relative_to((ROOT/"runs").resolve()) or sha(grabcut/"results.csv")!=old["grabcut_results_sha256"]:
        raise ValueError("GrabCut results changed or missing.")
    source=(ROOT/old["source_manifest"]).resolve()
    if sha(source)!=old["source_manifest_sha256"]:
        raise ValueError("Pilot manifest changed.")
    rows=read_csv(source)
    srows=read_csv(sam/"results.csv");grows=read_csv(grabcut/"results.csv")
    sm={r["image_id"]:r for r in srows};gc={r["image_id"]:r for r in grows}
    ids={r["image_id"] for r in rows}
    if not len(rows)==len(ids)==len(srows)==len(grows)==12 or ids!=sm.keys() or ids!=gc.keys():
        raise ValueError("Pilot image IDs disagree.")
    processed=(ROOT/cfg["processed_folder"]).resolve()
    if not processed.is_relative_to(ROOT):
        raise ValueError("Invalid processed folder.")
    for r in rows:
        uid=r["image_id"]
        path=(ROOT/r["png_path"]).resolve()
        if not path.is_relative_to(processed) or sha(path)!=r["sha256"]:
            raise ValueError("Working photograph changed.")
        for base,prior in ((sam,sm[uid]),(grabcut,gc[uid])):
            mp=(base/prior["mask_path"]).resolve()
            if prior["sha256"]!=r["sha256"] or not mp.is_relative_to(base/"masks"):
                raise ValueError("Comparison input mismatch.")
            read_mask(mp,(int(r["width"]),int(r["height"])),prior["mask_sha256"])
    dest=ROOT/"runs"/(f"segmentation-rembg-{model}-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"overlays").mkdir()
    job={"model":model,"threshold":threshold,"cpu_threads":threads,
         "processed_folder":cfg["processed_folder"],"images":rows}
    write_json(dest/"worker_request.json",job)
    run={"method":"Rembg","model":model,"threshold":threshold,"cpu_threads":threads,
         "worker_python":str(worker),"source_manifest":old["source_manifest"],"source_manifest_sha256":sha(source),
         "source_sam_run":sam.relative_to(ROOT).as_posix(),"source_sam_results_sha256":sha(sam/"results.csv"),
         "source_grabcut_run":grabcut.relative_to(ROOT).as_posix(),"source_grabcut_results_sha256":sha(grabcut/"results.csv"),
         "runner_sha256":sha(Path(__file__)),"config_sha256":sha(ROOT/"config.json"),"expected_images":len(rows),
         "completed_images":0,"status":"running"}
    write_json(dest/"run.json",run)
    results=[]
    print(f"Run folder: {dest}",flush=True)
    print(f"Rembg model: {model} | CPU threads: {threads} | threshold: {threshold}",flush=True)
    try:
        subprocess.run([str(worker),str(ROOT/"scripts/run_rembg_worker.py"),"--request",str(dest/"worker_request.json")],cwd=ROOT,check=True)
        state=read_json(dest/"worker_run.json")
        produced=read_csv(dest/"worker_results.csv")
        wb={r["image_id"]:r for r in produced}
        if state["status"]!="generated" or len(produced)!=12 or wb.keys()!=ids:
            raise ValueError("Worker output incomplete.")
        for r in rows:
            uid=r["image_id"];w=wb[uid];s=sm[uid];g=gc[uid]
            size=int(r["width"]),int(r["height"])
            if w["source_sha256"]!=r["sha256"]:
                raise ValueError("Worker input identity mismatch.")
            mp=(dest/w["mask_path"]).resolve();score_path=(dest/w["score_path"]).resolve()
            if not mp.is_relative_to(dest/"masks") or not score_path.is_relative_to(dest/"scores"):
                raise ValueError("Unsafe worker output.")
            mask=read_mask(mp,size,w["mask_sha256"])
            if sha(score_path)!=w["score_sha256"]:
                raise ValueError("Score map digest mismatch.")
            with Image.open(score_path) as im:
                if im.mode!="L" or im.size!=size or im.format!="PNG":
                    raise ValueError("Score map geometry mismatch.")
                if not np.array_equal((np.array(im)>=threshold).astype(np.uint8)*255,mask):
                    raise ValueError("Score threshold and binary mask differ.")
            with Image.open(ROOT/r["png_path"]) as im:
                rgb=np.array(im.convert("RGB"))
            op=dest/"overlays"/f"{r['preview_id']}.jpg"
            Image.fromarray(overlay_background(rgb,mask)).save(op,quality=95)
            gc_mask=read_mask(grabcut/g["mask_path"],size,g["mask_sha256"])
            sam_mask=read_mask(sam/s["mask_path"],size,s["mask_sha256"])
            result={**r,**describe_mask(mask),"seconds":float(w["seconds"]),"mask_path":w["mask_path"],"mask_sha256":w["mask_sha256"],
                    "score_path":w["score_path"],"score_sha256":w["score_sha256"],"overlay_path":op.relative_to(dest).as_posix(),
                    "grabcut_mask_path":g["mask_path"],"grabcut_mask_sha256":g["mask_sha256"],
                    "sam_mask_path":s["mask_path"],"sam_mask_sha256":s["mask_sha256"],
                    "agreement_with_grabcut_iou":mask_agreement(gc_mask,mask)["mask_agreement_iou"],
                    "agreement_with_box_only_sam_iou":mask_agreement(sam_mask,mask)["mask_agreement_iou"],
                    "review_status":"PENDING"}
            results.append(result)
            with (dest/"results.csv").open("w",newline="",encoding="utf-8") as file:
                writer=csv.DictWriter(file,fieldnames=results[0].keys())
                writer.writeheader();writer.writerows(results)
        sheets(results,dest,grabcut,sam)
        run["worker_run_sha256"]=sha(dest/"worker_run.json")
        run["worker_results_sha256"]=sha(dest/"worker_results.csv")
        run["mean_inference_seconds"]=float(np.mean([r["seconds"] for r in results]))
        run["status"]="generated_pending_review"
    except BaseException as e:
        run["status"]="incomplete" if isinstance(e,KeyboardInterrupt) else "failed"
        run["error"]=str(e)
        raise
    finally:
        run["completed_images"]=len(results)
        run["degenerate_masks"]=sum(bool(r["degenerate"]) for r in results)
        write_json(dest/"run.json",run)
    print(f"Generated: {len(results)}/{len(rows)}")
    print(f"Degenerate masks: {run['degenerate_masks']}")
    print(f"Mean Rembg inference seconds: {run['mean_inference_seconds']:.3f}")
    print(f"Run folder: {dest}")
    print("PASS - Rembg pilot generated, mask grid verified; visual review PENDING.")

if __name__=="__main__":
    main()
