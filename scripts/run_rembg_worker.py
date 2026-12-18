"""Isolated Rembg worker; read only the verified image list."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aakriti.catalog import sha


def save_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n",encoding="utf-8")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--request",type=Path,required=True)
    args=ap.parse_args()
    request=args.request.resolve()
    dest=request.parent
    if not dest.is_relative_to((ROOT/"runs").resolve()) or request.name!="worker_request.json":
        raise ValueError("Expected request inside a timestamped project run.")
    job=json.loads(request.read_text(encoding="utf-8"))
    model=job["model"]
    threshold=int(job["threshold"])
    threads=int(job["cpu_threads"])
    if not 1<=threads<=16:
        raise ValueError("cpu_threads must be between 1 and 16.")
    weights=(ROOT/"weights"/"rembg").resolve()
    weights.mkdir(parents=True,exist_ok=True)
    # rembg 2.0.77 documents U2NET_HOME; set both names for compatibility.
    os.environ["U2NET_HOME"]=str(weights)
    os.environ["REMBG_HOME"]=str(weights)
    os.environ["OMP_NUM_THREADS"]=str(threads)
    os.environ["MKL_NUM_THREADS"]=str(threads)
    os.environ.pop("MODEL_CHECKSUM_DISABLED",None)
    import numpy as np
    from PIL import Image
    import onnxruntime as ort
    from aakriti.segmentation_rembg import RembgSegmenter

    processed=(ROOT/job["processed_folder"]).resolve()
    if not processed.is_relative_to(ROOT):
        raise ValueError("Invalid processed root.")
    state={"model":model,"threshold":threshold,"python":sys.version,"python_executable":sys.executable,
           "rembg_version":metadata.version("rembg"),"onnxruntime_version":ort.__version__,
           "numpy_version":np.__version__,"cpu_threads":threads,"completed_images":0,"status":"running",
           "model_cache":weights.relative_to(ROOT).as_posix(),
           "worker_sha256":sha(Path(__file__)),
           "module_sha256":sha(ROOT/"src/aakriti/segmentation_rembg.py")}
    save_json(dest/"worker_run.json",state)
    freeze=subprocess.run([sys.executable,"-m","pip","freeze"],capture_output=True,text=True,check=True)
    (dest/"rembg_requirements_snapshot.txt").write_text(freeze.stdout,encoding="utf-8")
    (dest/"scores").mkdir()
    (dest/"masks").mkdir()
    results=[]
    try:
        segmenter=RembgSegmenter(model)
        state["model_load_seconds"]=segmenter.load_seconds
        state["providers"]=segmenter.providers
        # The official downloader verifies the model on first use; also record local SHA-256.
        matches=sorted(weights.rglob("*.onnx"))
        relevant=[p for p in matches if p.stem==model or p.stem.replace("_","-")==model]
        if not relevant:
            relevant=[p for p in matches if model in p.name or model in p.parts]
        # Some release variants use a different model filename (e.g. isnet-general-use).
        # Record all cache ONNX files if the selected name cannot be matched exactly.
        state["checkpoint_sha256"]={p.relative_to(ROOT).as_posix():sha(p) for p in relevant or matches}
        state["checkpoint_mapping_exact"]=bool(relevant)
        if not state["checkpoint_sha256"]:
            raise RuntimeError("No local ONNX model found in project cache.")
        save_json(dest/"worker_run.json",state)
        for i,r in enumerate(job["images"],1):
            path=(ROOT/r["png_path"]).resolve()
            size=int(r["width"]),int(r["height"])
            if Path(r["png_path"]).is_absolute() or not path.is_relative_to(processed) or not path.is_file() or sha(path)!=r["sha256"]:
                raise ValueError(f"Working image missing or changed: {r['preview_id']}")
            with Image.open(path) as im:
                if im.mode!="RGB" or im.format!="PNG" or im.size!=size:
                    raise ValueError(f"Invalid working image grid: {path}")
                score,mask,elapsed=segmenter.predict(im,threshold)
            rel=path.relative_to(processed)
            score_path=dest/"scores"/rel.parent/(rel.name+".png")
            mask_path=dest/"masks"/rel.parent/(rel.name+".png")
            for output,arr in ((score_path,score),(mask_path,mask)):
                output.parent.mkdir(parents=True,exist_ok=True)
                Image.fromarray(arr).save(output,format="PNG")
                with Image.open(output) as saved:
                    if saved.mode!="L" or saved.size!=size or not np.array_equal(np.array(saved),arr):
                        raise ValueError("Saved model output failed pixel verification.")
            result={"image_id":r["image_id"],"preview_id":r["preview_id"],"source_sha256":r["sha256"],
                    "score_path":score_path.relative_to(dest).as_posix(),"score_sha256":sha(score_path),
                    "mask_path":mask_path.relative_to(dest).as_posix(),"mask_sha256":sha(mask_path),
                    "seconds":elapsed,"foreground_percent":100.0*float(np.count_nonzero(mask))/mask.size}
            results.append(result)
            with (dest/"worker_results.csv").open("w",newline="",encoding="utf-8") as f:
                writer=csv.DictWriter(f,fieldnames=results[0].keys())
                writer.writeheader();writer.writerows(results)
            state["completed_images"]=len(results)
            save_json(dest/"worker_run.json",state)
            print(f"[{i}/{len(job['images'])}] {r['preview_id']} | FG {result['foreground_percent']:.1f}% | {elapsed:.2f}s",flush=True)
        state["status"]="generated"
    except BaseException as e:
        state["status"]="incomplete" if isinstance(e,KeyboardInterrupt) else "failed"
        state["error"]=str(e)
        raise
    finally:
        state["completed_images"]=len(results)
        save_json(dest/"worker_run.json",state)

if __name__=="__main__":
    main()
