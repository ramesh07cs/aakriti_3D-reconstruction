"""Isolated Rembg worker for Level 2 (run with the separate Rembg environment's Python).

Usage: python rembg_worker.py --request <run_dir>/worker_request.json

Self-contained on purpose (stdlib + numpy + Pillow; rembg/onnxruntime only for real inference).
Real mode loads the frozen ``aakriti.segmentation_rembg.RembgSegmenter`` (U2-Net, CPU provider,
threshold 128) from the project ``src`` folder and never downloads weights: the checkpoint must
already exist in the configured weights folder. Mock mode ("mock": true) generates deterministic
synthetic scores for tests and is labelled ``inference: mock`` everywhere; it is not U2-Net.
All outputs are written inside the request's output directory only.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from importlib import metadata
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_checkpoint(weights_dir, model, expected_sha256):
    """Hash the existing checkpoint BEFORE any model initialisation; never downloads or writes.

    Returns (sha256, listing) where listing is a (name, size) snapshot of the weights folder used to prove
    afterwards that nothing was added, replaced or modified.
    """
    weights = Path(weights_dir)
    checkpoint = weights / f"{model}.onnx"
    if not checkpoint.is_file():  # never download into the project
        raise FileNotFoundError(f"checkpoint not found (no downloads are performed): {checkpoint}")
    digest = sha(checkpoint)
    if digest != expected_sha256:
        raise ValueError(f"checkpoint sha256 mismatch for {checkpoint.name}: found {digest}, "
                         f"expected {expected_sha256}; refusing to initialise the model")
    return digest, sorted((p.name, p.stat().st_size) for p in weights.iterdir())


def mock_scores(rgb, behavior):
    """Deterministic stand-in: distance from the corner colour, scaled to uint8 (NOT a model)."""
    import numpy as np
    if behavior == "empty":
        return np.zeros(rgb.shape[:2], dtype=np.uint8)
    if behavior == "full":
        return np.full(rgb.shape[:2], 255, dtype=np.uint8)
    corners = np.concatenate([rgb[:8, :8].reshape(-1, 3), rgb[:8, -8:].reshape(-1, 3),
                              rgb[-8:, :8].reshape(-1, 3), rgb[-8:, -8:].reshape(-1, 3)])
    background = np.median(corners, axis=0)
    distance = np.abs(rgb.astype(np.int16) - background).sum(axis=2)
    return np.clip(distance * 2, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--request", type=Path, required=True)
    args = ap.parse_args()
    request = args.request.resolve()
    job = json.loads(request.read_text(encoding="utf-8"))
    dest = Path(job["output_dir"]).resolve()
    if request.parent != dest or request.name != "worker_request.json":
        raise ValueError("request must be worker_request.json inside the output directory")
    model, threshold, threads = job["model"], int(job["threshold"]), int(job["cpu_threads"])
    mock = bool(job.get("mock"))
    if not 1 <= threads <= 16 or not 1 <= threshold <= 255:
        raise ValueError("invalid cpu_threads or threshold")
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(threads)
    import numpy as np
    from PIL import Image

    state = {"model": model, "threshold": threshold, "cpu_threads": threads, "python": sys.version,
             "python_executable": sys.executable, "numpy_version": np.__version__,
             "inference": "mock" if mock else "actual", "completed_images": 0, "status": "running",
             "worker_sha256": sha(Path(__file__))}
    segmenter = None
    if mock:
        state.update(providers=["MockScoreGenerator"], checkpoint_sha256={}, rembg_version=None,
                     onnxruntime_version=None, module_sha256=None)
    else:
        src = Path(job["src_root"]).resolve()
        sys.path.insert(0, str(src))
        weights = Path(job["weights_dir"]).resolve()
        checkpoint = weights / f"{model}.onnx"
        before_digest, before_listing = verify_checkpoint(weights, model, job["expected_checkpoint_sha256"])
        os.environ["U2NET_HOME"] = os.environ["REMBG_HOME"] = str(weights)
        os.environ.pop("MODEL_CHECKSUM_DISABLED", None)
        import onnxruntime as ort
        from aakriti.segmentation_rembg import RembgSegmenter
        segmenter = RembgSegmenter(model)
        state.update(rembg_version=metadata.version("rembg"), onnxruntime_version=ort.__version__,
                     providers=segmenter.providers, model_load_seconds=segmenter.load_seconds,
                     checkpoint_sha256={checkpoint.name: before_digest},
                     checkpoint_verified_before_init=True,
                     module_sha256=sha(src / "aakriti" / "segmentation_rembg.py"))
        import subprocess
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
        (dest / "rembg_requirements_snapshot.txt").write_text(freeze.stdout, encoding="utf-8")
    save_json(dest / "worker_run.json", state)
    (dest / "scores").mkdir()
    (dest / "masks").mkdir()
    results = []
    try:
        for i, r in enumerate(job["images"], 1):
            path = Path(r["path"]).resolve()
            size = int(r["width"]), int(r["height"])
            if not path.is_file() or sha(path) != r["sha256"]:
                raise ValueError(f"working image missing or changed: {r['preview_id']}")
            import time
            with Image.open(path) as im:
                if im.mode != "RGB" or im.format != "PNG" or im.size != size:
                    raise ValueError(f"invalid working image grid: {path}")
                started = time.perf_counter()
                if mock:
                    score = mock_scores(np.array(im), (job.get("mock_overrides") or {}).get(r["preview_id"]))
                    mask = (score >= threshold).astype(np.uint8) * 255
                else:
                    score, mask, _ = segmenter.predict(im, threshold)
                elapsed = time.perf_counter() - started
            outputs = {}
            for kind, arr in (("scores", score), ("masks", mask)):
                out = dest / kind / (r["rel"] + ".png")
                out.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr).save(out, format="PNG")
                with Image.open(out) as saved:
                    if saved.mode != "L" or saved.size != size or not np.array_equal(np.array(saved), arr):
                        raise ValueError("saved model output failed pixel verification")
                outputs[kind] = out
            results.append({"image_id": r["image_id"], "preview_id": r["preview_id"], "source_sha256": r["sha256"],
                            "score_path": outputs["scores"].relative_to(dest).as_posix(),
                            "score_sha256": sha(outputs["scores"]),
                            "mask_path": outputs["masks"].relative_to(dest).as_posix(),
                            "mask_sha256": sha(outputs["masks"]), "seconds": elapsed,
                            "foreground_percent": 100.0 * float(np.count_nonzero(mask)) / mask.size})
            with open(dest / "worker_results.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=results[0].keys())
                w.writeheader()
                w.writerows(results)
            state["completed_images"] = len(results)
            save_json(dest / "worker_run.json", state)
            print(f"[{i}/{len(job['images'])}] {r['preview_id']} | {elapsed:.3f}s", flush=True)
        if not mock:  # prove the verified weights were neither modified nor supplemented
            after_digest, after_listing = verify_checkpoint(job["weights_dir"], model, job["expected_checkpoint_sha256"])
            state["weights_unchanged"] = after_listing == before_listing and after_digest == before_digest
            if not state["weights_unchanged"]:
                raise RuntimeError("the weights folder changed during inference")
        state["status"] = "generated"
    except BaseException as exc:
        state["status"] = "incomplete" if isinstance(exc, KeyboardInterrupt) else "failed"
        state["error"] = str(exc)
        raise
    finally:
        state["completed_images"] = len(results)
        save_json(dest / "worker_run.json", state)


if __name__ == "__main__":
    main()
