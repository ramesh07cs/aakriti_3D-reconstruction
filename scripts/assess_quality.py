"""Aakriti 1.9D. Measure global quality of one verified preprocessing run."""
import argparse
import csv
import json
import sys
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def plan(folder, cfg):
    meta = read_json(folder / "preprocessing_summary.json")
    if meta["status"] != "PASS" or meta["run_id"] != folder.name:
        raise ValueError("Expected the original passing preprocessing report folder.")
    with (folder / "preprocessing_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not (len(rows) == meta["planned"] == meta["processed"] == meta["verified_pngs"]):
        raise ValueError("Incomplete manifest.")
    if dict(Counter(r["ring"] for r in rows)) != meta["by_ring"]:
        raise ValueError("Ring counts disagree.")
    base = (ROOT / cfg["processed_folder"] / folder.name).resolve()
    if base != (ROOT / meta["output_directory"]).resolve() or ROOT not in base.parents:
        raise ValueError("Processed directory mismatch.")
    seen = set()
    for r in rows:
        p = (ROOT / r["output_relative_path"]).resolve()
        if (base not in p.parents or p.parent.parent != base / meta["object"]
                or p.parent.name != r["ring"] or r["object"] != meta["object"]
                or p.suffix.lower() != ".png" or r["pixel_verification"] != "True"
                or str(p).casefold() in seen):
            raise ValueError(f"Unexpected or duplicate entry: {p}")
        seen.add(str(p).casefold())
    return rows, meta


def statistics(rows):
    metrics = ("laplacian_variance", "mean_intensity", "rms_contrast",
               "any_channel_saturation_percent", "near_black_percent", "near_white_percent")
    output = {}
    for name in metrics:
        values = [r[name] for r in rows]
        if not np.isfinite(values).all():
            raise ValueError(f"Invalid measurement: {name}")
        output[name] = dict(zip(("min", "p25", "median", "p75", "max"),
                                np.percentile(values, [0, 25, 50, 75, 100]).tolist()))
    return output


def save(report, results, summary):
    summary["count"] = len(results)
    summary["global_statistics"] = statistics(results)
    summary["rings"] = {}
    review = []
    for ring in sorted({r["ring"] for r in results}):
        group = [r for r in results if r["ring"] == ring]
        summary["rings"][ring] = {"count": len(group), "statistics": statistics(group)}
        # Three examples per ranking are for visual review only.
        for metric, high in [("laplacian_variance", False), ("mean_intensity", False),
                             ("mean_intensity", True), ("any_channel_saturation_percent", True)]:
            for rank, row in enumerate(sorted(group, key=lambda r: r[metric], reverse=high)[:3], 1):
                review.append(dict(ring=ring, metric=metric, direction="high" if high else "low",
                                   rank=rank, value=row[metric], path=row["output_relative_path"]))
    for name, items in [("image_quality.csv", results), ("review_candidates.csv", review)]:
        with (report / name).open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    summary["finished_at"] = datetime.now().astimezone().isoformat()
    summary["status"] = "MEASUREMENTS_COMPLETE"
    (report / "quality_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    archive = report / "quality_reports.zip"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("image_quality.csv", "review_candidates.csv", "quality_summary.json"):
            z.write(report / name, name)
    print(f"Measured {len(results)} images. No automatic exclusions.")
    print("Reports:", archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Preprocessing run ID")
    args = parser.parse_args()
    if Path(args.run).name != args.run or not args.run.startswith("preprocessing-"):
        parser.error("Supply a preprocessing run ID.")
    cfg = read_json(ROOT / "config.json")
    reports = (ROOT / cfg["report_folder"]).resolve()
    if ROOT not in reports.parents or any(reports.is_relative_to((ROOT / cfg[k]).resolve())
                                          for k in ("raw_folder", "processed_folder")):
        raise ValueError("Unsafe report directory.")
    folder = reports / args.run
    rows, meta = plan(folder, cfg)
    from aakriti.image_quality import assess_image_quality
    from aakriti.ingestion import calculate_sha256
    from tqdm import tqdm
    import cv2
    start = datetime.now().astimezone()
    run = start.strftime("quality-%Y%m%d-%H%M%S-%f")
    results = []
    for row in tqdm(rows, desc="Global quality", unit="image"):
        path = ROOT / row["output_relative_path"]
        if calculate_sha256(path) != row["output_sha256"]:
            raise ValueError(f"Processed image changed: {path}")
        q = assess_image_quality(path)
        if (q["width"], q["height"]) != (int(row["processed_width"]), int(row["processed_height"])):
            raise ValueError(f"Dimension mismatch: {path}")
        record = {k: row[k] for k in ("object", "ring", "source_relative_path",
                                      "output_relative_path", "output_sha256", "resized")}
        record.update(width=q["width"], height=q["height"], region="global")
        for section in ("sharpness", "exposure", "contrast"):
            measures = q[section]
            if measures["measurement_region"] != "global" or measures["evaluated_pixels"] != q["width"] * q["height"]:
                raise ValueError(f"Unexpected pixel coverage: {path}")
            record.update(measures)
        results.append(record)
    report = reports / run
    report.mkdir(parents=True, exist_ok=False)
    save(report, results, dict(run_id=run, started_at=start.isoformat(), object=meta["object"],
         preprocessing_run=args.run, manifest_sha256=calculate_sha256(folder / "preprocessing_manifest.csv"),
         numpy=np.__version__, opencv=cv2.__version__, automatic_rejection=False,
         region="global", review_policy="Three examples per metric and direction per ring. Ties possible."))


if __name__ == "__main__":
    main()
