"""Aakriti Level 1.8B. Make a versioned set of working PNGs from one integrity run.

Place in scripts/ beside verify_dataset.py. Run from the project root.
The integrity CSV and its sibling summary must describe the same single object.
Use --plan-only to inspect the mapping without creating any files.
"""
import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import PIL
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aakriti.ingestion import calculate_sha256
from aakriti.preprocessing import calculate_target_size, preprocess_image


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, indent=2, ensure_ascii=False)
        out.write("\n")


def project_dir(value):
    path = (ROOT / value).resolve()
    require(ROOT in path.parents, f"Expected a project subfolder: {path}")
    return path


def relative(path):
    return path.relative_to(ROOT).as_posix()


def make_plan(csv_path, cfg, obj):
    """Validate membership, ring counts and destinations before any conversion."""
    summary = read_json(csv_path.with_name("integrity_summary.json"))
    require(summary["overall_status"] == "PASS", "Use a passing integrity run.")
    require(summary["run_id"] == csv_path.parent.name, "Integrity folder and run ID differ.")
    require(obj in cfg["objects"], f"Unknown object: {obj}")
    with csv_path.open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    require(rows and len(rows) == summary["total_images"] == summary["integrity_passed"],
            "Integrity CSV count does not match the summary.")
    counts = Counter(row["ring"] for row in rows)
    expected = {k: v["passed"] for k, v in summary["ring_analysis"].items()}
    require(dict(counts) == expected, "Ring counts do not match the integrity summary.")

    raw = project_dir(cfg["raw_folder"])
    settings = cfg["preprocessing"]
    require(settings["allow_upscale"] is False, "Disable upscaling for this run.")
    require(settings["output_format"] == "PNG", "This batch requires PNG output.")
    require(settings["normalize_exif_orientation"] is True, "Enable EXIF normalization.")
    limit = settings["max_long_edge"]
    require(type(limit) is int and limit > 0, "Invalid max_long_edge.")
    targets = set()
    plan = []
    for row in rows:
        ring, name = row["ring"], row["filename"]
        require(row["object"] == obj and ring in cfg["rings"], "Unexpected object or ring.")
        require(row["integrity_pass"].lower() == "true", f"Unverified image: {name}")
        for part in (obj, ring, name):
            require(part not in ("", ".", "..") and Path(part).name == part
                    and not any(c in part for c in "/\\:"), f"Unsafe path component: {part}")
        source = raw / obj / ring / name
        require(source.resolve() == source and source == ROOT / row["relative_path"],
                f"Unexpected source path: {name}")
        target = Path(obj) / ring / (Path(name).stem + ".png")
        key = target.as_posix().casefold()
        require(key not in targets, f"Two rows would create {target}")
        targets.add(key)
        width, height = int(row["width"]), int(row["height"])
        plan.append((row, source, target, max(width, height) > limit))
    return plan, summary


def convert(row, source, destination, settings):
    """Check the exact input, reuse the pilot, and check the resulting dimensions."""
    require(source.is_file(), f"Missing input: {source}")
    require(source.stat().st_size == int(row["actual_bytes"]), "Source size changed.")
    require(calculate_sha256(source) == row["actual_sha256"], "Source hash changed.")
    result = preprocess_image(source, destination, settings)
    require(result["source_sha256"] == row["actual_sha256"], "Source changed during processing.")
    require(result["status"] == "PASS" and result["pixel_verification"], "PNG check failed.")
    require((result["original_width"], result["original_height"]) ==
            (int(row["width"]), int(row["height"])), "Input dimensions changed.")
    expected = calculate_target_size(result["oriented_width"], result["oriented_height"],
                                     settings["max_long_edge"], False)
    require((result["processed_width"], result["processed_height"]) == expected,
            "Unexpected output size.")
    require(destination.is_file() and destination.stat().st_size == result["output_bytes"],
            "Missing or incomplete output.")
    result.update(object=row["object"], ring=row["ring"],
                  source_relative_path=relative(source),
                  output_relative_path=relative(destination))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integrity", type=Path, required=True, help="Path to image_integrity.csv")
    parser.add_argument("--object", dest="obj", required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    cfg = read_json(ROOT / "config.json")
    roots = [project_dir(cfg[k]) for k in ("raw_folder", "processed_folder", "report_folder")]
    for a in roots:
        require(roots.count(a) == 1 and not any(a in b.parents for b in roots),
                "Raw, processed and report directories must be separate.")
    raw, processed, reports = roots
    csv_path = args.integrity.resolve()
    plan, integrity = make_plan(csv_path, cfg, args.obj)
    settings = cfg["preprocessing"]
    predicted = sum(entry[3] for entry in plan)
    print(f"{args.obj}: {len(plan)} images, {predicted} to resize, "
          f"{len(plan)-predicted} to keep at native dimensions.")
    if args.plan_only:
        print("Plan only. No image data read or written.")
        return

    run = datetime.now().strftime("preprocessing-%Y%m%d-%H%M%S-%f")
    output = processed / run
    report = reports / run
    output.mkdir(parents=True, exist_ok=False)
    report.mkdir(parents=True, exist_ok=False)
    write_json(report / "config_snapshot.json", cfg)
    print("Output:", output)
    print("Reports:", report)
    summary = dict(run_id=run, object=args.obj, integrity_run_id=integrity["run_id"],
                   integrity_csv_sha256=calculate_sha256(csv_path),
                   started_at=datetime.now().astimezone().isoformat(), pillow=PIL.__version__,
                   settings=settings, output_directory=relative(output), planned=len(plan),
                   processed=0, resized=0, native_size=0, verified_pngs=0,
                   output_bytes=0, status="INCOMPLETE", error=None)
    rings, warnings = Counter(), Counter()
    fields = ("object ring source_relative_path output_relative_path source_sha256 "
              "output_sha256 original_width original_height exif_orientation "
              "oriented_width oriented_height processed_width processed_height "
              "scale_x scale_y resized pixel_verification output_bytes").split()
    current = None
    try:
        with (report / "preprocessing_manifest.csv").open(
            "x", newline="", encoding="utf-8-sig"
        ) as flat, (report / "transformations.jsonl").open("x", encoding="utf-8") as details:
            writer = csv.DictWriter(flat, fieldnames=fields)
            writer.writeheader()
            for row, source, target, _ in tqdm(plan, desc="Preprocessing", unit="image"):
                current = row["relative_path"]
                result = convert(row, source, output / target, settings)
                result["run_id"] = run
                details.write(json.dumps(result, ensure_ascii=False) + "\n")
                scaled = {**result, **result["coordinate_transform"]}
                writer.writerow({k: scaled[k] for k in fields})
                details.flush()
                flat.flush()
                summary["processed"] += 1
                summary["verified_pngs"] += int(result["pixel_verification"])
                summary["resized" if result["resized"] else "native_size"] += 1
                summary["output_bytes"] += result["output_bytes"]
                rings[row["ring"]] += 1
                warnings.update(w["category"] for w in result["warnings"])
        require(summary["resized"] == predicted, "Unexpected resize count.")
        require(summary["verified_pngs"] == len(plan), "Incomplete PNG verification.")
        summary["status"] = "PASS"
    except (Exception, KeyboardInterrupt) as exc:
        summary["status"] = "FAIL"
        summary["error"] = f"{current}: {type(exc).__name__}: {exc}"
        raise
    finally:
        summary.update(by_ring=dict(rings), warning_counts=dict(warnings),
                       finished_at=datetime.now().astimezone().isoformat())
        write_json(report / "preprocessing_summary.json", summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
