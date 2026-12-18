"""
Aakriti - Original dataset metadata inspection.

Reads original photographs without modifying them.
Generates timestamped CSV and JSON reports.
"""

import argparse
import csv
import json
import sys

from collections import Counter
from datetime import datetime
from pathlib import Path

from tqdm import tqdm


# --------------------------------------------------
# 1. Resolve project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

SRC = ROOT / "src"

sys.path.insert(0, str(SRC))

from aakriti.image_metadata import extract_image_metadata


# --------------------------------------------------
# 2. Supported input extensions
# --------------------------------------------------

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}


# --------------------------------------------------
# 3. Discover photographs
# --------------------------------------------------

def discover_images(source: Path) -> list[Path]:

    images = [
        path
        for path in source.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    return sorted(
        images,
        key=lambda path: path.relative_to(source).as_posix()
    )


# --------------------------------------------------
# 4. Count different metadata values
# --------------------------------------------------

def value_distribution(records: list[dict], field: str) -> dict:

    values = []

    for record in records:

        value = record.get(field)

        if value is None:
            value = "Unknown"

        values.append(str(value))

    return dict(Counter(values))


# --------------------------------------------------
# 5. Resolution distribution
# --------------------------------------------------

def resolution_distribution(
    records: list[dict],
    display: bool = False,
) -> dict:

    resolutions = []

    for record in records:

        if display:
            width = record["display_width"]
            height = record["display_height"]

        else:
            width = record["width"]
            height = record["height"]

        if width is None or height is None:
            resolutions.append("Unknown")

        else:
            resolutions.append(f"{width} x {height}")

    return dict(Counter(resolutions))


# --------------------------------------------------
# 6. Build statistical summary
# --------------------------------------------------

def build_summary(records: list[dict]) -> dict:

    summary = {
        "total_images": len(records),

        "folders": value_distribution(
            records, "source_folder"
        ),

        "header_status": value_distribution(
            records, "header_status"
        ),

        "exif_status": value_distribution(
            records, "exif_status"
        ),

        "formats": value_distribution(
            records, "format"
        ),

        "color_modes": value_distribution(
            records, "color_mode"
        ),

        "stored_resolutions": resolution_distribution(
            records
        ),

        "display_resolutions": resolution_distribution(
            records, display=True
        ),

        "orientations": value_distribution(
            records, "orientation"
        ),

        "camera_manufacturers": value_distribution(
            records, "camera_make"
        ),

        "camera_models": value_distribution(
            records, "camera_model"
        ),

        "lens_models": value_distribution(
            records, "lens_model"
        ),

        "focal_lengths_mm": value_distribution(
            records, "focal_length_mm"
        ),

        "focal_lengths_35mm": value_distribution(
            records, "focal_length_35mm"
        ),

        "digital_zoom_ratios": value_distribution(
            records, "digital_zoom_ratio"
        ),

        "software": value_distribution(
            records, "software"
        ),

        "capture_time_available": sum(
            record["capture_time"] is not None
            for record in records
        ),

        "capture_time_missing": sum(
            record["capture_time"] is None
            for record in records
        ),

        "folder_analysis": {},

        "errors": [],

        "notes": [
            "Header inspection only.",
            "Full pixel decoding has not been verified.",
            "Filename ordering is not verified capture order.",
            "Folder names are observed labels only.",
            "No photographs have been rejected.",
        ],
    }

    folders = sorted(
        {record["source_folder"] for record in records}
    )

    for folder in folders:

        group = [
            record
            for record in records
            if record["source_folder"] == folder
        ]

        sizes = [
            record["file_size_mib"]
            for record in group
            if record["file_size_mib"] is not None
        ]

        megapixels = [
            record["megapixels"]
            for record in group
            if record["megapixels"] is not None
        ]

        summary["folder_analysis"][folder] = {

            "image_count": len(group),

            "stored_resolutions": resolution_distribution(
                group
            ),

            "display_resolutions": resolution_distribution(
                group, display=True
            ),

            "orientations": value_distribution(
                group, "orientation"
            ),

            "camera_models": value_distribution(
                group, "camera_model"
            ),

            "focal_lengths_mm": value_distribution(
                group, "focal_length_mm"
            ),

            "digital_zoom_ratios": value_distribution(
                group, "digital_zoom_ratio"
            ),

            "exif_status": value_distribution(
                group, "exif_status"
            ),

            "capture_times_available": sum(
                record["capture_time"] is not None
                for record in group
            ),

            "min_file_size_mib": min(sizes) if sizes else None,

            "max_file_size_mib": max(sizes) if sizes else None,

            "average_file_size_mib": (
                round(sum(sizes) / len(sizes), 3)
                if sizes else None
            ),

            "min_megapixels": (
                min(megapixels) if megapixels else None
            ),

            "max_megapixels": (
                max(megapixels) if megapixels else None
            ),
        }

    for record in records:

        if record["error"] is not None:

            summary["errors"].append({
                "relative_path": record["relative_path"],
                "error": record["error"],
            })

    return summary


# --------------------------------------------------
# 7. Save CSV metadata
# --------------------------------------------------

def save_csv(records: list[dict], output_path: Path):

    with output_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys()),
        )

        writer.writeheader()

        writer.writerows(records)


# --------------------------------------------------
# 8. Save JSON summary
# --------------------------------------------------

def save_json(summary: dict, output_path: Path):

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )


# --------------------------------------------------
# 9. Main execution
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Inspect original Aakriti image metadata."
    )

    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Original photograph directory.",
    )

    args = parser.parse_args()

    source = args.source.expanduser().resolve()

    if not source.is_dir():

        raise SystemExit(
            f"Dataset directory does not exist: {source}"
        )

    config_path = ROOT / "config.json"

    config = json.loads(
        config_path.read_text(encoding="utf-8-sig")
    )

    report_root = (
        ROOT / config["report_folder"]
    ).resolve()

    if (
        report_root == source
        or source in report_root.parents
    ):

        raise SystemExit(
            "Report directory must be outside the original dataset."
        )

    print("\n===== AAKRITI METADATA INSPECTION =====")

    print(f"Project root: {ROOT}")

    print(f"Dataset source: {source}")

    images = discover_images(source)

    print(f"Discovered images: {len(images)}")

    if not images:

        raise SystemExit(
            "No supported image files found."
        )

    run_id = datetime.now().strftime(
        "metadata-%Y%m%d-%H%M%S-%f"
    )

    report_dir = report_root / run_id

    report_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    records = []

    for image_path in tqdm(
        images,
        desc="Inspecting photographs",
        unit="image",
    ):

        relative_path = image_path.relative_to(source)

        metadata = extract_image_metadata(image_path)

        record = {
            "source_folder": relative_path.parent.as_posix(),
            "relative_path": relative_path.as_posix(),
            **metadata,
        }

        records.append(record)

    summary = build_summary(records)

    summary["run_id"] = run_id

    summary["source_directory"] = str(source)

    summary["generated_at"] = (
        datetime.now().astimezone().isoformat()
    )

    csv_path = report_dir / "image_metadata.csv"

    json_path = report_dir / "metadata_summary.json"

    save_csv(records, csv_path)

    save_json(summary, json_path)

    print("\n===== METADATA SUMMARY =====")

    print(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False,
        )
    )

    print("\n===== SAVED REPORTS =====")

    print(f"CSV:  {csv_path}")

    print(f"JSON: {json_path}")

    print("\n===== INSPECTION COMPLETE =====")


if __name__ == "__main__":

    main()