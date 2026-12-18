"""
Aakriti - Full dataset integrity verification.

Checks ingested photographs against an ingestion manifest.
Verifies file hashes and fully decodes image pixels.

Original photographs are never modified.
"""

import argparse
import csv
import json
import sys

from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image, __version__ as pillow_version
from tqdm import tqdm


# --------------------------------------------------
# 1. Resolve project root
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from aakriti.image_integrity import verify_image_integrity
from aakriti.ingestion import calculate_sha256


# --------------------------------------------------
# 2. Load ingestion manifest
# --------------------------------------------------

def load_manifest(manifest_path: Path) -> list[dict]:

    if not manifest_path.is_file():

        raise FileNotFoundError(
            f"Manifest does not exist: {manifest_path}"
        )

    with manifest_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        records = list(csv.DictReader(file))

    if not records:

        raise ValueError("The ingestion manifest is empty.")

    required_fields = {
        "object",
        "ring",
        "filename",
        "destination_relative_path",
        "destination_bytes",
        "destination_sha256",
        "verified",
    }

    if not required_fields.issubset(records[0]):

        raise ValueError(
            "Manifest is missing required columns."
        )

    paths = set()

    for record in records:

        if record["verified"].lower() != "true":

            raise ValueError(
                f"Unverified ingestion record: "
                f"{record['filename']}"
            )

        key = record[
            "destination_relative_path"
        ].casefold()

        if key in paths:

            raise ValueError(
                f"Duplicate manifest path: {key}"
            )

        paths.add(key)

    return records


# --------------------------------------------------
# 3. Verify one ingested photograph
# --------------------------------------------------

def verify_record(
    record: dict,
    raw_root: Path,
) -> dict:

    relative_path = Path(
        record["destination_relative_path"]
    )

    if relative_path.is_absolute():

        raise ValueError(
            f"Expected a relative path: {relative_path}"
        )

    image_path = (
        ROOT / relative_path
    ).resolve()

    if not image_path.is_relative_to(raw_root):

        raise ValueError(
            f"Image outside raw dataset: {image_path}"
        )

    expected_hash = record["destination_sha256"]

    expected_bytes = int(record["destination_bytes"])

    result = {
        "object": record["object"],
        "ring": record["ring"],
        "relative_path": relative_path.as_posix(),
        "filename": record["filename"],
        "expected_bytes": expected_bytes,
        "actual_bytes": None,
        "expected_sha256": expected_hash,
        "actual_sha256": None,
        "hash_match": False,
        "size_match": False,
        "format": None,
        "width": None,
        "height": None,
        "megapixels": None,
        "color_mode": None,
        "decode_success": False,
        "large_image_warning": False,
        "warning_count": 0,
        "warning_messages": [],
        "status": "pending",
        "error_type": None,
        "error_message": None,
        "integrity_pass": False,
    }

    try:

        if not image_path.is_file():

            raise FileNotFoundError(
                f"Missing photograph: {image_path}"
            )

        actual_bytes = image_path.stat().st_size

        actual_hash = calculate_sha256(image_path)

        result["actual_bytes"] = actual_bytes

        result["actual_sha256"] = actual_hash

        result["size_match"] = (
            actual_bytes == expected_bytes
        )

        result["hash_match"] = (
            actual_hash == expected_hash
        )

        if not (
            result["size_match"]
            and result["hash_match"]
        ):

            result["status"] = "content_changed"

            result["error_type"] = "IntegrityMismatch"

            result["error_message"] = (
                "Current photograph differs from "
                "the ingestion manifest."
            )

            return result

        decoding = verify_image_integrity(image_path)

        result.update(decoding)

        result["integrity_pass"] = (
            result["decode_success"]
            and result["hash_match"]
            and result["size_match"]
        )

    except OSError as exc:

        result["status"] = "file_read_failed"

        result["error_type"] = type(exc).__name__

        result["error_message"] = str(exc)

    return result


# --------------------------------------------------
# 4. Generate summary statistics
# --------------------------------------------------

def build_summary(results: list[dict]) -> dict:

    total = len(results)

    passed = sum(
        row["integrity_pass"]
        for row in results
    )

    failed = total - passed

    summary = {
        "total_images": total,

        "integrity_passed": passed,

        "integrity_failed": failed,

        "integrity_pass_percentage": round(
            passed / total * 100,
            3,
        ),

        "successful_decodes": sum(
            row["decode_success"]
            for row in results
        ),

        "matching_hashes": sum(
            row["hash_match"]
            for row in results
        ),

        "matching_file_sizes": sum(
            row["size_match"]
            for row in results
        ),

        "large_image_warnings": sum(
            row["large_image_warning"]
            for row in results
        ),

        "images_with_warnings": sum(
            row["warning_count"] > 0
            for row in results
        ),

        "total_warning_messages": sum(
            row["warning_count"]
            for row in results
        ),

        "status_distribution": dict(
            Counter(row["status"] for row in results)
        ),

        "ring_analysis": {},

        "failed_images": [],

        "pillow_version": pillow_version,

        "pillow_max_image_pixels": Image.MAX_IMAGE_PIXELS,

        "overall_status": (
            "PASS" if failed == 0 else "REVIEW_REQUIRED"
        ),
    }

    rings = sorted(
        {row["ring"] for row in results}
    )

    for ring in rings:

        group = [
            row for row in results
            if row["ring"] == ring
        ]

        summary["ring_analysis"][ring] = {

            "total": len(group),

            "passed": sum(
                row["integrity_pass"]
                for row in group
            ),

            "failed": sum(
                not row["integrity_pass"]
                for row in group
            ),

            "large_image_warnings": sum(
                row["large_image_warning"]
                for row in group
            ),
        }

    for row in results:

        if not row["integrity_pass"]:

            summary["failed_images"].append({

                "path": row["relative_path"],

                "status": row["status"],

                "error_type": row["error_type"],

                "error_message": row["error_message"],
            })

    return summary


# --------------------------------------------------
# 5. Main program
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Verify Aakriti dataset integrity."
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to verified ingestion manifest.",
    )

    args = parser.parse_args()

    manifest_path = args.manifest.resolve()

    config = json.loads(
        (ROOT / "config.json").read_text(
            encoding="utf-8-sig"
        )
    )

    raw_root = (
        ROOT / config["raw_folder"]
    ).resolve()

    report_root = (
        ROOT / config["report_folder"]
    ).resolve()

    records = load_manifest(manifest_path)

    ingestion_summary_path = (
        manifest_path.parent / "ingestion_summary.json"
    )

    ingestion_summary = json.loads(
        ingestion_summary_path.read_text(
            encoding="utf-8-sig"
        )
    )

    if ingestion_summary["status"] != "PASS":

        raise SystemExit(
            "The ingestion run did not pass verification."
        )

    if len(records) != ingestion_summary["verified_images"]:

        raise SystemExit(
            "Manifest count differs from ingestion summary."
        )

    if (
        not report_root.is_relative_to(ROOT)
        or report_root.is_relative_to(raw_root)
    ):

        raise SystemExit(
            "Invalid report output location."
        )

    run_id = datetime.now().strftime(
        "integrity-%Y%m%d-%H%M%S-%f"
    )

    report_dir = report_root / run_id

    report_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    csv_path = (
        report_dir / "image_integrity.csv"
    )

    json_path = (
        report_dir / "integrity_summary.json"
    )

    print("\n===== DATASET INTEGRITY VERIFICATION =====")

    print("Manifest:", manifest_path)

    print("Photographs:", len(records))

    print("Pillow version:", pillow_version)

    print("Pixel warning threshold:", Image.MAX_IMAGE_PIXELS)

    print("Processing mode: Sequential")

    results = []

    with csv_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = None

        for record in tqdm(
            records,
            desc="Verifying photographs",
            unit="image",
        ):

            result = verify_record(
                record,
                raw_root,
            )

            results.append(result)

            csv_record = result.copy()

            csv_record["warning_messages"] = json.dumps(
                result["warning_messages"],
                ensure_ascii=False,
            )

            if writer is None:

                writer = csv.DictWriter(
                    file,
                    fieldnames=list(csv_record.keys()),
                )

                writer.writeheader()

            writer.writerow(csv_record)

            file.flush()

    summary = build_summary(results)

    summary["run_id"] = run_id

    summary["ingestion_run_id"] = (
        ingestion_summary["run_id"]
    )

    summary["manifest_sha256"] = calculate_sha256(
        manifest_path
    )

    summary["timestamp"] = (
        datetime.now().astimezone().isoformat()
    )

    json_path.write_text(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n===== INTEGRITY SUMMARY =====")

    print(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False,
        )
    )

    print("\n===== SAVED REPORTS =====")

    print("CSV:", csv_path)

    print("JSON:", json_path)

    if summary["integrity_failed"] > 0:

        raise SystemExit(
            "Some photographs require investigation."
        )

    print("\n===== VERIFICATION COMPLETE =====")


if __name__ == "__main__":
    main()