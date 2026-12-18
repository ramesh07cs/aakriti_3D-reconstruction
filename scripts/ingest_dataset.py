"""
Aakriti - Dataset ingestion entry point.

Copies original photographs to the project raw dataset.
Verifies every file using SHA-256.
Creates timestamped ingestion reports.
"""

import argparse
import csv
import json
import sys

from collections import Counter
from datetime import datetime
from pathlib import Path

from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from aakriti.ingestion import copy_and_verify


def main():

    parser = argparse.ArgumentParser(
        description="Safely ingest original Aakriti photographs."
    )

    parser.add_argument(
        "--source",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--object",
        required=True,
        dest="object_name",
    )

    parser.add_argument(
        "--expected-count",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Perform copying after preflight inspection.",
    )

    args = parser.parse_args()

    config = json.loads(
        (ROOT / "config.json").read_text(
            encoding="utf-8-sig"
        )
    )

    source = args.source.expanduser().resolve()

    if not source.is_dir():
        raise SystemExit(
            f"Source folder missing: {source}"
        )

    if args.object_name not in config["objects"]:
        raise SystemExit(
            f"Unrecognized object: {args.object_name}"
        )

    raw_root = (
        ROOT / config["raw_folder"]
    ).resolve()

    destination_root = (
        raw_root / args.object_name
    ).resolve()

    report_root = (
        ROOT / config["report_folder"]
    ).resolve()

    if (
        not raw_root.is_relative_to(ROOT)
        or not destination_root.is_relative_to(raw_root)
        or not report_root.is_relative_to(ROOT)
    ):
        raise SystemExit(
            "Configured destination is outside the project."
        )

    for target in (destination_root, report_root):

        if (
            source == target
            or source in target.parents
            or target in source.parents
        ):
            raise SystemExit(
                "Source and project output directories overlap."
            )

    rings = {
        ring.casefold(): ring
        for ring in config["rings"]
    }

    if "mid" in rings:
        rings["centered"] = rings["mid"]

    image_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".tif",
        ".tiff",
        ".webp",
    }

    plan = []

    destination_keys = set()

    unsupported = []

    for path in sorted(source.rglob("*")):

        if path.is_symlink():
            raise SystemExit(
                f"Symbolic link found: {path}"
            )

        if not path.is_file():
            continue

        relative = path.relative_to(source)

        if path.suffix.lower() not in image_extensions:

            unsupported.append(
                relative.as_posix()
            )

            continue

        if len(relative.parts) != 2:
            raise SystemExit(
                f"Unexpected source structure: {relative}"
            )

        source_ring = relative.parts[0].casefold()

        if source_ring not in rings:
            raise SystemExit(
                f"Unrecognized ring: {relative}"
            )

        ring = rings[source_ring]

        destination = (
            destination_root / ring / path.name
        )

        if not destination.resolve().is_relative_to(
            destination_root
        ):
            raise SystemExit(
                f"Unsafe destination: {destination}"
            )

        key = str(destination).casefold()

        if key in destination_keys:
            raise SystemExit(
                f"Duplicate destination: {destination}"
            )

        destination_keys.add(key)

        plan.append(
            (path, destination, ring)
        )

    ring_counts = Counter(
        ring for _, _, ring in plan
    )

    print("\n===== INGESTION PREFLIGHT =====")

    print("Object:", args.object_name)

    print("Source:", source)

    print("Destination:", destination_root)

    print("Discovered photographs:", len(plan))

    print("Expected photographs:", args.expected_count)

    print("Ring counts:", dict(ring_counts))

    print("Unsupported entries:", unsupported)

    if args.expected_count <= 0:
        raise SystemExit(
            "Expected count must be positive."
        )

    if len(plan) != args.expected_count:
        raise SystemExit(
            "Image count mismatch. No copying performed."
        )

    if unsupported:
        raise SystemExit(
            "Review unsupported files before ingestion."
        )

    if not args.apply:

        print("\nDRY RUN ONLY")

        print("No files were copied.")

        print("Use --apply to perform ingestion.")

        return

    run_id = datetime.now().strftime(
        "ingestion-%Y%m%d-%H%M%S-%f"
    )

    report_dir = report_root / run_id

    report_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    manifest_path = (
        report_dir / "ingestion_manifest.csv"
    )

    summary_path = (
        report_dir / "ingestion_summary.json"
    )

    fieldnames = [
        "object",
        "ring",
        "filename",
        "source_relative_path",
        "destination_relative_path",
        "source_bytes",
        "destination_bytes",
        "source_sha256",
        "destination_sha256",
        "verified",
        "action",
        "error",
    ]

    actions = Counter()

    verified_rings = Counter()

    verified_bytes = 0

    failure = None

    with manifest_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for source_file, destination, ring in tqdm(
            plan,
            desc="Copying and verifying",
            unit="image",
        ):

            record = {
                "object": args.object_name,
                "ring": ring,
                "filename": source_file.name,
                "source_relative_path":
                    source_file.relative_to(
                        source
                    ).as_posix(),
                "destination_relative_path":
                    destination.relative_to(
                        ROOT
                    ).as_posix(),
                "error": "",
            }

            try:

                result = copy_and_verify(
                    source_file,
                    destination,
                )

                record.update(result)

                actions[result["action"]] += 1

                verified_rings[ring] += 1

                verified_bytes += result["source_bytes"]

            except Exception as exc:

                failure = (
                    f"{source_file}: "
                    f"{type(exc).__name__}: {exc}"
                )

                record["verified"] = False

                record["action"] = "failed"

                record["error"] = failure

                actions["failed"] += 1

            writer.writerow(record)

            file.flush()

            if failure is not None:
                break

    verified_count = sum(
        verified_rings.values()
    )

    success = (
        failure is None
        and verified_count == len(plan)
    )

    summary = {
        "run_id": run_id,
        "timestamp":
            datetime.now().astimezone().isoformat(),
        "object": args.object_name,
        "source_directory": str(source),
        "destination_directory": str(destination_root),
        "hash_algorithm": "SHA-256",
        "planned_images": len(plan),
        "verified_images": verified_count,
        "verified_by_ring": dict(verified_rings),
        "actions": dict(actions),
        "verified_bytes": verified_bytes,
        "verified_size_mib": round(
            verified_bytes / (1024 ** 2),
            3,
        ),
        "status": "PASS" if success else "FAIL",
        "error": failure,
    }

    summary_path.write_text(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n===== INGESTION SUMMARY =====")

    print(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False,
        )
    )

    print("\n===== REPORTS =====")

    print("Manifest:", manifest_path)

    print("Summary:", summary_path)

    if not success:

        raise SystemExit(
            "Ingestion stopped. Review the failure report."
        )


if __name__ == "__main__":
    main()


    