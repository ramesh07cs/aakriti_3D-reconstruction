"""Level 3.1: verify pinned Buddha pairing inputs."""
from __future__ import annotations

import csv
import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime
from itertools import combinations
from pathlib import Path

from verify_level2_checkpoint import (
    verify, sha, child, read_json, check
)

ROOT = Path(__file__).resolve().parents[1]

MASK_RUN = "runs/masking-full-u2net-20261218-145549-645721"

CATALOG = (
    "data/metadata/catalog-20261218-111125-674518/"
    "aakriti.sqlite"
)

CATALOG_SHA = "bbe8447b96e3ddd30bf3e1b8d674185103e42080a9ec5edf24b92f3e0eb8a955"

PINNED = {
    "run.json": "4c0969de62c54f5f1ffce96ad3ea83bf1095bb75c25f309f16b0c12e5cf36c99",
    "mask_manifest.csv": "44b17ff4af43bc80e19c117fd57a09aab4e7b4441835197464eb215800bb5417",
    "summary.json": "96cbfc3e2c216810ccae4d8535a5d52ed472efa25c55b075f411b1292f661496",
    "worker_run.json": "e4a2e1437b0d3d6a249082c58e2387d24bdf06443419d90379b3236565a34cc1",
}

RINGS = {
    "bottom": 35,
    "mid": 33,
    "top": 28,
}


def csv_rows(path):
    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open(
        "x",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def audit_pairs(db, codes):
    expected = set(combinations(sorted(codes), 2))
    seen = set()

    for a, b, distance in db.execute(
        "SELECT image_a,image_b,hamming FROM pairs"
    ):
        key = (a, b)

        check(
            key in expected and key not in seen,
            f"Invalid or duplicate pair: {key}"
        )

        check(
            distance == (codes[a] ^ codes[b]).bit_count(),
            f"Incorrect dHash distance: {key}"
        )

        seen.add(key)

    check(
        seen == expected,
        "Exhaustive pair set is incomplete"
    )

    return len(seen)


def main():
    root = ROOT.resolve()
    dest = (root / MASK_RUN).resolve()
    catalog = child(root, CATALOG)
    config = read_json(child(root, "config.json"))

    check(
        config["first_object"] == "Buddha",
        "Unexpected first object"
    )

    check(
        set(RINGS) <= set(config["rings"]),
        "Expected rings missing"
    )

    check(
        config["preprocessing"]["max_long_edge"] == 2048,
        "Unexpected working image size configuration"
    )

    processed = (
        root / config["processed_folder"]
    ).resolve()

    check(
        processed.is_relative_to(root),
        "Invalid processed folder"
    )

    print("Checking pinned provenance...", flush=True)

    check(
        sha(catalog) == CATALOG_SHA,
        "Pinned catalog digest mismatch"
    )

    for name, digest in PINNED.items():
        check(
            sha(child(dest, name)) == digest,
            f"Pinned digest mismatch: {name}"
        )

    run = read_json(child(dest, "run.json"))

    check(
        child(root, run["catalog"]) == catalog,
        "Incorrect linked catalog"
    )

    check(
        run["config_sha256"] == sha(root / "config.json"),
        "Config differs from masking run"
    )

    print(
        "Checking existing images and masks...",
        flush=True
    )

    verify(root, dest)

    masks = csv_rows(
        child(dest, "mask_manifest.csv")
    )

    inputs = csv_rows(
        child(dest, "input_manifest.csv")
    )

    refs = {
        r["image_id"]: r
        for r in inputs
    }

    check(
        len(inputs) == len(refs) == len(masks) == 96
        and refs.keys() == {r["image_id"] for r in masks},
        "Input and mask manifest IDs differ"
    )

    with closing(
        sqlite3.connect(
            catalog.as_uri() + "?mode=ro",
            uri=True
        )
    ) as db:

        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")

        actual = {
            r["image_id"]: dict(r)
            for r in db.execute("""
                SELECT
                    i.image_id,
                    i.session_id,
                    i.source_path,
                    i.preview_id,
                    i.ring,
                    p.dhash
                FROM images i
                JOIN processed p USING(image_id)
                JOIN sessions s USING(session_id)
                WHERE s.object_id = 'Buddha'
            """)
        }

        check(
            actual.keys() == refs.keys(),
            "Catalog view identity mismatch"
        )

        codes = {
            uid: int(row["dhash"], 16)
            for uid, row in actual.items()
        }

        check(
            all(
                0 <= code < 2**256
                for code in codes.values()
            ),
            "Invalid 256-bit dHash"
        )

        exhaustive_count = audit_pairs(db, codes)

    check(
        exhaustive_count == 4560,
        "Unexpected exhaustive pair count"
    )

    rows = []

    for mask in masks:
        uid = mask["image_id"]
        ref = refs[uid]
        cat = actual[uid]

        for key in (
            "preview_id",
            "ring",
            "png_path",
            "width",
            "height",
            "sha256",
            "session_id"
        ):
            check(
                mask[key] == ref[key],
                f"Manifest disagreement: {uid} {key}"
            )

        for key in (
            "preview_id",
            "ring",
            "session_id"
        ):
            check(
                mask[key] == cat[key],
                f"Catalog disagreement: {uid} {key}"
            )

        check(
            cat["session_id"] == "Buddha-S01",
            "Unexpected session"
        )

        ring = mask["ring"]
        preview = mask["preview_id"]

        check(
            ring in RINGS,
            f"Invalid ring: {ring}"
        )

        index = int(
            preview.rsplit("-", 1)[1]
        )

        check(
            preview == f"{ring.upper()}-{index:03d}",
            f"Invalid preview ID: {preview}"
        )

        check(
            max(
                int(mask["width"]),
                int(mask["height"])
            ) <= 2048,
            f"Resolution exceeds limit: {preview}"
        )

        check(
            child(
                root,
                mask["png_path"]
            ).is_relative_to(processed),
            f"Invalid working path: {preview}"
        )

        check(
            mask["review_status"] == "PENDING",
            f"Unexpected review status: {preview}"
        )

        rows.append({
            **mask,
            "mask_path": child(
                dest,
                mask["mask_path"]
            ).relative_to(root).as_posix(),
            "source_path": cat["source_path"],
            "filename_order": index,
            "whole_image_dhash_hex": f"{codes[uid]:064x}",
        })

    rows.sort(
        key=lambda r: (
            r["ring"],
            r["filename_order"]
        )
    )

    for ring, count in RINGS.items():
        group = [
            r for r in rows
            if r["ring"] == ring
        ]

        check(
            [r["filename_order"] for r in group]
            == list(range(1, count + 1)),
            f"Missing or duplicate index: {ring}"
        )

    flagged = sum(
        bool(r["review_flags"])
        for r in rows
    )

    check(
        flagged == 46,
        "Unexpected review flag count"
    )

    out = root / "runs" / datetime.now().strftime(
        "pairing-inputs-%Y%m%d-%H%M%S-%f"
    )

    out.mkdir(exist_ok=False)

    manifest = out / "input_manifest.csv"

    write_csv(manifest, rows)

    summary = {
        "status": "PASS",
        "stage": "level_3_1",
        "object": "Buddha",
        "session_id": "Buddha-S01",
        "images": len(rows),
        "ring_counts": dict(
            Counter(r["ring"] for r in rows)
        ),
        "exhaustive_pairs_verified": exhaustive_count,
        "review_flagged_images": flagged,
        "automatic_exclusions": 0,
        "visual_review": "PENDING",
        "ordering_basis": (
            "Filename-sorted preview IDs, "
            "not verified camera poses"
        ),
        "mask_path_basis": "project root",
        "catalog": CATALOG,
        "catalog_sha256": CATALOG_SHA,
        "mask_run": MASK_RUN,
        "pinned_sha256": PINNED,
        "config_sha256": sha(root / "config.json"),
        "input_manifest_sha256": sha(manifest),
        "verifier_sha256": sha(Path(__file__)),
        "level2_verifier_sha256": sha(
            root / "scripts" / "verify_level2_checkpoint.py"
        ),
    }

    with (out / "summary.json").open(
        "x",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    print("\n===== LEVEL 3.1 INPUT VERIFICATION =====")
    print("Status: PASS (technical checks only)")
    print(f"Images: {len(rows)}")
    print(f"Rings: {summary['ring_counts']}")
    print(f"Exhaustive pairs verified: {exhaustive_count}")
    print(f"Review flagged: {flagged}")
    print("Exclusions: 0")
    print("Visual review: PENDING")
    print(f"Manifest SHA-256: {summary['input_manifest_sha256']}")
    print(f"Run: {out.relative_to(root).as_posix()}")


if __name__ == "__main__":
    main()
