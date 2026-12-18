"""Generate and save Buddha candidate and recovery pair manifests."""

import csv
import hashlib
import json
import math
import sys

from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from aakriti.candidate_pairs import (
    PARAMETERS,
    generate_candidates,
    pair_key,
)


INPUT_RUN = (
    ROOT / "runs"
    / "pairing-inputs-20261218-161151-801359"
)

SIMILARITY_RUN = (
    ROOT / "runs"
    / "foreground-similarity-20261218-162021-272932"
)

INPUT_SHA = (
    "d14ed10555199daf32aea96e2eebf64a804"
    "aee3e05cd24506ee34c9a359b2204"
)

SIMILARITY_SHA = (
    "3d567b052126432654b4e6ef26f4a50abd"
    "8aa135aecefc22b7941f8133dec3ad"
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    check(bool(rows), f"Empty output: {path}")

    with path.open(
        "x", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def main():

    input_file = INPUT_RUN / "input_manifest.csv"

    similarity_file = (
        SIMILARITY_RUN / "foreground_similarity.csv"
    )

    check(
        sha(input_file) == INPUT_SHA,
        "Input manifest hash mismatch"
    )

    check(
        sha(similarity_file) == SIMILARITY_SHA,
        "Similarity manifest hash mismatch"
    )

    images = read_csv(input_file)
    similarity_rows = read_csv(similarity_file)

    image_map = {
        r["image_id"]: r for r in images
    }

    check(
        len(images) == len(image_map) == 96,
        "Invalid image count or duplicate IDs"
    )

    check(
        {r["session_id"] for r in images}
        == {"Buddha-S01"},
        "Unexpected session"
    )

    ring_counts = Counter(
        r["ring"] for r in images
    )

    check(
        dict(ring_counts) == {
            "bottom": 35,
            "mid": 33,
            "top": 28,
        },
        "Unexpected ring counts"
    )

    similarities = {}

    for row in similarity_rows:

        a = row["image_id_a"]
        b = row["image_id_b"]

        key = pair_key(a, b)

        check(
            key == (a, b),
            "Noncanonical pair ordering"
        )

        check(
            a in image_map and b in image_map,
            "Unknown image ID"
        )

        check(
            key not in similarities,
            "Duplicate similarity pair"
        )

        for side, uid in (("a", a), ("b", b)):
            for field in ("preview_id", "ring"):
                check(
                    row[f"{field}_{side}"]
                    == image_map[uid][field],
                    "Pair metadata mismatch"
                )

        for field in (
            "hsv_similarity",
            "dhash_similarity",
            "hog_similarity",
            "aspect_similarity",
            "combined_similarity",
        ):
            score = float(row[field])

            check(
                math.isfinite(score)
                and 0 <= score <= 1,
                f"Invalid score: {field}"
            )

        similarities[key] = row

    expected = set(
        combinations(sorted(image_map), 2)
    )

    check(
        set(similarities) == expected
        and len(expected) == 4560,
        "Incomplete exhaustive pair set"
    )

    print("Generating candidate pairs...")

    selected, evidence = generate_candidates(
        images, similarities
    )

    candidates = []
    recovery = []

    strategy_counts = Counter()
    selected_ring_counts = Counter()

    for key in sorted(similarities):

        row = similarities[key]
        reasons = sorted(selected.get(key, set()))
        records = evidence.get(key, [])

        output = {
            **row,
            "selected": bool(reasons),
            "selection_reasons": (
                "|".join(reasons)
                if reasons else "exhaustive_fallback"
            ),
            "retrieval_best_rank": (
                min(r["rank"] for r in records)
                if records else ""
            ),
            "retrieval_evidence_json": json.dumps(
                records, sort_keys=True
            ),
            "geometry_verified": False,
        }

        if reasons:

            candidates.append(output)

            strategy_counts.update(reasons)

            selected_ring_counts[
                row["ring_pair"]
            ] += 1

        else:
            recovery.append(output)

    # Deterministic order for processing and recovery.
    def priority(row):
        return (
            -float(row["combined_similarity"]),
            row["image_id_a"],
            row["image_id_b"],
        )

    candidates.sort(key=priority)
    recovery.sort(key=priority)

    candidate_keys = {
        pair_key(
            r["image_id_a"], r["image_id_b"]
        )
        for r in candidates
    }

    recovery_keys = {
        pair_key(
            r["image_id_a"], r["image_id_b"]
        )
        for r in recovery
    }

    check(
        not candidate_keys.intersection(recovery_keys),
        "Candidate/recovery overlap"
    )

    check(
        candidate_keys | recovery_keys == expected,
        "Pair partition is incomplete"
    )

    check(
        len(candidate_keys) == len(candidates)
        and len(recovery_keys) == len(recovery),
        "Duplicate output pairs"
    )

    covered = {
        uid
        for key in candidate_keys
        for uid in key
    }

    check(
        covered == set(image_map),
        "Some images have no candidate pairs"
    )

    run = ROOT / "runs" / (
        "candidate-pairs-"
        + datetime.now().strftime(
            "%Y%m%d-%H%M%S-%f"
        )
    )

    run.mkdir(parents=True, exist_ok=False)

    candidate_file = run / "candidate_pairs.csv"
    recovery_file = run / "recovery_pairs.csv"

    write_csv(candidate_file, candidates)
    write_csv(recovery_file, recovery)

    total = len(expected)

    reduction = (
        1 - len(candidates) / total
    ) * 100

    summary = {
        "status": "PASS",
        "stage": "level_3_3",
        "input_run": INPUT_RUN.relative_to(ROOT).as_posix(),
        "similarity_run": SIMILARITY_RUN.relative_to(ROOT).as_posix(),
        "input_manifest_sha256": INPUT_SHA,
        "similarity_file_sha256": SIMILARITY_SHA,
        "images": len(images),
        "covered_images": len(covered),
        "exhaustive_pairs": total,
        "candidate_pairs": len(candidates),
        "recovery_pairs": len(recovery),
        "pair_count_reduction_percent": reduction,
        "parameters": PARAMETERS,
        "strategy_counts": dict(strategy_counts),
        "candidate_ring_counts": dict(
            selected_ring_counts
        ),
        "candidate_file_sha256": sha(candidate_file),
        "recovery_file_sha256": sha(recovery_file),
        "generator_sha256": sha(Path(__file__)),
        "module_sha256": sha(
            ROOT / "src/aakriti/candidate_pairs.py"
        ),
        "automatic_image_exclusions": 0,
        "graph_connectivity_verified": False,
        "geometry_verified": False,
        "visual_review": "PENDING",
    }

    (run / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n===== LEVEL 3.3 CANDIDATE PAIRS =====")
    print("Status: PASS")
    print("Images:", len(images))
    print("Covered images:", len(covered))
    print("Exhaustive pairs:", total)
    print("Candidate pairs:", len(candidates))
    print("Recovery pairs:", len(recovery))
    print(f"Pair count reduction: {reduction:.2f}%")

    print("\nSelection strategies:")

    for name, count in sorted(
        strategy_counts.items()
    ):
        print(f"  {name}: {count}")

    print("\nCandidate ring combinations:")

    for name, count in sorted(
        selected_ring_counts.items()
    ):
        print(f"  {name}: {count}")

    print("\nGraph connectivity: PENDING")
    print("Geometric verification: PENDING")
    print("Run:", run.relative_to(ROOT))


if __name__ == "__main__":
    main()
