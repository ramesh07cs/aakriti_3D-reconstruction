"""Aakriti Level 14.4.1 - Connected PatchMatch pilot preparation."""

import hashlib
import itertools
import json
import math
import shutil

from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pycolmap as pc

from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[1]

AUDIT = (
    ROOT / "runs"
    / "dense-workspace-hybrid-20261219-122318-415928"
    / "workspace-audit-20261219-122647-754526"
    / "summary.json"
)

AUDIT_HASH = (
    "1e9c1154ed862ed619420a260ec96caea"
    "9643d3423187d5bae65537d66669e77"
)

CONFIG = ROOT / "configs/level14_dense_v1.json"

CONFIG_HASH = (
    "526c7dba81b592759f31a5c79c5cc373a"
    "4d6fe8411de693db73f7e0b9c278b7a"
)

TARGET = 12
MIN_RING = 2
MIN_SOURCES = 3
MAX_SOURCES = 8
MIN_SHARED = 25
MIN_ANGLE = 2.0
MAX_ANGLE = 70.0


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def relative(path):
    return path.relative_to(ROOT).as_posix()


def pair(a, b):
    return tuple(sorted((a, b)))


def verify_provenance():
    require(
        sha256(AUDIT) == AUDIT_HASH,
        "Workspace audit fingerprint mismatch",
    )

    require(
        sha256(CONFIG) == CONFIG_HASH,
        "Dense configuration fingerprint mismatch",
    )

    audit = read_json(AUDIT)

    require(
        audit["status"] == "PASS"
        and audit["stage"] == "14.3",
        "Workspace audit not successful",
    )

    for name, digest in audit["source_workspace_sha256"].items():
        require(
            sha256(ROOT / name) == digest,
            f"Source workspace changed: {name}",
        )

    for name, digest in audit["output_sha256"].items():
        require(
            sha256(ROOT / name) == digest,
            f"Workspace audit artifact changed: {name}",
        )

    diagnostics = read_json(
        AUDIT.parent / "image_diagnostics.json"
    )

    print("Level 14.3 provenance: PASS")

    return audit, diagnostics


def collect_foreground_tracks(rec, diagnostics):
    images = {
        rec.images[i].name: rec.images[i]
        for i in rec.reg_image_ids()
    }

    points = set(rec.points3D.keys())

    require(len(images) == 96, "Expected 96 registered images")

    metadata = {
        row["working_name"]: row
        for row in diagnostics
    }

    require(
        set(images) == set(metadata),
        "Image metadata mismatch",
    )

    tracks = {}
    centers = {}

    for name, image in images.items():
        row = metadata[name]

        with Image.open(ROOT / row["mask_path"]) as im:
            mask = np.asarray(im.convert("L"))

        selected = set()

        for p in image.points2D:
            pid = int(p.point3D_id)

            if pid not in points:
                continue

            u, v = p.xy

            if not np.isfinite([u, v]).all():
                continue

            x = math.floor(u)
            y = math.floor(v)

            if (
                0 <= x < mask.shape[1]
                and 0 <= y < mask.shape[0]
                and mask[y, x] == 255
            ):
                selected.add(pid)

        tracks[name] = selected

        centers[name] = np.asarray(
            image.projection_center(), dtype=np.float64
        )

    print("Distinct foreground-supported tracks collected: 96/96")

    return metadata, tracks, centers


def build_pair_graph(rec, tracks, centers):
    names = sorted(tracks)
    edges = {}
    candidate_records = []

    xyz = {
        int(i): np.asarray(p.xyz, dtype=np.float64)
        for i, p in rec.points3D.items()
    }

    for a, b in itertools.combinations(names, 2):
        shared = tracks[a] & tracks[b]
        count = len(shared)

        angle = None
        eligible = False
        score = 0.0

        if count >= MIN_SHARED:
            points = np.asarray(
                [xyz[i] for i in sorted(shared)]
            )

            ra = centers[a] - points
            rb = centers[b] - points

            na = np.linalg.norm(ra, axis=1)
            nb = np.linalg.norm(rb, axis=1)

            valid = (na > 1e-12) & (nb > 1e-12)

            if valid.any():
                cosine = (
                    np.sum(ra[valid] * rb[valid], axis=1)
                    / (na[valid] * nb[valid])
                )

                angles = np.degrees(
                    np.arccos(np.clip(cosine, -1, 1))
                )

                angle = float(np.median(angles))

                eligible = (
                    MIN_ANGLE <= angle <= MAX_ANGLE
                )

                if eligible:
                    score = float(
                        count * min(angle / 8.0, 1.0)
                    )

        record = {
            "image_a": a,
            "image_b": b,
            "shared_foreground_points": count,
            "median_triangulation_angle_deg": angle,
            "eligible": eligible,
            "score": score,
        }

        candidate_records.append(record)

        if eligible:
            edges[(a, b)] = record

    print("Evaluated image pairs:", len(candidate_records))
    print("Eligible overlap edges:", len(edges))

    return edges, candidate_records


def build_source_lists(selected, edges):
    """Build a connected, reciprocal graph with capped degrees."""

    neighbors = {name: set() for name in selected}

    parents = {name: name for name in selected}

    def find(x):
        while parents[x] != x:
            x = parents[x]
        return x

    ranked = sorted(
        (
            (a, b, edges[pair(a, b)]["score"])
            for a, b in itertools.combinations(sorted(selected), 2)
            if pair(a, b) in edges
        ),
        key=lambda r: (-r[2], r[0], r[1]),
    )

    # First construct a connected backbone.

    for a, b, _ in ranked:
        if (
            find(a) != find(b)
            and len(neighbors[a]) < MAX_SOURCES
            and len(neighbors[b]) < MAX_SOURCES
        ):
            parents[find(b)] = find(a)
            neighbors[a].add(b)
            neighbors[b].add(a)

    if len({find(x) for x in selected}) != 1:
        return None

    # Then add stronger remaining edges where capacity permits.

    for a, b, _ in ranked:
        if (
            b not in neighbors[a]
            and len(neighbors[a]) < MAX_SOURCES
            and len(neighbors[b]) < MAX_SOURCES
        ):
            neighbors[a].add(b)
            neighbors[b].add(a)

    if min(map(len, neighbors.values())) < MIN_SOURCES:
        return None

    return neighbors


def choose_pilot(metadata, edges):
    names = sorted(metadata)
    best = None

    # Try each image as a deterministic starting point.

    for seed in names:
        selected = [seed]

        while len(selected) < TARGET:
            counts = Counter(
                metadata[x]["ring"] for x in selected
            )

            deficits = sum(
                max(0, MIN_RING - counts[r])
                for r in ("bottom", "mid", "top")
            )

            slots = TARGET - len(selected)

            candidates = []

            for name in names:
                if name in selected:
                    continue

                ring = metadata[name]["ring"]

                if slots <= deficits and counts[ring] >= MIN_RING:
                    continue

                links = [
                    edges[pair(name, x)]["score"]
                    for x in selected
                    if pair(name, x) in edges
                ]

                if not links:
                    continue

                priority = (
                    int(counts[ring] < MIN_RING),
                    len(links),
                    sum(links),
                )

                candidates.append((priority, name))

            if not candidates:
                break

            candidates.sort(
                key=lambda z: (
                    -z[0][0],
                    -z[0][1],
                    -z[0][2],
                    z[1],
                )
            )

            selected.append(candidates[0][1])

        if len(selected) != TARGET:
            continue

        counts = Counter(
            metadata[x]["ring"] for x in selected
        )

        if any(
            counts[r] < MIN_RING
            for r in ("bottom", "mid", "top")
        ):
            continue

        neighbors = build_source_lists(selected, edges)

        if neighbors is None:
            continue

        strength = sum(
            edges[pair(a, b)]["score"]
            for a in neighbors
            for b in neighbors[a]
            if a < b
        )

        rating = (
            min(map(len, neighbors.values())),
            sum(map(len, neighbors.values())),
            strength,
        )

        if best is None or rating > best[0]:
            best = rating, selected, neighbors

    require(
        best is not None,
        "No suitable connected 12-view pilot found"
    )

    return best[1], best[2]


def make_contact_sheet(source, selected, metadata, neighbors, target):
    sheet = Image.new("RGB", (1000, 840), "white")
    draw = ImageDraw.Draw(sheet)

    for i, name in enumerate(selected):
        x = (i % 4) * 250
        y = (i // 4) * 280

        with Image.open(source / "images" / name) as im:
            thumb = ImageOps.contain(
                im.convert("RGB"), (232, 238)
            )

        sheet.paste(
            thumb,
            (x + (250 - thumb.width) // 2, y + 30),
        )

        label = (
            f"{metadata[name]['preview_id']} | "
            f"sources={len(neighbors[name])}"
        )

        draw.text((x + 8, y + 8), label, fill="black")

    sheet.save(target)


def main():
    audit, diagnostics = verify_provenance()

    source = ROOT / audit["workspace"]

    rec = pc.Reconstruction(str(source / "sparse"))

    require(rec.is_valid(), "Invalid source reconstruction")

    metadata, tracks, centers = collect_foreground_tracks(
        rec, diagnostics
    )

    edges, candidates = build_pair_graph(
        rec, tracks, centers
    )

    selected, neighbors = choose_pilot(metadata, edges)

    ring_counts = Counter(
        metadata[name]["ring"] for name in selected
    )

    print("\n===== SELECTED PILOT =====")

    for name in selected:
        print(
            metadata[name]["preview_id"],
            "| sources:", len(neighbors[name]),
            "| foreground tracks:", len(tracks[name]),
        )

    print("Ring distribution:", dict(ring_counts))

    # Create an independent workspace copy.

    run = ROOT / "runs" / (
        "dense-pilot-hybrid-"
        + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )

    run.mkdir()

    workspace = run / "workspace"

    shutil.copytree(source, workspace)

    # Ensure copied inputs differ only in the configurations
    # intentionally changed below.

    for name, digest in audit["source_workspace_sha256"].items():
        original_file = ROOT / name
        copied_file = workspace / original_file.relative_to(source)

        require(
            sha256(copied_file) == digest,
            f"Workspace copy differs: {copied_file}",
        )

    # Write explicit dependency-closed source lists.

    patch_lines = []

    for name in selected:
        ranked_sources = sorted(
            neighbors[name],
            key=lambda x: (
                -edges[pair(name, x)]["score"], x
            ),
        )

        patch_lines.extend([
            name,
            ", ".join(ranked_sources),
        ])

    patch_file = workspace / "stereo/patch-match.cfg"
    fusion_file = workspace / "stereo/fusion.cfg"

    patch_file.write_text(
        "\n".join(patch_lines) + "\n",
        encoding="utf-8",
    )

    fusion_file.write_text(
        "\n".join(selected) + "\n",
        encoding="utf-8",
    )

    require(
        all(
            set(neighbors[name]).issubset(selected)
            for name in selected
        ),
        "Missing source-view depth dependencies",
    )

    selected_edges = [
        edges[pair(a, b)]
        for a in selected
        for b in neighbors[a]
        if a < b
    ]

    save_json(run / "candidate_pairs.json", candidates)
    save_json(run / "selected_pairs.json", selected_edges)

    selected_records = [
        {
            "image_name": name,
            "preview_id": metadata[name]["preview_id"],
            "ring": metadata[name]["ring"],
            "foreground_tracks": len(tracks[name]),
            "source_images": sorted(neighbors[name]),
        }
        for name in selected
    ]

    save_json(run / "pilot_images.json", selected_records)

    make_contact_sheet(
        source, selected, metadata, neighbors,
        run / "pilot_contact_sheet.png"
    )

    # Verify the original source workspace remains unchanged.

    for name, digest in audit["source_workspace_sha256"].items():
        require(
            sha256(ROOT / name) == digest,
            f"Original workspace changed: {name}",
        )

    summary = {
        "stage": "14.4.1",
        "status": "PASS",
        "branch": "hybrid",
        "source_audit": relative(AUDIT),
        "source_audit_sha256": AUDIT_HASH,
        "configuration_sha256": CONFIG_HASH,
        "workspace": relative(workspace),
        "candidate_pairs_evaluated": len(candidates),
        "eligible_edges": len(edges),
        "reference_images": len(selected),
        "ring_distribution": dict(ring_counts),
        "minimum_source_views": min(
            map(len, neighbors.values())
        ),
        "maximum_source_views": max(
            map(len, neighbors.values())
        ),
        "selected_pair_edges": len(selected_edges),
        "minimum_shared_foreground_points": MIN_SHARED,
        "triangulation_angle_limits_deg": [
            MIN_ANGLE, MAX_ANGLE
        ],
        "source_depth_dependency_closure": True,
        "source_graph_connected": True,
        "patch_match_cfg_sha256": sha256(patch_file),
        "fusion_cfg_sha256": sha256(fusion_file),
        "original_workspace_unchanged": True,
        "mask_visual_approval": "PENDING",
        "mask_used_for_selection_only": True,
        "patchmatch_execution": "NOT_RUN",
        "output_sha256": {
            relative(p): sha256(p)
            for p in sorted(run.iterdir())
            if p.is_file()
        },
    }

    path = run / "summary.json"
    save_json(path, summary)

    print("\n===== LEVEL 14.4.1 PILOT PREPARATION: PASS =====")
    print("Candidate pairs:", len(candidates))
    print("Eligible overlap edges:", len(edges))
    print("Reference images:", len(selected))
    print("Selected pair edges:", len(selected_edges))
    print("Ring counts:", dict(ring_counts))
    print("Minimum sources:", summary["minimum_source_views"])
    print("Maximum sources:", summary["maximum_source_views"])
    print("Source graph connected: PASS")
    print("Source-depth dependency closure: PASS")
    print("Original workspace unchanged: PASS")
    print("PatchMatch execution: NOT_RUN")
    print("Run:", relative(run))
    print("Summary SHA256:", sha256(path))


if __name__ == "__main__":
    main()
