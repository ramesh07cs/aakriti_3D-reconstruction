"""Validate candidate graph structure and preserve diagnostics."""

import csv
import hashlib
import json
import statistics

from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

INPUT_RUN = (
    ROOT / "runs"
    / "pairing-inputs-20261218-161151-801359"
)

PAIR_RUN = (
    ROOT / "runs"
    / "candidate-pairs-20261218-162353-574359"
)

INPUT_SHA = (
    "d14ed10555199daf32aea96e2eebf64a804"
    "aee3e05cd24506ee34c9a359b2204"
)

RINGS = ("bottom", "mid", "top")

COLORS = {
    "bottom": "#D97706",
    "mid": "#16A34A",
    "top": "#2563EB",
}


def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open(
        "x", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)


def validate_pairs(rows, image_map, selected):

    keys = set()

    for row in rows:

        a = row["image_id_a"]
        b = row["image_id_b"]

        check(a != b, "Self pair detected")
        check(a < b, "Noncanonical pair")
        check(
            a in image_map and b in image_map,
            "Unknown image ID"
        )

        check(
            (a, b) not in keys,
            "Duplicate pair"
        )

        check(
            row["selected"].lower()
            == str(selected).lower(),
            "Selection status mismatch"
        )

        for side, uid in (("a", a), ("b", b)):

            for field in ("ring", "preview_id"):

                check(
                    row[f"{field}_{side}"]
                    == image_map[uid][field],
                    "Pair metadata mismatch"
                )

        keys.add((a, b))

    return keys


def save_visualizations(graph, images, run):

    # Rows represent capture rings, not camera poses.
    positions = {}

    for height, ring in enumerate(RINGS):

        group = sorted(
            [r for r in images if r["ring"] == ring],
            key=lambda r: int(r["filename_order"])
        )

        for i, row in enumerate(group):

            positions[row["image_id"]] = (
                i / max(len(group) - 1, 1),
                height
            )

    fig, ax = plt.subplots(figsize=(16, 8))

    same_ring = []
    cross_ring = []

    for a, b in graph.edges():

        if graph.nodes[a]["ring"] == graph.nodes[b]["ring"]:
            same_ring.append((a, b))
        else:
            cross_ring.append((a, b))

    nx.draw_networkx_edges(
        graph, positions,
        edgelist=cross_ring,
        edge_color="#64748B",
        alpha=0.10,
        width=0.7,
        ax=ax
    )

    nx.draw_networkx_edges(
        graph, positions,
        edgelist=same_ring,
        edge_color="#334155",
        alpha=0.45,
        width=1.0,
        ax=ax
    )

    nx.draw_networkx_nodes(
        graph, positions,
        node_color=[
            COLORS[graph.nodes[n]["ring"]]
            for n in graph.nodes()
        ],
        node_size=65,
        ax=ax
    )

    for height, ring in enumerate(RINGS):
        ax.text(
            -0.035, height,
            ring.upper(),
            ha="right",
            va="center",
            fontweight="bold"
        )

    ax.set_title(
        "Buddha candidate graph: 96 images, 934 pairs"
    )

    ax.set_xlim(-0.15, 1.05)
    ax.set_ylim(-0.4, 2.4)
    ax.axis("off")

    fig.text(
        0.5, 0.02,
        "Filename-order layout; not estimated camera poses.",
        ha="center"
    )

    fig.savefig(
        run / "candidate_graph.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Degree distribution.
    degrees = [
        d for _, d in graph.degree()
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        degrees,
        bins=np.arange(
            min(degrees) - 0.5,
            max(degrees) + 1.5
        ),
        color="#0D9488",
        edgecolor="white"
    )

    ax.axvline(
        statistics.mean(degrees),
        color="#DC2626",
        linestyle="--",
        label="Mean degree"
    )

    ax.set_xlabel("Candidate connections per image")
    ax.set_ylabel("Number of images")
    ax.set_title("Candidate graph degree distribution")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        run / "degree_distribution.png",
        dpi=180
    )

    plt.close(fig)

    # Adjacency matrix, ordered by ring and filename.
    ordered = sorted(
        images,
        key=lambda r: (
            RINGS.index(r["ring"]),
            int(r["filename_order"])
        )
    )

    ids = [r["image_id"] for r in ordered]

    matrix = nx.to_numpy_array(
        graph, nodelist=ids,
        weight=None, dtype=np.uint8
    )

    fig, ax = plt.subplots(figsize=(9, 9))

    ax.imshow(
        matrix,
        cmap="Blues",
        interpolation="nearest",
        vmin=0,
        vmax=1
    )

    for boundary in (34.5, 67.5):

        ax.axhline(
            boundary,
            color="#DC2626",
            linewidth=1
        )

        ax.axvline(
            boundary,
            color="#DC2626",
            linewidth=1
        )

    ax.set_xticks(
        [17, 51, 81.5],
        ["Bottom", "Mid", "Top"]
    )

    ax.set_yticks(
        [17, 51, 81.5],
        ["Bottom", "Mid", "Top"]
    )

    ax.set_title("Candidate adjacency matrix")

    fig.tight_layout()

    fig.savefig(
        run / "adjacency_matrix.png",
        dpi=180
    )

    plt.close(fig)


def main():

    print("Checking pinned manifests...")

    input_file = INPUT_RUN / "input_manifest.csv"

    candidate_file = PAIR_RUN / "candidate_pairs.csv"
    recovery_file = PAIR_RUN / "recovery_pairs.csv"

    source_summary = json.loads(
        (PAIR_RUN / "summary.json").read_text(
            encoding="utf-8-sig"
        )
    )

    check(
        source_summary["status"] == "PASS",
        "Source candidate run did not pass"
    )

    check(
        sha(input_file) == INPUT_SHA,
        "Input manifest hash mismatch"
    )

    check(
        source_summary["input_manifest_sha256"]
        == INPUT_SHA,
        "Source input linkage mismatch"
    )

    check(
        sha(candidate_file)
        == source_summary["candidate_file_sha256"],
        "Candidate file hash mismatch"
    )

    check(
        sha(recovery_file)
        == source_summary["recovery_file_sha256"],
        "Recovery file hash mismatch"
    )

    images = read_csv(input_file)
    candidates = read_csv(candidate_file)
    recovery = read_csv(recovery_file)

    image_map = {
        r["image_id"]: r for r in images
    }

    check(
        len(images) == len(image_map) == 96,
        "Unexpected image count"
    )

    check(
        Counter(r["ring"] for r in images)
        == {"bottom": 35, "mid": 33, "top": 28},
        "Unexpected ring counts"
    )

    check(
        {r["session_id"] for r in images}
        == {"Buddha-S01"},
        "Unexpected session"
    )

    candidate_keys = validate_pairs(
        candidates, image_map, True
    )

    recovery_keys = validate_pairs(
        recovery, image_map, False
    )

    expected = set(
        combinations(sorted(image_map), 2)
    )

    check(
        len(candidate_keys) == 934,
        "Unexpected candidate count"
    )

    check(
        len(recovery_keys) == 3626,
        "Unexpected recovery count"
    )

    check(
        not candidate_keys & recovery_keys,
        "Candidate/recovery overlap"
    )

    check(
        candidate_keys | recovery_keys == expected,
        "Incomplete exhaustive partition"
    )

    print("Building candidate graph...")

    graph = nx.Graph()

    for row in images:

        graph.add_node(
            row["image_id"],
            preview_id=row["preview_id"],
            ring=row["ring"],
            filename_order=int(row["filename_order"]),
            review_flags=row["review_flags"],
            review_status=row["review_status"]
        )

    for row in candidates:

        graph.add_edge(
            row["image_id_a"],
            row["image_id_b"],
            similarity=float(
                row["combined_similarity"]
            ),
            reasons=row["selection_reasons"]
        )

    components = sorted(
        nx.connected_components(graph),
        key=lambda c: (-len(c), sorted(c))
    )

    isolated = sorted(nx.isolates(graph))

    bridges = sorted(
        tuple(sorted(edge))
        for edge in nx.bridges(graph)
    )

    articulation = sorted(
        nx.articulation_points(graph)
    )

    connected = nx.is_connected(graph)

    node_rows = []

    for uid, data in graph.nodes(data=True):

        neighbor_rings = Counter(
            graph.nodes[n]["ring"]
            for n in graph.neighbors(uid)
        )

        within = neighbor_rings[data["ring"]]

        cross = graph.degree(uid) - within

        node_rows.append({
            "image_id": uid,
            "preview_id": data["preview_id"],
            "ring": data["ring"],
            "degree": graph.degree(uid),
            "within_ring_degree": within,
            "cross_ring_degree": cross,
            "bottom_neighbors": neighbor_rings["bottom"],
            "mid_neighbors": neighbor_rings["mid"],
            "top_neighbors": neighbor_rings["top"],
            "articulation_point": uid in articulation,
            "review_flags": data["review_flags"],
            "review_status": data["review_status"],
        })

    node_rows.sort(
        key=lambda r: (
            r["degree"],
            r["preview_id"]
        )
    )

    no_cross = [
        r["preview_id"]
        for r in node_rows
        if r["cross_ring_degree"] == 0
    ]

    missing_target_ring = []

    for row in node_rows:

        for ring in RINGS:

            if ring == row["ring"]:
                continue

            if row[f"{ring}_neighbors"] == 0:

                missing_target_ring.append({
                    "preview_id": row["preview_id"],
                    "missing_ring": ring,
                })

    degrees = [
        r["degree"] for r in node_rows
    ]

    ring_diagnostics = {}

    for ring in RINGS:

        nodes = [
            uid for uid, data
            in graph.nodes(data=True)
            if data["ring"] == ring
        ]

        subgraph = graph.subgraph(nodes)

        ring_diagnostics[ring] = {
            "images": len(nodes),
            "within_ring_edges": subgraph.number_of_edges(),
            "connected": nx.is_connected(subgraph),
            "mean_total_degree": statistics.mean(
                graph.degree(uid) for uid in nodes
            ),
        }

    ring_counts = Counter(
        "-".join(sorted([
            graph.nodes[a]["ring"],
            graph.nodes[b]["ring"]
        ]))
        for a, b in graph.edges()
    )

    check(
        dict(ring_counts)
        == source_summary["candidate_ring_counts"],
        "Ring pair count mismatch"
    )

    check(
        sum(degrees) == 2 * graph.number_of_edges(),
        "Handshaking theorem failed"
    )

    passed = (
        connected
        and not isolated
        and not no_cross
        and not missing_target_ring
        and all(
            item["connected"]
            for item in ring_diagnostics.values()
        )
    )

    run = ROOT / "runs" / (
        "candidate-graph-"
        + datetime.now().strftime(
            "%Y%m%d-%H%M%S-%f"
        )
    )

    run.mkdir(parents=True, exist_ok=False)

    write_csv(
        run / "node_diagnostics.csv",
        node_rows,
        list(node_rows[0])
    )

    nx.write_graphml(
        graph,
        run / "candidate_graph.graphml"
    )

    save_visualizations(
        graph, images, run
    )

    summary = {
        "status": "PASS" if passed else "FAIL",
        "stage": "level_3_4",
        "input_run": INPUT_RUN.relative_to(ROOT).as_posix(),
        "candidate_run": PAIR_RUN.relative_to(ROOT).as_posix(),
        "input_manifest_sha256": INPUT_SHA,
        "candidate_file_sha256": sha(candidate_file),
        "recovery_file_sha256": sha(recovery_file),
        "verifier_sha256": sha(Path(__file__)),
        "networkx_version": nx.__version__,
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "recovery_pairs": len(recovery),
        "connected": connected,
        "connected_components": len(components),
        "component_sizes": [
            len(c) for c in components
        ],
        "isolated_images": len(isolated),
        "bridges": len(bridges),
        "bridge_pairs": [
            [image_map[a]["preview_id"],
             image_map[b]["preview_id"]]
            for a, b in bridges
        ],
        "articulation_points": len(articulation),
        "articulation_preview_ids": [
            image_map[uid]["preview_id"]
            for uid in articulation
        ],
        "minimum_degree": min(degrees),
        "median_degree": statistics.median(degrees),
        "mean_degree": statistics.mean(degrees),
        "maximum_degree": max(degrees),
        "graph_density": nx.density(graph),
        "diameter": nx.diameter(graph)
            if connected else None,
        "average_shortest_path_length":
            nx.average_shortest_path_length(graph)
            if connected else None,
        "images_without_cross_ring_links": no_cross,
        "missing_target_ring_links": missing_target_ring,
        "ring_diagnostics": ring_diagnostics,
        "candidate_ring_counts": dict(ring_counts),
        "visual_review": "PENDING",
        "geometric_verification": False,
        "note": (
            "Candidate connectivity only; "
            "not verified geometric connectivity."
        ),
    }

    summary["output_sha256"] = {
        p.name: sha(p)
        for p in sorted(run.iterdir())
        if p.is_file()
    }

    (run / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n===== LEVEL 3.4 GRAPH VERIFICATION =====")

    for key in (
        "status",
        "nodes",
        "edges",
        "connected_components",
        "component_sizes",
        "isolated_images",
        "bridges",
        "articulation_points",
        "minimum_degree",
        "median_degree",
        "mean_degree",
        "maximum_degree",
        "graph_density",
        "diameter",
        "average_shortest_path_length",
        "images_without_cross_ring_links",
        "missing_target_ring_links",
    ):
        print(f"{key}: {summary[key]}")

    print("\nWithin-ring connectivity:")

    for ring, info in ring_diagnostics.items():
        print(ring, info)

    print("\nFive lowest-degree images:")

    for row in node_rows[:5]:
        print(
            row["preview_id"],
            "degree:", row["degree"],
            "cross-ring:", row["cross_ring_degree"]
        )

    print("\nGeometric verification: PENDING")
    print("Run:", run.relative_to(ROOT))

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
