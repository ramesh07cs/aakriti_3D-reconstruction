"""Level 3 - candidate pairing (generalized). Preserved: foreground similarity weights
(HOG 0.40, dHash 0.30, HSV 0.20, aspect 0.10), sequential window 3, adjacent-ring top 6,
non-adjacent top 3, directional retrieval union, loop closure where the configuration declares a
closed loop, and no minimum similarity threshold. Exhaustive pairs are N(N-1)/2.

Stages: l03_inputs -> l03_similarity -> l03_candidates -> l03_graph.
Candidate-graph connectivity is NOT proof of geometric reconstruction connectivity.
"""
import json
import math
import sqlite3
import statistics
import time
from collections import Counter
from contextlib import closing
from itertools import combinations

import numpy as np

from ..capture import check_pairing_support, loop_closure_by_ring, ring_levels, supplementary_groups
from ..fileio import sha256_file
from ..methodology import FOREGROUND_WEIGHTS, PAIRING, PREPROCESSING, SIMILARITY_SCORE_NOTE
from ..pairing import generate_candidates, pair_key
from ..research import stage_run
from .common import Inputs, exhaustive_pairs, require, ring_counts, script_path
from .level1 import S_PREVIEWS
from .level1_catalog import S_CATALOG, S_CATALOG_VERIFY
from .level2 import S_FULL, S_MASKVERIFY, S_PILOT, _catalog_images, read_mask

S_PAIR_INPUTS, S_FGSIM, S_CANDIDATES, S_GRAPH = "l03_inputs", "l03_similarity", "l03_candidates", "l03_graph"
SCRIPT = script_path(__file__)
L2_UPSTREAM = [S_PREVIEWS, S_CATALOG, S_CATALOG_VERIFY, S_PILOT, S_FULL, S_MASKVERIFY]
PAIR_PARAMETERS = {k: v for k, v in PAIRING.items() if k != "minimum_similarity_threshold"}
SIM_FIELDS = ("hsv_similarity", "dhash_similarity", "hog_similarity", "aspect_similarity", "combined_similarity")


# --------------------------------------------------------------------------------------
# 3.1 pairing inputs
# --------------------------------------------------------------------------------------
def run_pairing_inputs(session, *, execution_class):
    cfg = session.config
    with stage_run(session, S_PAIR_INPUTS, script=SCRIPT, upstream=L2_UPSTREAM, execution_class=execution_class,
                   parameters={"within_ring_order": cfg.within_ring_order, "max_long_edge": PREPROCESSING["max_long_edge"],
                               "capture_order": cfg.capture_order}) as (run, rec):
        inputs = Inputs(session, run)
        masks = inputs.rows(S_FULL, "mask_manifest")
        full_dir = inputs.path(S_FULL, "mask_manifest").parent
        catalog_rows, catalog = _catalog_images(session, inputs)
        previews = {r["preview_id"]: r for r in inputs.rows(S_PREVIEWS, "preview_index")}
        with closing(sqlite3.connect(catalog.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            source = {r["image_id"]: r["source_path"] for r in db.execute("SELECT image_id,source_path FROM images")}
            dhash = {r["image_id"]: int(r["dhash"], 16) for r in db.execute("SELECT image_id,dhash FROM processed")}
            pairs = [tuple(r) for r in db.execute("SELECT image_a,image_b,hamming FROM pairs")]
        ids = {r["image_id"] for r in catalog_rows}
        n = len(ids)
        require(len(masks) == len({m["image_id"] for m in masks}) == n and {m["image_id"] for m in masks} == ids,
                "mask manifest and catalog image sets differ")
        require({r["session_id"] for r in catalog_rows} == {cfg.session_id}, "catalog session differs from configuration")
        counts = ring_counts(catalog_rows)
        check_pairing_support(cfg, counts)  # raises UnsupportedCaptureStructure; nothing is silently changed
        ref = {r["image_id"]: r for r in catalog_rows}
        out, approvals = [], session.state.latest(session.state.load(), S_MASKVERIFY)["approval"]
        for m in masks:
            c = ref[m["image_id"]]
            for key in ("preview_id", "ring", "png_path", "width", "height", "sha256", "session_id"):
                require(str(m[key]) == str(c[key]), f"manifest disagreement: {m['image_id']} {key}")
            ring, pid = m["ring"], m["preview_id"]
            require(ring in ring_levels(cfg), f"invalid ring: {ring}")
            index = int(pid.rsplit("-", 1)[1])
            require(pid == f"{ring.upper()}-{index:03d}", f"invalid preview id: {pid}")
            require(max(int(m["width"]), int(m["height"])) <= PREPROCESSING["max_long_edge"], f"resolution exceeds limit: {pid}")
            require(m["review_status"] == "PENDING", f"unexpected per-row review status: {pid}")
            seq = previews[pid]["sequence_order"]
            require(seq != "", f"no sequence order recorded for {pid}")
            require(previews[pid]["sequence_basis"] == cfg.within_ring_order["basis"],
                    "ordering basis in Level 1 differs from the current configuration (stale)")
            image = session.guard.resolve(m["png_path"])
            mask = full_dir / m["mask_path"]
            require(sha256_file(image) == m["sha256"], f"working image changed: {pid}")
            read_mask(mask, (int(m["width"]), int(m["height"])), m["mask_sha256"])
            out.append({**m, "mask_path": session.guard.to_rel(mask), "source_path": source[m["image_id"]],
                        "filename_order": index, "sequence_order": int(seq),
                        "whole_image_dhash_hex": f"{dhash[m['image_id']]:064x}"})
        out.sort(key=lambda r: (r["ring"], r["filename_order"]))
        for ring, count in counts.items():
            group = [r for r in out if r["ring"] == ring]
            require([r["filename_order"] for r in group] == list(range(1, count + 1)), f"missing or duplicate index: {ring}")
            require(sorted(r["sequence_order"] for r in group) == list(range(1, count + 1)),
                    f"sequence order is not a permutation of 1..{count} in ring {ring}")
        require(len(pairs) == exhaustive_pairs(n) and all((dhash[a] ^ dhash[b]).bit_count() == h for a, b, h in pairs),
                "catalog exhaustive pairs inconsistent")
        run.write_rows("input_manifest.csv", out, "input_manifest")
        flagged = sum(bool(r["review_flags"]) for r in out)
        basis = cfg.within_ring_order["basis"]
        summary = {"object": cfg.object_id, "session_id": cfg.session_id, "images": n, "ring_counts": counts,
                   "exhaustive_pairs_verified": exhaustive_pairs(n), "review_flagged_images": flagged,
                   "automatic_exclusions": 0, "visual_review": "PENDING",
                   "ordering_basis": ("Declared in configuration: " + basis + "; loop closure per group="
                                      + json.dumps(loop_closure_by_ring(cfg), sort_keys=True)
                                      + ". Not verified camera poses."),
                   "loop_closure_by_ring": loop_closure_by_ring(cfg),
                   "supplementary_groups": supplementary_groups(cfg),
                   "methodology_approval": cfg.within_ring_order.get("methodology_approval"),
                   "mask_approval": approvals, "capture_structure_supported": True}
        run.write_json("pairing_inputs_summary.json", summary, "pairing_inputs_summary")
        rec.measure("images", n, "images")
        rec.measure("ring_counts", counts, "images")
        rec.measure("exhaustive_pairs", exhaustive_pairs(n), "pairs")
        rec.measure("review_flagged_images", flagged, "images")
        rec.measure("loop_closure_by_ring", loop_closure_by_ring(cfg), None)
        rec.measure("supplementary_groups", supplementary_groups(cfg), "rings")
        rec.validate("capture structure supported by the preserved pairing method", True)
        rec.limit("Within-ring order is only as reliable as the declared basis; angles are not inferred.")
    return run.attempt, session.state.status(S_PAIR_INPUTS)


# --------------------------------------------------------------------------------------
# 3.2 foreground similarity
# --------------------------------------------------------------------------------------
def run_foreground_similarity(session, *, execution_class):
    import cv2
    from aakriti.foreground_similarity import WEIGHTS, compare_descriptors, extract_descriptor
    require(WEIGHTS == FOREGROUND_WEIGHTS, "foreground weights differ from the preserved methodology")
    cfg = session.config
    with stage_run(session, S_FGSIM, script=SCRIPT, upstream=[S_PAIR_INPUTS], execution_class=execution_class,
                   parameters={"weights": FOREGROUND_WEIGHTS, "opencv": cv2.__version__,
                               "numpy": np.__version__}) as (run, rec):
        inputs = Inputs(session, run)
        rows = inputs.rows(S_PAIR_INPUTS, "input_manifest")
        n = len(rows)
        require(n >= 2 and len({r["image_id"] for r in rows}) == n, "invalid image set")
        rows.sort(key=lambda r: r["image_id"])
        started, descriptors = time.perf_counter(), {}
        for r in rows:
            image_path, mask_path = session.guard.resolve(r["png_path"]), session.guard.resolve(r["mask_path"])
            require(sha256_file(image_path) == r["sha256"], f"image hash mismatch: {r['preview_id']}")
            require(sha256_file(mask_path) == r["mask_sha256"], f"mask hash mismatch: {r['preview_id']}")
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            require(image is not None and mask is not None, f"cannot decode {r['preview_id']}")
            require(image.shape[:2] == (int(r["height"]), int(r["width"])), "image dimensions changed")
            descriptors[r["image_id"]] = extract_descriptor(image, mask)
        ordered = [descriptors[r["image_id"]] for r in rows]
        npz = run.path("descriptors.npz")
        np.savez_compressed(npz, image_ids=np.array([r["image_id"] for r in rows]),
                            hsv=np.stack([d["hsv"] for d in ordered]), dhash=np.stack([d["dhash"] for d in ordered]),
                            hog=np.stack([d["hog"] for d in ordered]), aspect=np.array([d["aspect"] for d in ordered]))
        run.register_output(npz, "descriptors")
        results, pair_counts = [], Counter()
        for a, b in combinations(rows, 2):
            scores = compare_descriptors(descriptors[a["image_id"]], descriptors[b["image_id"]])
            ring_pair = "-".join(sorted([a["ring"], b["ring"]]))
            pair_counts[ring_pair] += 1
            results.append({"image_id_a": a["image_id"], "image_id_b": b["image_id"],
                            "preview_id_a": a["preview_id"], "preview_id_b": b["preview_id"],
                            "ring_a": a["ring"], "ring_b": b["ring"], "ring_pair": ring_pair,
                            "same_ring": a["ring"] == b["ring"], "hsv_similarity": scores["hsv"],
                            "dhash_similarity": scores["dhash"], "hog_similarity": scores["hog"],
                            "aspect_similarity": scores["aspect"], "combined_similarity": scores["combined"]})
        require(len(results) == exhaustive_pairs(n), "unexpected pair count")
        results.sort(key=lambda r: (-r["combined_similarity"], r["image_id_a"], r["image_id_b"]))
        values = np.array([r["combined_similarity"] for r in results])
        require(bool(np.isfinite(values).all()), "non-finite similarity scores")
        run.write_rows("foreground_similarity.csv", results, "foreground_similarity")
        elapsed = time.perf_counter() - started
        summary = {"status": "PASS", "object": cfg.object_id, "session": cfg.session_id, "images": n,
                   "pairs": len(results), "ring_pair_counts": dict(pair_counts), "weights": WEIGHTS,
                   "minimum_similarity": float(values.min()), "median_similarity": float(np.median(values)),
                   "maximum_similarity": float(values.max()), "opencv_version": cv2.__version__,
                   "numpy_version": np.__version__, "elapsed_seconds": elapsed, "visual_review": "PENDING",
                   "geometric_overlap_verified": False, "note": SIMILARITY_SCORE_NOTE}
        run.write_json("foreground_similarity_summary.json", summary, "foreground_similarity_summary")
        rec.measure("images", n, "images")
        rec.measure("pairs_compared", len(results), "pairs")
        rec.measure("similarity_min_median_max", [summary["minimum_similarity"], summary["median_similarity"],
                                                  summary["maximum_similarity"]], "score in [0,1]")
        rec.measure("seconds", elapsed, "s")
        rec.validate("pairs == N(N-1)/2", len(results) == exhaustive_pairs(n))
        rec.limit(SIMILARITY_SCORE_NOTE)
    return run.attempt, session.state.status(S_FGSIM)


# --------------------------------------------------------------------------------------
# 3.3 candidate and recovery pairs
# --------------------------------------------------------------------------------------
def run_candidates(session, *, execution_class):
    cfg = session.config
    with stage_run(session, S_CANDIDATES, script=SCRIPT, upstream=[S_PAIR_INPUTS, S_FGSIM],
                   execution_class=execution_class,
                   parameters={"pairing": {k: v for k, v in PAIR_PARAMETERS.items() if k != "loop_closure"},
                               "loop_closure_by_ring": loop_closure_by_ring(cfg),  # actual executed settings
                               "supplementary_groups": supplementary_groups(cfg),
                               "methodology_approval": cfg.within_ring_order.get("methodology_approval"),
                               "minimum_similarity_threshold": None, "ring_levels": ring_levels(cfg),
                               "order_field": "sequence_order"}) as (run, rec):
        inputs = Inputs(session, run)
        images = inputs.rows(S_PAIR_INPUTS, "input_manifest")
        similarity_rows = inputs.rows(S_FGSIM, "foreground_similarity")
        image_map = {r["image_id"]: r for r in images}
        n = len(images)
        require(len(image_map) == n >= 2, "invalid image count or duplicate ids")
        counts = ring_counts(images)
        check_pairing_support(cfg, counts)
        parameters = {k: v for k, v in PAIR_PARAMETERS.items() if k != "loop_closure"}
        parameters["loop_closure_by_ring"] = loop_closure_by_ring(cfg)
        similarities = {}
        for row in similarity_rows:
            a, b = row["image_id_a"], row["image_id_b"]
            key = pair_key(a, b)
            require(key == (a, b), "noncanonical pair ordering")
            require(a in image_map and b in image_map, "unknown image id")
            require(key not in similarities, "duplicate similarity pair")
            for side, uid in (("a", a), ("b", b)):
                for field in ("preview_id", "ring"):
                    require(row[f"{field}_{side}"] == image_map[uid][field], "pair metadata mismatch")
            for field in SIM_FIELDS:
                require(math.isfinite(float(row[field])) and 0 <= float(row[field]) <= 1, f"invalid score: {field}")
            similarities[key] = row
        expected = set(combinations(sorted(image_map), 2))
        require(set(similarities) == expected and len(expected) == exhaustive_pairs(n), "incomplete exhaustive pair set")
        selected, evidence = generate_candidates(images, similarities, ring_levels(cfg), parameters)
        candidates, recovery, strategy, selected_rings = [], [], Counter(), Counter()
        for key in sorted(similarities):
            row = similarities[key]
            reasons = sorted(selected.get(key, set()))
            records = evidence.get(key, [])
            output = {**row, "selected": bool(reasons),
                      "selection_reasons": "|".join(reasons) if reasons else "exhaustive_fallback",
                      "retrieval_best_rank": min(r["rank"] for r in records) if records else "",
                      "retrieval_evidence_json": json.dumps(records, sort_keys=True), "geometry_verified": False}
            if reasons:
                candidates.append(output)
                strategy.update(reasons)
                selected_rings[row["ring_pair"]] += 1
            else:
                recovery.append(output)

        def priority(row):
            return -float(row["combined_similarity"]), row["image_id_a"], row["image_id_b"]
        candidates.sort(key=priority)
        recovery.sort(key=priority)
        ckeys = {pair_key(r["image_id_a"], r["image_id_b"]) for r in candidates}
        rkeys = {pair_key(r["image_id_a"], r["image_id_b"]) for r in recovery}
        rec.validate("candidate/recovery disjoint", not ckeys & rkeys)
        rec.validate("candidate + recovery == exhaustive set", ckeys | rkeys == expected)
        rec.validate("no duplicate output pairs", len(ckeys) == len(candidates) and len(rkeys) == len(recovery))
        covered = {uid for key in ckeys for uid in key}
        rec.validate("every image has a candidate pair", covered == set(image_map),
                     sorted(set(image_map) - covered)[:5])
        require(all(rec_["passed"] for rec_ in rec.validation), "candidate pair validation failed")
        run.write_rows("candidate_pairs.csv", candidates, "candidate_pairs")
        run.write_rows("recovery_pairs.csv", recovery, "recovery_pairs",
                       columns=list(candidates[0].keys()))
        total = len(expected)
        within = sum(1 for r in candidates if r["same_ring"] in (True, "True"))
        summary = {"status": "PASS", "object": cfg.object_id, "session": cfg.session_id, "images": n,
                   "covered_images": len(covered), "exhaustive_pairs": total, "candidate_pairs": len(candidates),
                   "recovery_pairs": len(recovery),
                   "pair_count_reduction_percent": (1 - len(candidates) / total) * 100,
                   "parameters": parameters, "strategy_counts": dict(strategy),
                   "candidate_ring_counts": dict(selected_rings), "within_ring_candidates": within,
                   "cross_ring_candidates": len(candidates) - within, "automatic_image_exclusions": 0,
                   "graph_connectivity_verified": False, "geometry_verified": False, "visual_review": "PENDING"}
        run.write_json("candidate_summary.json", summary, "candidate_summary")
        rec.measure("exhaustive_pairs", total, "pairs")
        rec.measure("candidate_pairs", len(candidates), "pairs")
        rec.measure("recovery_pairs", len(recovery), "pairs")
        rec.measure("pair_count_reduction", summary["pair_count_reduction_percent"], "percent")
        rec.measure("strategy_counts", summary["strategy_counts"], "pairs")
        rec.measure("within_ring_candidates", within, "pairs")
        rec.measure("cross_ring_candidates", len(candidates) - within, "pairs")
        rec.limit("Candidate pairs are appearance-based proposals; geometry is not verified.")
    return run.attempt, session.state.status(S_CANDIDATES)


# --------------------------------------------------------------------------------------
# 3.4 candidate graph diagnostics
# --------------------------------------------------------------------------------------
def _validate_pairs(rows, image_map, selected):
    keys = set()
    for row in rows:
        a, b = row["image_id_a"], row["image_id_b"]
        require(a != b, "self pair detected")
        require(a < b, "noncanonical pair")
        require(a in image_map and b in image_map, "unknown image id")
        require((a, b) not in keys, "duplicate pair")
        require(row["selected"].lower() == str(selected).lower(), "selection status mismatch")
        for side, uid in (("a", a), ("b", b)):
            for field in ("ring", "preview_id"):
                require(row[f"{field}_{side}"] == image_map[uid][field], "pair metadata mismatch")
        keys.add((a, b))
    return keys


def run_graph(session, *, execution_class):
    import networkx as nx
    cfg = session.config
    rings = [r.name for r in sorted(cfg.rings, key=lambda r: r.order)]
    with stage_run(session, S_GRAPH, script=SCRIPT, upstream=[S_PAIR_INPUTS, S_CANDIDATES],
                   execution_class=execution_class, parameters={"networkx": nx.__version__, "rings": rings}) as (run, rec):
        inputs = Inputs(session, run)
        images = inputs.rows(S_PAIR_INPUTS, "input_manifest")
        candidates = inputs.rows(S_CANDIDATES, "candidate_pairs")
        recovery = inputs.rows(S_CANDIDATES, "recovery_pairs")
        source = inputs.json(S_CANDIDATES, "candidate_summary")
        image_map = {r["image_id"]: r for r in images}
        n = len(images)
        require(len(image_map) == n, "duplicate image ids")
        ckeys = _validate_pairs(candidates, image_map, True)
        rkeys = _validate_pairs(recovery, image_map, False)
        expected = set(combinations(sorted(image_map), 2))
        require(not ckeys & rkeys and ckeys | rkeys == expected, "incomplete exhaustive partition")
        require(len(ckeys) == source["candidate_pairs"] and len(rkeys) == source["recovery_pairs"],
                "pair counts differ from the candidate summary")
        graph = nx.Graph()
        for r in images:
            graph.add_node(r["image_id"], preview_id=r["preview_id"], ring=r["ring"],
                           filename_order=int(r["filename_order"]), review_flags=r["review_flags"],
                           review_status=r["review_status"])
        for r in candidates:
            graph.add_edge(r["image_id_a"], r["image_id_b"], similarity=float(r["combined_similarity"]),
                           reasons=r["selection_reasons"])
        components = sorted(nx.connected_components(graph), key=lambda c: (-len(c), sorted(c)))
        isolated = sorted(nx.isolates(graph))
        bridges = sorted(tuple(sorted(e)) for e in nx.bridges(graph))
        articulation = sorted(nx.articulation_points(graph))
        connected = nx.is_connected(graph)
        node_rows = []
        for uid, data in graph.nodes(data=True):
            neighbor_rings = Counter(graph.nodes[x]["ring"] for x in graph.neighbors(uid))
            within = neighbor_rings[data["ring"]]
            row = {"image_id": uid, "preview_id": data["preview_id"], "ring": data["ring"],
                   "degree": graph.degree(uid), "within_ring_degree": within,
                   "cross_ring_degree": graph.degree(uid) - within}
            for ring in rings:
                row[f"{ring}_neighbors"] = neighbor_rings[ring]
            row.update(articulation_point=uid in articulation, review_flags=data["review_flags"],
                       review_status=data["review_status"])
            node_rows.append(row)
        node_rows.sort(key=lambda r: (r["degree"], r["preview_id"]))
        multi_ring = len(rings) > 1
        no_cross = [r["preview_id"] for r in node_rows if r["cross_ring_degree"] == 0] if multi_ring else []
        missing_target = [{"preview_id": r["preview_id"], "missing_ring": ring} for r in node_rows
                          for ring in rings if ring != r["ring"] and r[f"{ring}_neighbors"] == 0] if multi_ring else []
        degrees = [r["degree"] for r in node_rows]
        ring_diag = {}
        for ring in rings:
            nodes = [u for u, d in graph.nodes(data=True) if d["ring"] == ring]
            if not nodes:
                continue
            sub = graph.subgraph(nodes)
            ring_diag[ring] = {"images": len(nodes), "within_ring_edges": sub.number_of_edges(),
                               "connected": nx.is_connected(sub),
                               "mean_total_degree": statistics.mean(graph.degree(u) for u in nodes)}
        ring_pair_counts = Counter("-".join(sorted([graph.nodes[a]["ring"], graph.nodes[b]["ring"]]))
                                   for a, b in graph.edges())
        require(dict(ring_pair_counts) == source["candidate_ring_counts"], "ring pair count mismatch")
        require(sum(degrees) == 2 * graph.number_of_edges(), "handshaking theorem failed")
        criteria = {"connected": connected, "no isolated images": not isolated,
                    "every image links across rings": not no_cross, "every image reaches every other ring":
                    not missing_target, "each ring internally connected": all(d["connected"] for d in ring_diag.values())}
        run.write_rows("node_diagnostics.csv", node_rows, "node_diagnostics")
        graphml = run.path("candidate_graph.graphml")
        nx.write_graphml(graph, graphml)
        run.register_output(graphml, "candidate_graph")
        summary = {"status": "PASS" if all(criteria.values()) else "FAIL", "object": cfg.object_id,
                   "session": cfg.session_id, "criteria": criteria, "networkx_version": nx.__version__,
                   "nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(),
                   "recovery_pairs": len(recovery), "connected": connected,
                   "connected_components": len(components), "component_sizes": [len(c) for c in components],
                   "isolated_images": len(isolated), "bridges": len(bridges),
                   "bridge_pairs": [[image_map[a]["preview_id"], image_map[b]["preview_id"]] for a, b in bridges],
                   "articulation_points": len(articulation),
                   "articulation_preview_ids": [image_map[u]["preview_id"] for u in articulation],
                   "minimum_degree": min(degrees), "median_degree": statistics.median(degrees),
                   "mean_degree": statistics.mean(degrees), "maximum_degree": max(degrees),
                   "graph_density": nx.density(graph), "diameter": nx.diameter(graph) if connected else None,
                   "average_shortest_path_length": nx.average_shortest_path_length(graph) if connected else None,
                   "images_without_cross_ring_links": no_cross, "missing_target_ring_links": missing_target,
                   "ring_diagnostics": ring_diag, "candidate_ring_counts": dict(ring_pair_counts),
                   "pair_count_reduction_percent": source["pair_count_reduction_percent"],
                   "visual_review": "PENDING", "geometric_verification": False,
                   "note": "Candidate connectivity only; not verified geometric connectivity."}
        run.write_json("graph_summary.json", summary, "graph_summary")
        rec.measure("nodes", summary["nodes"], "images")
        rec.measure("edges", summary["edges"], "pairs")
        rec.measure("connected_components", len(components), "components")
        rec.measure("isolated_images", len(isolated), "images")
        rec.measure("bridges", len(bridges), "pairs")
        rec.measure("articulation_points", len(articulation), "images")
        rec.measure("degree_min_median_mean_max", [summary["minimum_degree"], summary["median_degree"],
                                                   summary["mean_degree"], summary["maximum_degree"]], "pairs per image")
        rec.measure("ring_diagnostics", ring_diag, None)
        rec.measure("candidate_ring_counts", dict(ring_pair_counts), "pairs")
        rec.measure("pair_count_reduction", source["pair_count_reduction_percent"], "percent")
        for name, ok in criteria.items():
            rec.validate(name, ok)
        if not all(criteria.values()):
            failed = [k for k, v in criteria.items() if not v]
            rec.observe(f"Candidate graph criteria not met: {failed}")
            rec.mark_failed("GraphCriteriaNotMet", f"criteria not met: {failed}", failed)
        rec.limit("Candidate connectivity is not proof of geometric reconstruction connectivity.")
    return run.attempt, session.state.status(S_GRAPH)
