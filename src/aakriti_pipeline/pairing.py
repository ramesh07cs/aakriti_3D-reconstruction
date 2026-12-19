"""Deterministic candidate image-pair selection (generalized port of ``aakriti.candidate_pairs``).

Identical selection rules; ring adjacency and within-ring order come from the object configuration
instead of the fixed bottom/mid/top table and ``filename_order`` field. Equivalence with the
original is asserted in the test-suite for the original ring table.
"""
from collections import defaultdict

from .errors import UnsupportedCaptureStructure


def pair_key(a, b):
    if a == b:
        raise ValueError("Self pair is not allowed")
    return tuple(sorted((a, b)))


def generate_candidates(images, similarities, ring_level, parameters, order_field="sequence_order"):
    """Return (selected: key -> set of reasons, retrieval_evidence: key -> list of records)."""
    selected = defaultdict(set)
    retrieval_evidence = defaultdict(list)
    groups = defaultdict(list)
    window = parameters["sequence_window"]
    by_ring = parameters.get("loop_closure_by_ring")  # per-group override; else the global setting

    def loops(ring):
        return by_ring[ring] if by_ring is not None else parameters["loop_closure"]

    for image in images:
        groups[image["ring"]].append(image)

    def add(a, b, reason):
        key = pair_key(a, b)
        if key not in similarities:
            raise ValueError(f"Missing similarity: {key}")
        selected[key].add(reason)

    # A and B: sequential neighbours and loop closure.
    for ring, group in groups.items():
        group.sort(key=lambda r: int(r[order_field]))
        n = len(group)
        if loops(ring) and n <= window:
            raise UnsupportedCaptureStructure(
                f"ring {ring!r} has {n} images; closed-loop sequential pairing needs more than {window}")
        for i in range(n):
            for offset in range(1, window + 1):
                j = i + offset
                if j < n:
                    reason = "sequential_neighbor"
                else:
                    if not loops(ring):
                        continue
                    j %= n
                    reason = "proposed_loop_closure"
                add(group[i]["image_id"], group[j]["image_id"], reason)

    # C and D: directional retrieval per target ring; the union of both directions is retained.
    for query in images:
        query_id = query["image_id"]
        source_ring = query["ring"]
        for target_ring, group in groups.items():
            if source_ring == target_ring:
                continue
            distance = abs(ring_level[source_ring] - ring_level[target_ring])
            if distance == 1:
                k = parameters["adjacent_ring_top_k"]
                reason = "adjacent_ring_retrieval"
            else:
                k = parameters["nonadjacent_ring_top_k"]
                reason = "nonadjacent_ring_retrieval"
            ranked = []
            for target in group:
                target_id = target["image_id"]
                key = pair_key(query_id, target_id)
                ranked.append((float(similarities[key]["combined_similarity"]), target_id))
            ranked.sort(key=lambda item: (-item[0], item[1]))
            for rank, (score, target_id) in enumerate(ranked[:k], 1):
                add(query_id, target_id, reason)
                retrieval_evidence[pair_key(query_id, target_id)].append({
                    "query_id": query_id, "target_id": target_id, "target_ring": target_ring,
                    "rank": rank, "score": score})
    return selected, retrieval_evidence
