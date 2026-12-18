"""Deterministic candidate image-pair selection."""

from collections import defaultdict


RING_LEVEL = {
    "bottom": 0,
    "mid": 1,
    "top": 2,
}

PARAMETERS = {
    "sequence_window": 3,
    "loop_closure": True,
    "adjacent_ring_top_k": 6,
    "nonadjacent_ring_top_k": 3,
}


def pair_key(a, b):
    if a == b:
        raise ValueError("Self pair is not allowed")

    return tuple(sorted((a, b)))


def generate_candidates(images, similarities):

    selected = defaultdict(set)
    retrieval_evidence = defaultdict(list)
    groups = defaultdict(list)

    for image in images:
        groups[image["ring"]].append(image)

    def add(a, b, reason):
        key = pair_key(a, b)

        if key not in similarities:
            raise ValueError(f"Missing similarity: {key}")

        selected[key].add(reason)

    # A and B: sequential neighbours and loop closure.
    for ring, group in groups.items():

        group.sort(
            key=lambda r: int(r["filename_order"])
        )

        n = len(group)

        for i in range(n):

            for offset in range(
                1, PARAMETERS["sequence_window"] + 1
            ):

                j = i + offset

                if j < n:
                    reason = "sequential_neighbor"
                else:
                    if not PARAMETERS["loop_closure"]:
                        continue

                    j %= n
                    reason = "proposed_loop_closure"

                add(
                    group[i]["image_id"],
                    group[j]["image_id"],
                    reason,
                )

    # C and D: directional retrieval per target ring.
    # Union of both retrieval directions is retained.
    for query in images:

        query_id = query["image_id"]
        source_ring = query["ring"]

        for target_ring, group in groups.items():

            if source_ring == target_ring:
                continue

            distance = abs(
                RING_LEVEL[source_ring]
                - RING_LEVEL[target_ring]
            )

            if distance == 1:
                k = PARAMETERS["adjacent_ring_top_k"]
                reason = "adjacent_ring_retrieval"
            else:
                k = PARAMETERS["nonadjacent_ring_top_k"]
                reason = "nonadjacent_ring_retrieval"

            ranked = []

            for target in group:

                target_id = target["image_id"]
                key = pair_key(query_id, target_id)

                score = float(
                    similarities[key]["combined_similarity"]
                )

                ranked.append((score, target_id))

            ranked.sort(
                key=lambda item: (-item[0], item[1])
            )

            for rank, (score, target_id) in enumerate(
                ranked[:k], 1
            ):

                add(query_id, target_id, reason)

                key = pair_key(query_id, target_id)

                retrieval_evidence[key].append({
                    "query_id": query_id,
                    "target_id": target_id,
                    "target_ring": target_ring,
                    "rank": rank,
                    "score": score,
                })

    return selected, retrieval_evidence
