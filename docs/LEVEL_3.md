# Level 3 - Candidate Image-Pair Generation

Date: 18 December 2026
Object: Buddha
Session: Buddha-S01
Status: Technical PASS

## Input

- Images: 96
- Bottom: 35
- Mid: 33
- Top: 28
- Review-flagged masks: 46
- Automatically excluded images: 0
- Exhaustive pairs: 4560

## Method

Foreground similarity:
- HOG: 0.40
- Foreground dHash: 0.30
- HSV histogram: 0.20
- Bounding-box aspect ratio: 0.10

Candidate generation:
- Sequential neighbour window: 3
- Proposed loop closure: enabled
- Adjacent-ring retrieval: top 6 per target ring
- Non-adjacent-ring retrieval: top 3
- Directional retrieval union
- No minimum similarity threshold

## Experimental results

- Foreground similarity extraction: 14.97 seconds
- Similarity minimum: 0.5172
- Similarity median: 0.6457
- Similarity maximum: 0.9467
- Candidate pairs: 934
- Recovery pairs: 3626
- Pair count reduction: 79.52 percent
- Within-ring pairs: 288
- Cross-ring pairs: 646

## Graph diagnostics

- Connected components: 1
- Isolated images: 0
- Bridges: 0
- Articulation points: 0
- Minimum degree: 15
- Median degree: 18
- Mean degree: 19.4583
- Maximum degree: 29
- Density: 0.204825
- Diameter: 4
- Average shortest path: 2.1171
- Missing target-ring connections: 0

## Pinned provenance

Input run:
runs/pairing-inputs-20261218-161151-801359

Input manifest SHA-256:
d14ed10555199daf32aea96e2eebf64a804aee3e05cd24506ee34c9a359b2204

Similarity run:
runs/foreground-similarity-20261218-162021-272932

Similarity CSV SHA-256:
3d567b052126432654b4e6ef26f4a50abd8aa135aecefc22b7941f8133dec3ad

Candidate run:
runs/candidate-pairs-20261218-162353-574359

Candidate CSV SHA-256:
fd540e10a0a7dd83765f8588e4f4cf6765f9995b5ac59bbc8f4c5131c4edb2ee

Recovery CSV SHA-256:
589044c5828b9b406262cf762669c1bb5976aaaa1d1363dce8e85bf1b440c0f1

Graph run:
runs/candidate-graph-20261218-162638-872551

Graph summary SHA-256:
f0e9635a138ad6f7dbc1002532d6bcfbfa4f5b2fce139a6d1f5b3d4c4a1b60fa

## Limitations

- Visual mask approval remains pending.
- Similarity weights and retrieval counts are provisional.
- Filename order does not establish actual camera pose.
- Loop closures and cross-ring overlap are hypotheses.
- Candidate connectivity is not geometric connectivity.
- Pair count reduction is not measured runtime speedup.
- Physical viewpoint distance and overlap remain uncalibrated.

## Next stage

Level 4 - SIFT Feature Detection and Description.

Both classical and learned branches must use the
same pinned images, masks and candidate pair manifest.
Preserve all 3626 recovery pairs for graph expansion.
