# Level 6 — Classical and Learned Feature Matching

## Objective

Establish feature correspondences between the same 934 candidate
image pairs using two independent matching branches.

## Input

- Object: Buddha-S01
- Working images: 96
- SIFT features: 371946
- SuperPoint features: 339043
- Candidate pairs: 934
- Recovery pairs: 3626

## Implementation

### Classical branch

- OpenCV BFMatcher
- L2 descriptor distance
- Lowe ratio threshold: 0.75
- Duplicate target-index resolution
- Original feature indices preserved

### Learned branch

- Pretrained SuperPoint-LightGlue
- CUDA execution on RTX 4050
- Filtering threshold: 0.10
- Depth confidence: 0.95
- Width confidence: 0.99
- Mixed precision disabled
- Original feature indices and confidence scores preserved

## Scripts

### scripts/verify_level6_inputs.py

Verifies dependencies, GPU compatibility, feature archives,
input provenance, candidate/recovery partition and matching APIs.

### scripts/run_level6_matching.py

Reusable pilot and full matching runner.
Processes the classical and learned branches independently.
Preserves correspondence indices, coordinates, scores,
runtime measurements and experiment metadata.

### scripts/verify_level6_checkpoint.py

Independently audits saved correspondence archives,
numerical consistency, provenance and pilot/full reproducibility.

## Experimental procedure

1. Input and compatibility verification.
2. Twelve-pair pilot covering all six ring combinations.
3. Full matching across 934 candidate pairs.
4. Independent output integrity audit.

## Findings

LightGlue produced 20.74 times as many total raw
correspondences as the SIFT branch.

Both branches completed all 934 matching operations
without execution failures.

All pilot/full correspondence indices and scores
were identical for the twelve tested pairs per branch.

LightGlue returned zero matches for BOTTOM-030/MID-019.
This pair should receive attention during geometric verification.

## Limitations

- Raw correspondence count is not an accuracy metric.
- Geometric verification has not yet been performed.
- Matching thresholds are provisional.
- Individual mask approval remains pending.
- Camera calibration metadata is unavailable.
- CPU and GPU timings are not hardware-controlled benchmarks.
- The pilot is a similarity-extreme stress test, not a random sample.
- No successful real-object reconstruction is established yet.

## Completion

Technical verification: PASS
Date: 18 December 2026

Next: Level 7 — Geometric verification.
