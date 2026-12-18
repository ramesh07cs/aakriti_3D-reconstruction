# Level 7 — Implementation Handoff

## Current state

Levels 0 through 6 have passed their technical checkpoints.

Do not repeat environment setup, preprocessing, segmentation,
candidate generation, feature extraction or matching.

Defense: 21 December 2026.

## Required sources

Read before implementation:

- STATUS.md
- docs/LEVEL_6.md
- docs/LEVEL_6_RUN.md
- docs/LEVEL_7_HANDOFF.md
- Latest Level 6 source ZIP
- scripts/run_level6_matching.py
- scripts/verify_level6_checkpoint.py

Inspect actual correspondence archive and manifest schemas.

## Pinned input runs

Candidate pairs:
runs/candidate-pairs-20261218-162353-574359

SIFT features:
runs/sift-features-20261218-170559-065929

SuperPoint features:
runs/superpoint-features-20261218-173738-896445

Full raw matching:
runs/matching-full-20261218-181657-630627

Matching audit:
runs/matching-audit-20261218-182853-742808

## Objective

Independently verify the geometry of SIFT and LightGlue
correspondences using robust fundamental matrix estimation.

Process the same 934 candidate pairs per branch.

Camera calibration metadata is unavailable.
Do not assume known camera intrinsics.

## Proposed implementation sequence

7.1 Verify inputs and OpenCV robust estimation compatibility.
7.2 Run a representative geometric verification pilot.
7.3 Review inlier counts, ratios and residual distributions.
7.4 Execute full geometric verification for both branches.
7.5 Independently audit outputs.
7.6 Document results and prepare Level 8 handoff.

## Technical requirements

- Estimate fundamental matrices in working-image coordinates.
- Evaluate OpenCV USAC_MAGSAC availability.
- Use a documented and reproducible estimation configuration.
- Select thresholds after pilot inspection.
- Preserve original correspondence ordering and indices.
- Preserve original matching scores.
- Save geometric models and inlier masks.
- Save per-correspondence geometric residuals.
- Record inlier counts, ratios and runtime.
- Handle insufficient and degenerate correspondences explicitly.
- Validate model finiteness and rank.
- Preserve failed and rejected pair records.
- Keep both branches independent.
- Preserve all 3626 recovery pairs.
- Do not perform hybrid selection yet.

## Important investigation

Inspect BOTTOM-030/MID-019.

LightGlue returned zero raw correspondences for this pair.
SIFT returned a nonempty correspondence set.

Determine whether SIFT supports valid geometry.
Do not assume classical complementarity without evidence.

## Future numerical features

Preserve data needed for Level 8:

- Raw match count
- Geometric inlier count
- Inlier ratio
- Geometric residual statistics
- Spatial inlier coverage
- Descriptor distance or learned confidence statistics
- Matching and verification runtime
- Degeneracy indicators

## Limitations

Individual mask approval remains pending.
The object was rotated during image capture.
Background leakage may generate geometrically misleading matches.
A valid fundamental matrix alone does not prove correct object geometry.

## Next module

Level 8 — Pair-quality feature extraction.

Hybrid selection is Level 9.
Machine learning selector training remains postponed.
