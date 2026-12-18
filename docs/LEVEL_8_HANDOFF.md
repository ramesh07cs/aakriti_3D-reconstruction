# Level 8 - Implementation Handoff

## Current state

Levels 0 through 7 have passed technical execution
and their respective checkpoint audits.

Defense: 21 December 2026.

Do not repeat completed modules.

## Objective

Extract numerical pair-quality features from both
matching branches for the future confidence-guided
hybrid selector.

Do not perform hybrid selection until Level 9.

## Required sources

- STATUS.md
- docs/LEVEL_6.md
- docs/LEVEL_6_RUN.md
- docs/LEVEL_7.md
- docs/LEVEL_7_RUN.md
- docs/LEVEL_8_HANDOFF.md
- Latest Level 7 source ZIP

Inspect actual implementation and archive schemas.

## Pinned inputs

Candidate pairs:
runs/candidate-pairs-20261218-162353-574359

SIFT features:
runs/sift-features-20261218-170559-065929

SuperPoint features:
runs/superpoint-features-20261218-173738-896445

Matching:
runs/matching-full-20261218-181657-630627

Geometry:
runs/geometry-full-20261218-190218-811376

Geometry audit:
runs/geometry-audit-20261218-192446-122909

## Required numerical features

### Correspondence support

- Raw match count
- Unique match count
- Raw geometric inlier count
- Unique geometric inlier count
- Raw and unique inlier ratios
- Duplicate correspondence fraction

### Geometric quality

- Sampson residual mean, median, RMSE and percentile
- Unique-inlier residual statistics
- Fundamental matrix validity and rank diagnostics
- Native/common inlier-mask disagreement
- Homography support and dominance diagnostics
- Minimal-support and near-zero residual indicators

### Spatial quality

- Inlier grid occupancy in both images
- Foreground-normalized spatial coverage
- Inlier distribution and concentration
- Foreground mask consistency
- Mask boundary proximity
- Near-duplicate coordinate diagnostics

### Matching confidence

- SIFT descriptor distance statistics
- SIFT Lowe ratio statistics
- LightGlue matching confidence statistics
- Inlier-only confidence statistics

SIFT and LightGlue scores are not interchangeable
calibrated probabilities.

### Context and performance

- Candidate retrieval similarity
- Ring combination
- Matching runtime
- Geometry runtime
- Estimation status
- Source archive provenance

## Output requirements

- 1868 branch-level feature records
- 934 paired comparison records
- Explicit missing-value representation
- Feature definitions and units
- Source run identifiers and checksums
- Independent output audit

Retain all failed pairs and 3626 recovery pairs.

Do not fabricate labels, replace missing residuals
with zero, or claim ground-truth accuracy.

## Proposed sequence

8.1 Verify inputs and define feature schema.
8.2 Implement and test feature extraction.
8.3 Extract features for all candidate pairs.
8.4 Independently audit feature tables.
8.5 Document and prepare Level 9 handoff.

## Research constraints

SIFT-only model estimation does not establish
reliable complementary reconstruction support.

The 15-inlier cutoff remains exploratory.

Mask review and camera pose verification are pending.

Do not force hybrid selection to outperform LightGlue.

Postpone ML training until reliable labels exist.

## Next module

Level 9: Rule-based confidence-guided hybrid selector.
