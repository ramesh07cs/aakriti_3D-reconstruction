# Level 8 - Pair-Quality Feature Extraction

## Objective

Extract reproducible numerical quality measurements
for both matching branches before hybrid selection.

## Implementation

- scripts/verify_level8_inputs.py
  Validates pinned inputs, archives and feature schema.

- src/aakriti/pair_quality.py
  Implements numerical pair-quality measurements.

- scripts/run_level8_pair_quality.py
  Executes diagnostic pilot and full extraction.

- scripts/verify_level8_checkpoint.py
  Independently audits generated records.

## Feature categories

- Raw and unique correspondence support
- Geometric inlier counts and ratios
- Sampson residual statistics
- Fundamental matrix validity and rank
- Homography and degeneracy diagnostics
- Spatial grid occupancy and entropy
- Bounding-box and convex-hull coverage
- Foreground mask consistency
- Boundary proximity and near-duplicate coordinates
- SIFT distance and Lowe ratio statistics
- LightGlue confidence statistics
- Image quality and retrieval context
- Runtime and source provenance

## Output representation

- 1868 branch records
- 215 fields per branch record
- 934 paired records
- 410 fields per paired record
- 8 cross-branch numerical differences

CSV and JSON representations are preserved.

Undefined values remain null in JSON and empty in CSV.
Failed pairs are retained.

Spatial statistics use unique geometric inliers.
Grid resolution is 8 x 8.
Common boundary-risk distance is 8 working pixels.
Near-duplicate distance is 1 working pixel.

## Scientific limitations

The stored fields include metadata and provenance,
not only numerical predictors.

SIFT and LightGlue confidence scores are not
interchangeable calibrated probabilities.

Geometric inliers are not ground-truth correspondences.
Residual arrays originate from Level 7.
No camera poses or metric accuracy are established.

Mask integrity is verified, but visual approval is pending.

No pair acceptance, hybrid selection or ML training
was performed in this level.

## Completion

Input verification: PASS
Pilot extraction: PASS
Full extraction: PASS
Independent checkpoint audit: PASS
