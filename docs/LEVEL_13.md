# Level 13 - Coordinate Alignment and Normalization

Date: 19 December 2026
Object: Buddha-S01
Technical status: PASS

## Objective

Normalize independently reconstructed sparse models into
reproducible non-metric coordinate systems and evaluate
cross-branch alignment using common registered cameras.

## 13.1 Input verification

- Verified Level 12 audit provenance.
- Verified all 15 historical model binary fingerprints.
- Confirmed PyCOLMAP 4.2.1 compatibility.
- Verified reconstruction counts and camera identities.

## 13.2 Normalization policy

- Right-handed coordinate system.
- Positive Z canonical up-axis.
- Camera-ring centroid difference for up-axis estimation.
- Common mid-ring camera as horizontal orientation reference.
- Sparse point centroid centered at the origin.
- Full rotated bounding-box diagonal normalized to 1.0.
- Positive uniform scale.
- No metric scale claim.
- Preserve camera intrinsics and observations.
- Preserve all original sparse points.

The classical SIFT branch has no registered bottom cameras.
Its independent normalized orientation therefore remains
unresolved.

## 13.3 Coordinate normalization

Normalized all three reconstruction branches using PyCOLMAP
similarity transformations.

Saved forward and inverse transformation matrices,
normalized COLMAP binary models and sparse PLY exports.

All normalized bounding-box diagonals were 1.0 within
floating-point precision.

All normalized centroids were effectively at the origin.

## 13.4 Cross-branch alignment

Used the Umeyama least-squares similarity alignment method.

- Reference: normalized hybrid reconstruction.
- Learned comparison: 96 common registered cameras.
- SIFT comparison: 20 common registered cameras.
- Source and reference numerical rank: 3 for both fits.

Established correspondence using registered image names,
not sparse point IDs.

Learned and hybrid cameras agree closely after alignment.
SIFT retains substantially larger alignment residuals.

Alignment reduction does not improve the underlying
reconstruction shape or establish physical accuracy.

Reference:
Umeyama, S. (1991). Least-squares estimation of
transformation parameters between two point patterns.
IEEE TPAMI, 13(4), 376-380.
DOI: 10.1109/34.88573.

## 13.5 Independent audit

Verified every sparse point and reconstructed observation
across all five transformation comparisons.

Used independent NumPy SIMPLE_RADIAL projections and
direct PyCOLMAP projection cross-checks.

- Transformations: 5.
- Point transformation checks: 132011.
- Observation transformation checks: 666686.
- Direct projection checks: 656.
- Maximum projection discrepancy: 2.046363079e-12 px.
- Original binaries: 15/15 PASS.
- Generated reconstruction artifacts: 37/37 PASS.
- Points removed: 0.

These aggregate counts include repeated checks across
transformation stages, not additional unique geometry.

## Principal observations

- All transformations preserve reconstructed observations.
- Learned and hybrid camera trajectories agree closely.
- SIFT remains an incomplete exploratory baseline.
- Hybrid has greater sensitivity to extreme point locations
  than learned, based on central/full extent diagnostics.
- No points were filtered during this module.

## Limitations

- Physical vertical direction is not independently verified.
- Canonical orientation is not a physical measurement.
- No ground-truth geometry or metric scale exists.
- Camera calibration and possible cropping remain concerns.
- Final visual mask approval remains pending.
- Repeated-image tracks and radial distortion flags remain.
- Surface completeness is not established.
- Cross-branch alignment measures relative agreement only.
- General hybrid superiority is not established.

## Decision

Proceed to dense reconstruction using the normalized hybrid
model as the primary candidate.

Preserve the original hybrid model as a fallback and
the learned branch as the principal comparison baseline.
