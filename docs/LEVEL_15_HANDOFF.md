# Level 15 - Point Cloud Processing Handoff

## Current status

Levels 0-14 computationally completed.
Object: Buddha-S01
Defense: 21 December 2026

Read:
- STATUS.md
- docs/LEVEL_14.md
- docs/LEVEL_14_RUN.md

## Pinned input

runs/dense-full-hybrid-20261219-131121-033119/fusion-geometric-20261219-134800-676818/fused.ply

SHA256:
6a98b2f6f00e6bef003d3a1b4c18169e97c27c37940407c3981bc6dbe1db8e86

## Input characteristics

- Points: 636440
- Exact duplicates: 0
- Coordinates: finite
- Colors and normals: available
- Normalized nearest-neighbor median: 0.0006119945

## Known issues

- Isolated floating points.
- Background and table contamination near the pedestal.
- Uneven density.
- Noisy surface geometry and normals.
- Missing or weakly reconstructed surface regions.

## Level 15 objectives

15.1 - Verify pinned raw point cloud and baseline metrics.
15.2 - Assess outlier distributions and candidate thresholds.
15.3 - Compare statistical and radius outlier removal.
15.4 - Evaluate spatial clustering and background removal.
15.5 - Evaluate voxel downsampling and normal refinement.
15.6 - Assess processed cloud quality and point retention.
15.7 - Select a reproducible candidate for mesh generation.
15.8 - Verify and document the checkpoint.

## Rules

- Never overwrite the raw cloud.
- Preserve removed-point indices where applicable.
- Record all filtering parameters and point counts.
- Use normalized, data-driven distance thresholds.
- Do not remove points based solely on dark color.
- Preserve fine geometry and pedestal details.
- Do not assume the largest cluster is always the entire object.
- Distinguish observed geometry from inferred surfaces.
- Keep all experimental outputs separate.

## Required outputs

- Cleaned colored point cloud with normals.
- Before/after quality measurements.
- Visual comparison.
- Selected configuration.
- Level 16 mesh-generation handoff.

## Priority

Complete a usable first mesh before the defense.
Defer unnecessary experiments and baseline dense
reconstruction until the primary prototype is secured.
