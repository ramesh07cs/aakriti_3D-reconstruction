# Level 16 - Mesh Generation Handoff

## Current status

Levels 0-15 computationally completed.
Object: Buddha-S01.
Defense: 21 December 2026.

## Required reading

- STATUS.md
- docs/LEVEL_15.md
- docs/LEVEL_15_RUN.md

## Primary input

runs/point-cloud-normals-20261219-143948-701968/full_resolution.ply

SHA256:
27948d0870989aa9fb605b94779bd8df0193d84e63a61d2751724aa5c42ae8e6

- Points: 633059.
- Original measured positions preserved.
- RGB colors available.
- Unit-length normals available.
- Conservative normal sign corrections: 13.
- Median NN distance: 0.000611412884.
- Maximum NN distance: 0.005253768800.

## Fallback input

runs/point-cloud-normals-20261219-143948-701968/voxel_downsampled.ply

SHA256:
b0f7ab9d41bd6076a21ce16e6ca3d5647ea233c7b0d6de3150a73c46aacd2618

Points: 381259.

## Independent audit

runs/point-cloud-audit-20261219-153605-290294/summary.json

SHA256:
7be429be607ce15aca01b09c573c8722d4bf9789fe5f9fbf951ce00ef02ffffe

## Level 16 objectives

16.1 - Verify pinned mesh-generation inputs.
16.2 - Execute initial Poisson reconstruction pilot.
16.3 - Inspect raw mesh geometry and density support.
16.4 - Evaluate justified mesh parameter alternatives.
16.5 - Evaluate conservative mesh cleanup.
16.6 - Preserve color and inspect visual quality.
16.7 - Select and verify mesh candidate.
16.8 - Document checkpoint and prepare Level 17.

## Proposed initial experiment

- Method: Open3D Poisson surface reconstruction.
- Input: full-resolution prepared point cloud.
- Initial octree depth: 8.
- CPU threads: 4.
- Preserve raw mesh and per-vertex density values.
- Record runtime and available system memory.

These are provisional starting parameters.
Confirm compatibility and resource requirements before execution.

## Quality constraints

- Never overwrite input point clouds or raw meshes.
- Do not blindly remove the lowest-density vertices.
- Evaluate density trimming as a separate candidate.
- Preserve fine geometry and pedestal details.
- Distinguish observed point support from inferred surfaces.
- Do not equate watertightness with geometric accuracy.
- Preserve all candidate configurations and measurements.
- Avoid unnecessary experiments before the defense.

## Known limitations

- Global outward normal orientation is unvalidated.
- Background contamination may remain.
- Facial and fine surface details may be incomplete.
- Physical scale is unavailable.
- Poisson reconstruction may extrapolate unsupported surfaces.
- Mesh generation does not establish absolute accuracy.

## Priority

Secure one usable Buddha mesh before further optimization.
Proceed to Level 17 for formal mesh quality assessment.
