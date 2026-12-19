# Level 14 - Dense Multi-View Stereo Reconstruction

## Objective

Generate a dense, colored and oriented point cloud using
the normalized confidence-guided hybrid sparse reconstruction.

## Implementation

1. Verify dense reconstruction inputs and CUDA COLMAP.
2. Generate an undistorted reconstruction workspace.
3. Execute a connected 12-image PatchMatch pilot.
4. Assess depth and normal map quality.
5. Execute full PatchMatch on 96 reference images.
6. Assess all generated depth and normal maps.
7. Perform geometric stereo fusion.
8. Inspect and verify the raw dense point cloud.

## Technology

- COLMAP 4.2.1 CUDA
- PatchMatch multi-view stereo
- Geometric consistency filtering
- Stereo fusion
- NumPy
- Open3D
- SciPy
- Matplotlib

## Full PatchMatch configuration

- Reference images: 96
- Maximum image dimension: 1024
- Source views per reference: 12
- GPU index: 0
- Iterations: 5
- Geometric consistency: enabled
- Geometric filtering: enabled
- Minimum consistent source views: 2

## Stereo fusion configuration

- Input type: geometric
- Maximum image dimension: 1024
- Minimum supporting pixels: 5
- Maximum reprojection error: 2 pixels
- Maximum relative depth error: 0.01
- Maximum normal error: 10 degrees
- CPU threads: 4
- Foreground fusion mask: not applied

## Scripts

- scripts/run_level14_pilot_quality.py
- scripts/run_level14_full_quality.py
- scripts/run_level14_dense_cloud_quality.py

COLMAP execution, workspace preparation and resource
monitoring were performed through PowerShell commands.

## Research limitations

Whole-image valid depth coverage does not measure object-only
coverage or absolute geometric accuracy.

Unit-length normals do not establish correct normal orientation.

Dense point counts measure reconstruction density, not accuracy.

Final foreground mask approval remains pending.
Background contamination and isolated points remain.
Physical scale and surface completeness are not validated.

## Decision

Accept the raw hybrid dense cloud for Level 15 processing.
Do not overwrite or modify the raw fused point cloud.
