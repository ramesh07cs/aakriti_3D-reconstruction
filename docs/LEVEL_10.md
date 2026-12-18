# Level 10 - Custom COLMAP Database Integration

## Objective

Integrate the geometrically verified classical, learned
and confidence-guided hybrid correspondences into
three independent COLMAP databases for Structure
from Motion.

## Implementation

- Level 10.1: Input and compatibility verification.
- Level 10.2: Real-pair database integration pilot.
- Level 10.3: Full database integration.
- Level 10.5: Independent checkpoint audit.

## Software

- COLMAP 4.2.1, CUDA-enabled standalone build.
- PyCOLMAP 4.2.1, CPU build.
- SQLite.
- NumPy.
- Python 3.11.

## Scripts

### verify_level10_inputs.py

Verifies source provenance, image dimensions, feature
layouts, correspondence indices, database compatibility
and COLMAP database schema.

### run_level10_database_pilot.py

Tests database integration using two real image pairs
covering both hybrid selection branches.

### run_level10_database_full.py

Creates separate SIFT, learned and hybrid databases.
Imports cameras, rigs, frames, images, keypoints and
geometrically verified correspondences.

### verify_level10_checkpoint.py

Independently audits database integrity, source
provenance, feature coordinates, correspondence indices,
fundamental matrices, graph topology and pilot consistency.

## Database design

- Identical image identities across all three databases.
- Native feature indices for individual baselines.
- Unified SIFT-first feature layout for the hybrid.
- One provisional SIMPLE_RADIAL camera per image.
- Initial focal length: 1.2 times maximum image dimension.
- Focal length is not treated as a calibrated prior.
- One trivial rig and frame per image.
- Pixel coordinate conversion: +0.5 pixels on both axes.
- Fundamental matrices transformed consistently.
- Verified correspondences stored in two_view_geometries.
- Geometry configuration: UNCALIBRATED.
- Raw matches and descriptors preserved in upstream runs.
- No fabricated calibration or camera poses.

## Results

| Metric | SIFT | Learned | Hybrid |
|---|---:|---:|---:|
| Images | 96 | 96 | 96 |
| Keypoints | 371946 | 339043 | 710989 |
| Verified pairs | 168 | 779 | 779 |
| Verified inliers | 14493 | 498659 | 454013 |
| Graph components | 7 | 1 | 1 |
| Largest component | 80 | 96 | 96 |
| Isolated images | 5 | 0 | 0 |
| Database audit | PASS | PASS | PASS |

## Findings

The custom database integration preserves the verified
correspondences and feature identities from Level 9.

Both learned and hybrid image graphs are connected.
The SIFT baseline has seven connected components,
including five isolated images.

The hybrid retains the same accepted image-pair graph
as the learned baseline while using approximately
8.95 percent fewer verified correspondences.

These findings do not establish reconstruction superiority.

## Limitations

- Camera intrinsics remain provisional.
- Some source photographs may have been cropped.
- Cross-detector feature identities are not fused.
- Hybrid feature-track fragmentation remains possible.
- Visual mask and matching approval remain pending.
- Image graph connectivity does not guarantee successful SfM.
- No camera poses or 3D points have been estimated.
- No ground-truth reconstruction accuracy is established.

## Completion

Technical verification: PASS.
Next module: Level 11 - Structure from Motion.
