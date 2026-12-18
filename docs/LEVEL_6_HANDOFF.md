# Level 6 Handoff - Classical and Learned Matching

## Current state

Levels 0-5 technically completed.
Individual mask and overlay visual approval remain pending.

Defense: 21 December 2026.
Prioritize one successful Buddha reconstruction.

## Read before implementation

- STATUS.md
- docs/LEVEL_3.md
- docs/LEVEL_4.md
- docs/LEVEL_4_RUN.md
- docs/LEVEL_5.md
- docs/LEVEL_5_RUN.md

Inspect actual source scripts and manifest schemas.
Do not assume SIFT and SuperPoint use identical schemas.

## Pinned inputs

Object: Buddha-S01
Images: 96
Bottom: 35
Mid: 33
Top: 28

Initial candidate pairs: 934
Recovery pairs: 3626
Candidate graph connected components: 1

Input manifest:
runs/pairing-inputs-20261218-161151-801359/input_manifest.csv

SIFT run:
runs/sift-features-20261218-170559-065929

SuperPoint run:
runs/superpoint-features-20261218-173738-896445

SuperPoint manifest SHA256:
6b16a04324d67989adda75c18008157daac0167125b0da0f64e73d056a6db037

## Verified feature outputs

SIFT:
- 96 archives
- 371946 retained keypoints
- 128-dimensional float32 descriptors

SuperPoint:
- 96 archives
- 339043 retained keypoints
- 256-dimensional float32 descriptors
- 3/3 pilot/full exact array agreement

Both branches share the same pinned image/mask inputs
and zero-based working-image coordinate system.

## Level 6 objective

Produce separate raw correspondence sets for the same
934 candidate image pairs using:

1. SIFT descriptor matching with OpenCV BFMatcher,
   L2 distance and Lowe ratio filtering.

2. SuperPoint descriptor matching using pretrained
   LightGlue on the local CUDA GPU.

## Implementation requirements

- Verify pinned feature archives and candidate-pair inputs.
- Inspect the actual installed LightGlue API.
- Validate keypoint and descriptor tensor orientation.
- Supply original working-image dimensions to LightGlue.
- Do not re-extract or reorder saved features.
- Preserve original feature indices.
- Save correspondence index pairs and numerical scores.
- Record classical distance and ratio information.
- Record learned matching confidence separately.
- Keep matching scores method-specific.
- Record matching settings, runtime and GPU memory.
- Validate index bounds and correspondence uniqueness.
- Begin with a representative pilot.
- Process all 934 candidate pairs in both branches.
- Preserve zero-match pairs and failure records.
- Keep baseline and learned outputs separate.
- Generate representative match visualizations.
- Independently verify saved outputs.
- Preserve the 3626 recovery pairs for later use.

## Important constraints

Do not interpret raw correspondences as geometric inliers.
Do not compare Lowe ratios directly with LightGlue scores.
Do not merge incompatible feature index spaces.
Do not perform selector training in this level.
Do not modify original images, masks or feature archives.
Avoid unnecessary dependency installation.

## Environment

Windows 11
AMD Ryzen 7 8845HS
16 GB RAM
NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM
Python 3.11.7
PyTorch 2.9.1+cu126
OpenCV 4.11.0.86

LightGlue revision:
5a650c444718caffc2669dc0094cde908f42dd73

## Subsequent modules

Level 7: Independent RANSAC geometric verification.
Level 8: Pair-quality numerical feature extraction.
Level 9: Rule-based confidence-guided hybrid selector.
Level 10: Custom COLMAP database integration.
Level 11: Structure from Motion.
Level 12: Sparse reconstruction quality assessment.
Level 13: Coordinate alignment and normalization.
Level 14: Dense multi-view stereo.
Level 15: Point cloud processing.
Level 16: Mesh generation.
Level 17: Mesh quality assessment.

No real reconstruction or hybrid superiority claim
has yet been established.
