# Level 14 - Dense Multi-View Stereo Handoff

## Current checkpoint

Levels 0-13 computationally completed.

Object: Buddha-S01
Defense: 21 December 2026

Read:
- STATUS.md
- docs/LEVEL_13.md
- docs/LEVEL_13_RUN.md

## Primary dense reconstruction input

Normalized hybrid:

runs/coordinate-normalization-20261219-110102-313471/hybrid/sparse/0

Registered images: 96
Sparse points: 43459
Observations: 216420

## Fallback input

Original hybrid:

runs/sfm-hybrid-primary-20261218-223734-7506173/sparse/0

Normalization is not a mathematical prerequisite for
COLMAP dense reconstruction.

## Comparison baseline

Normalized learned:

runs/coordinate-normalization-20261219-110102-313471/learned/sparse/0

Preserve SIFT as the incomplete classical baseline.

Do not substitute the incomplete SIFT model for the primary
dense reconstruction candidate.

## Pinned independent audit

runs/coordinate-alignment-audit-20261219-110828-680270

SHA256:
75888aa8104f6e302368bec9d298b119d1b15e70dc5e93d8b1b0b2fb284185bf

## Level 14 objectives

14.1 - Input, image-path and COLMAP CUDA verification.
14.2 - Dense workspace creation and image undistortion.
14.3 - Resource-conscious PatchMatch stereo pilot.
14.4 - Full hybrid depth and normal map reconstruction.
14.5 - Stereo fusion and dense point cloud assessment.
14.6 - Independent checkpoint verification and documentation.

## Technical requirements

- Verify installed COLMAP command options before execution.
- Use native CUDA-enabled COLMAP rather than CPU PyCOLMAP
  for CUDA-dependent dense stereo.
- Match reconstructed image names to the actual working
  image root used during sparse reconstruction.
- Preserve image dimensions and observation coordinates.
- Review foreground masks before dense reconstruction.
- Ensure mask and image undistortion consistency.
- Do not assume sparse feature masks automatically constrain
  dense stereo.
- Begin with a memory-conscious connected pilot.
- Preserve all original models and image files.
- Save command logs, depth maps, normal maps and fused clouds.
- Verify fusion before moving to point cloud processing.
- Maintain separate experimental branch outputs.

## Hardware

Windows 11
AMD Ryzen 7 8845HS
16 GB RAM
NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM
COLMAP 4.2.1 CUDA build
PyCOLMAP 4.2.1 CPU build

## Remaining limitations

- Calibration metadata unavailable.
- Possible original image cropping.
- Final mask approval pending.
- Repeated-image tracks.
- Radial distortion and spatial diagnostic flags.
- No validated physical scale or ground-truth geometry.
- Surface completeness unestablished.

## Priority

Complete the first Buddha dense cloud and mesh before
the defense. Defer nonessential comparative experiments
until the primary hybrid prototype is secured.
