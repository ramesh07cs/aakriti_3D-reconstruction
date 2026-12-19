# Level 13 - Coordinate Alignment and Normalization Handoff

## Current checkpoint

Levels 0-12 technically completed.

Object: Buddha-S01
Defense: 21 December 2026

Read STATUS.md, LEVEL_12.md and LEVEL_12_RUN.md.
Prioritize verified implementation and experimental outputs.

## Pinned sparse models

Hybrid:
runs/sfm-hybrid-primary-20261218-223734-7506173/sparse/0

Learned:
runs/sfm-learned-primary-20261218-224855-2115332/sparse/0

SIFT:
runs/sfm-sift-primary-20261218-225820-3839775/sparse/0

## Pinned Level 12 audit

runs/sparse-quality-audit-20261219-102922-654474

Summary SHA256:
ccec1052ca1613887d88083ba1cfbd588df2d89fbcc3c9e4a0556b884d8d523a

## Objectives

### 13.1 Input verification

- Verify original model fingerprints.
- Verify Level 12 audit provenance.
- Confirm PyCOLMAP compatibility.
- Preserve all original models.

### 13.2 Similarity transformation

- Explain SfM gauge freedom.
- Explain translation, rotation and uniform scale.
- Establish reproducible normalization conventions.
- Preserve camera-to-point projection consistency.

### 13.3 Coordinate normalization

- Create separate normalized reconstruction outputs.
- Record transformation matrices and inverse transforms.
- Apply consistent transformations to points and camera poses.
- Do not modify camera intrinsics unnecessarily.
- Do not claim physical units or real-world scale.

### 13.4 Cross-branch alignment

- Establish common registered image identities.
- Evaluate camera-center-based similarity alignment.
- Use hybrid as the reference coordinate system if suitable.
- Assess alignment residuals and degeneracy.
- Do not assume sparse point IDs correspond across branches.
- Treat SIFT alignment cautiously due to incomplete coverage.
- Defer nonessential alignment experiments if necessary.

### 13.5 Verification

- Verify unchanged registration and observation counts.
- Verify reprojection invariance within numerical tolerance.
- Verify camera and point transformation consistency.
- Verify inverse transformation consistency.
- Verify original model preservation.

### 13.6 Closure

- Save numerical summaries and diagnostic plots.
- Update STATUS.md.
- Create Level 13 documentation and Level 14 handoff.
- Commit, push and export source ZIP.

## Dense reconstruction preparation

Prioritize hybrid for the first dense reconstruction.

Before Level 14:

- Verify native COLMAP CUDA availability.
- Verify image paths and image dimensions.
- Review mask suitability for dense reconstruction.
- Preserve image-undistortion consistency.
- Use a resource-conscious PatchMatch pilot.
- Preserve learned and SIFT experimental baselines.

Normalization is not a mathematical prerequisite for COLMAP
dense reconstruction. Original valid sparse models remain
available if normalized model integration causes difficulties.

## Hardware

Windows 11
AMD Ryzen 7 8845HS
16 GB RAM
NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM
Python 3.11.7
COLMAP 4.2.1 CUDA build
PyCOLMAP 4.2.1 CPU build

## Research constraints

- No fabricated ground-truth geometry.
- No fabricated metric scale.
- No unsupported superiority claims.
- Preserve original photographs and reconstruction outputs.
- Postpone ML selector training.
- Prioritize first successful mesh through Level 17.
