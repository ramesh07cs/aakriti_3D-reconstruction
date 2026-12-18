# Level 11 - Structure from Motion

## Objective

Estimate camera poses and sparse 3D structure using
the three audited custom COLMAP databases.

## Method

- COLMAP 4.2.1 incremental mapper.
- Identical saved mapper configurations across branches,
  excluding database and output paths.
- Provisional per-image SIMPLE_RADIAL camera models.
- Incremental registration and triangulation.
- Local and global bundle adjustment.
- CPU bundle adjustment with eight threads.
- Original databases preserved.
- Separate working databases and reconstruction outputs.

## Experimental branches

1. Classical SIFT.
2. SuperPoint and LightGlue.
3. Confidence-guided hybrid matching.

## Findings

The learned and hybrid branches registered all 96 images.
The SIFT branch registered only 20 images.

The hybrid branch maintained full registration with
8.95% fewer verified correspondences than learned-only.

Compared with learned-only, hybrid produced:
- 1.38% more sparse points.
- 1.60% lower mean reprojection error.
- 5.89% shorter SfM execution time.
- 3.01% shorter mean track length.

These are preliminary single-dataset observations,
not proof of general hybrid superiority.

## Limitations

- Unknown camera calibration.
- Potential image cropping.
- No metric scale or ground-truth geometry.
- Possible cross-detector track fragmentation.
- Mask approval remains pending.
- SIFT reconstruction is incomplete.
- Runtime covers SfM, not the entire pipeline.
- Learned visual similarity is user-reported.
- Absolute geometric accuracy remains unestablished.
- Only one execution per branch.
