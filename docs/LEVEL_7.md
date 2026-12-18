# Level 7 - Geometric Verification

## Objective

Independently verify SIFT and SuperPoint-LightGlue
correspondences using robust fundamental matrix estimation.

## Implementation

1. Verify input integrity and estimator compatibility.
2. Evaluate 13 image pairs using two estimators.
3. Compare thresholds of 1.0, 1.5, 2.0 and 3.0 pixels.
4. Select a common geometric configuration.
5. Process all 934 candidate pairs per branch.
6. Independently audit the resulting archives.

## Scripts

- scripts/verify_level7_inputs.py
  Validates inputs and robust estimation compatibility.

- scripts/run_level7_geometry.py
  Estimates fundamental matrices and homographies,
  calculates Sampson residuals and preserves inlier masks.

- scripts/verify_level7_checkpoint.py
  Independently audits geometry archives, correspondence
  integrity, residuals, model rank and graph connectivity.

## Mathematical foundation

Corresponding homogeneous image coordinates satisfy:

x_b^T F x_a = 0

F is a 3x3 fundamental matrix with rank two.

The squared Sampson distance approximates geometric
correspondence error using the epipolar constraint.

The square root of this distance is recorded in pixels.

Camera calibration metadata is unavailable, so the
fundamental matrix is used instead of assuming known
camera intrinsics for essential matrix estimation.

## Selected configuration

- Estimator: USAC_MAGSAC
- Threshold: 2.0 working-image pixels
- Confidence: 0.999
- Maximum iterations: 10000
- Seed: 42
- CPU threads: 1
- OpenCV: 4.11.0

The threshold was selected from the pilot as a compromise
between correspondence support and geometric residuals.

It is not a ground-truth-validated optimum.

## Design decisions

- Preserve both branches independently.
- Preserve original correspondence indices and scores.
- Preserve raw and unique correspondence statistics.
- Preserve native and common inlier masks.
- Retain unsuccessful and insufficient pair records.
- Treat homography dominance as a diagnostic.
- Preserve all 3626 recovery pairs.
- Separate model estimation from pair acceptance.
- Do not train a classifier or perform hybrid selection.

## Limitations

Geometric consistency does not guarantee correct matches,
sufficient parallax or successful camera registration.

Individual mask approval, visual overlay approval,
foreground-normalized coverage, near-duplicate analysis
and complete pilot/full reproducibility remain pending.
