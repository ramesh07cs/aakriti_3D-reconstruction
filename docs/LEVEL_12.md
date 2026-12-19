# Level 12 - Sparse Reconstruction Quality Assessment

Date: 19 December 2026
Object: Buddha-S01
Technical status: PASS

## Objective

Evaluate the classical SIFT, learned SuperPoint-LightGlue,
and confidence-guided hybrid sparse reconstructions before
coordinate normalization and dense reconstruction.

The assessment is read-only and preserves all original models.

## Methodology

### 12.1 Input verification

- Verified PyCOLMAP 4.2.1 compatibility.
- Verified all 15 original binary model fingerprints.
- Verified historical metadata and image inventory.
- Confirmed registration, point and observation counts.

### 12.2 Statistical extraction

- Extracted image registration and ring coverage.
- Extracted camera intrinsics and poses.
- Extracted sparse points and observations.
- Verified bidirectional observation-track consistency.
- Distinguished track length from distinct viewing cameras.

### 12.3 Reprojection assessment

- Independently projected reconstructed points into cameras.
- Calculated observation-weighted and point-weighted errors.
- Calculated distributions, percentiles and RMSE.
- Compared the 20 commonly registered images.
- Identified high-error points using branch-specific P95.

### 12.4 Camera assessment

- Evaluated normalized focal lengths and radial distortion.
- Evaluated camera centers and viewing directions.
- Evaluated relative camera distances and viewpoint angles.
- Checked radial monotonicity over observed rays.
- Applied Tukey 1.5-IQR exploratory diagnostic flags.

### 12.5 Sparse geometry assessment

- Calculated normalized nearest-neighbor distances.
- Evaluated distinct-view and cross-ring support.
- Calculated effective triangulation angles.
- Evaluated spatial covariance and PCA variance ratios.
- Identified potential spatial outliers without removing points.

### 12.6 Comparative evaluation

- Consolidated all three experimental branches.
- Compared hybrid against learned-only.
- Evaluated conditional readiness for dense reconstruction.
- Compared radial distortion flag overlap.
- Avoided an arbitrary composite quality score.

### 12.7 Independent verification

- Verified six checkpoint summaries and 75 artifacts.
- Decoded ten diagnostic plots.
- Verified all 15 original model binaries.
- Independently aggregated residual and track statistics.
- Checked 400 direct PyCOLMAP projection samples.

## Principal findings

SIFT registered only 20 of 96 images and failed to
register the bottom capture ring.

Learned and hybrid registered all 96 images.

Compared with learned-only, hybrid produced:

- 1.38% more sparse points.
- 1.60% lower mean point reprojection error.
- 1.50% lower mean observation reprojection error.
- 4.34% lower mean observation error on common images.
- 4.70% more cross-ring-supported points.
- 2.84% lower mean distinct-view support.
- 2.09% fewer three-ring-supported points.
- 1.41% lower median best effective triangulation angle.

Hybrid had 244 radius-outlier flags versus 120 for learned.
These are exploratory statistical flags, not confirmed errors.

Both complete branches had 17 radial distortion flags,
with 16 flagged images shared between them.

## Research interpretation

The hybrid method demonstrates promising but modest
differences relative to learned-only reconstruction.

Lower reprojection error does not independently establish
better physical geometry or surface completeness.

The common-image comparison controls image coverage but
does not guarantee identical feature observations.

No general superiority is established from one object.

## Limitations

- Unknown original camera calibration.
- Possible image cropping.
- Provisional per-image camera intrinsics.
- Repeated-image tracks in all branches.
- Pending final visual mask approval.
- Branch-specific statistical diagnostic thresholds.
- No ground-truth geometry or physical scale.
- No validated absolute geometric accuracy.
- Single-object, single-run comparison.
- Dense reconstruction and mesh generation not yet tested.

## Decision

Prioritize hybrid for the first complete reconstruction.
Preserve learned as the principal comparison baseline.
Preserve SIFT as the incomplete classical baseline.

No points or cameras were removed.

Proceed to Level 13 - Coordinate Alignment and Normalization.
