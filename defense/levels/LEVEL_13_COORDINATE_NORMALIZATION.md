# Level 13 — Coordinate Alignment and Normalization

Status: **IMPLEMENTED — technical PASS (independent audit). The result is a relative, non-metric coordinate convention; it does NOT establish physical scale, true vertical direction, or geometric accuracy.**
Object/session: Buddha-S01; three normalised sparse models and two comparison alignments.
Evidence tags: **[R]** read from config/source/run files in this task, **[D]** from `docs/`/`STATUS.md`, **[C]** calculated here (formula given), **[I]** interpretation, **[3P]** standard theory, **n/a** not recorded.
Third-party parts: PyCOLMAP model I/O and the cited Umeyama (1991) algorithm; the normalisation policy, rotation construction, alignment implementation, invariance checks and audit are project-specific.

## 1. Objective and pipeline role
Place each independent sparse reconstruction in a **reproducible canonical coordinate frame** (right-handed, \(+Z\) "up", object centred at the origin, unit bounding-box diagonal) and measure how well the learned and SIFT models agree with the hybrid model using their common cameras. The **normalised hybrid model** is the input to dense reconstruction (Level 14); the original hybrid model remains the fallback.

## 2. Problem and motivation
SfM models from different runs live in arbitrary frames: each has its own rotation, translation and scale (COLMAP chooses them from the initial pair). Comparing models, plotting them consistently, or passing one to dense stereo requires a defined frame. Because the reconstruction is metric-free (similarity ambiguity), the frame can only be fixed by convention, not physically.

## 3. Inputs and dependencies
| Input | Detail |
|---|---|
| Models | `runs/sfm-{sift,learned,hybrid}-primary-…/sparse/0` (15 binary fingerprints verified through the Level 12 audit) |
| Ring labels | bottom/mid/top per registered image (from image inventory) |
| Policy | `configs/level13_normalization_v1.json` (SHA-256 `6c5467a4…3655a`) |
| Input verification | `runs/alignment-inputs-20261219-105115-243083` (SHA-256 `b6464a2b…a892`) |

## 4. Algorithms and mathematical foundations
### 4.1 Ambiguities of SfM coordinates [3P]
A reconstruction \(\{X_j,(R_i,t_i)\}\) is unchanged in all projections under a **similarity transform** \(X\mapsto sQX+T\) (\(s>0\) uniform scale, \(Q\in SO(3)\), \(T\in\mathbb R^3\); 7 degrees of freedom): camera poses transform as
\[
R_i'=R_iQ^\top,\quad t_i'=s\,t_i-R_i'T,\quad C_i'=sQC_i+T ,
\]
which gives \(X_c'=sX_c\), so the normalised coordinates \(X_c'/Z_c'\) — and therefore pixel projections and reprojection errors — are exactly unchanged. Intrinsics are untouched. (Verified formulas: `expected_t = scale·t − R'·translation`, `expected_C = scale·Q·C + translation` in `run_level13_alignment.py`.)

### 4.2 Normalisation policy implemented (`run_level13_normalization.py`)
1. **Up axis:** unit vector \(z=\frac{\bar C_{top}-\bar C_{bottom}}{\|\bar C_{top}-\bar C_{bottom}\|}\) from the **centroids of the top-ring and bottom-ring camera centres** (requires both rings; rejects degenerate separation \(\le10^{-6}\times\) camera spread).
2. **Horizontal reference (yaw):** a common **mid-ring** camera (first in lexicographic image-name order that is mid-ring in both learned and hybrid and has non-degenerate horizontal offset); \(h=(C_{ref}-\bar C_{mid})\) projected onto the plane orthogonal to \(z\); \(x=h/\|h\|\), \(y=z\times x\) (normalised), \(x=y\times z\); \(Q=[x;y;z]\) (checked orthogonal, \(\det Q=1\), \(Qz=(0,0,1)\)).
3. **Centre:** the arithmetic centroid \(c\) of all sparse points; \(x\mapsto Q(x-c)\).
4. **Scale:** \(s=1/D\) where \(D\) is the **full bounding-box diagonal of the rotated points**, so the normalised diagonal is 1: \(x'=sQ(x-c)\), translation \(T=-sQc\); forward and inverse 4×4 matrices saved and checked (\(M^{-1}M=I\)).
5. **SIFT exception:** it has no bottom cameras, so the up axis is undefined; the rotation is the identity (status `UNRESOLVED_MISSING_BOTTOM_RING`) and only centring and scaling are applied.
The camera-ring up axis is an **assumption about capture geometry** (rings at increasing elevation), not a measured vertical.

### 4.3 Cross-branch alignment (Umeyama 1991) [3P + project implementation]
Given matched point sets \(X=\{x_i\}\) (source) and \(Y=\{y_i\}\) (reference), the least-squares similarity \(\min_{s,Q,T}\sum_i\|y_i-(sQx_i+T)\|^2\) has the closed form: \(\mu_x,\mu_y\) = centroids, \(\sigma_x^2=\frac1n\sum\|x_i-\mu_x\|^2\), covariance \(\Sigma=\frac1n\sum(y_i-\mu_y)(x_i-\mu_x)^\top=UDV^\top\) (SVD), \(S=\mathrm{diag}(1,1,\det(UV^\top))\), \(Q=USV^\top\), \(s=\mathrm{tr}(DS)/\sigma_x^2\), \(T=\mu_y-sQ\mu_x\). The code checks numerical rank (3 for both fits), reflection correction, \(\det Q=1\) and positive scale. **Correspondences are the camera centres of images registered in both models, matched by image name** (not sparse point IDs). Reference: **normalised hybrid**; sources: normalised learned (96 common cameras) and normalised SIFT (20).

### 4.4 Diagnostics
Camera-centre RMSE before/after alignment; **relative RMSE** = RMSE/reference RMS spread (so 0.0089 = 0.89 %); mean rotation error between corresponding camera orientations; residual P95 and maximum; the **percentile/central extent ratio** = diagonal of the 1–99 percentile box of the rotated points ÷ full-box diagonal (lower values mean a few extreme points inflate the bounding box); ring separation/camera spread \(=\|\bar C_{top}-\bar C_{bottom}\|/\)spread.

## 5. Actual implementation workflow
13.1 input verification (Level 12 audit lineage, 15 fingerprints, PyCOLMAP 4.2.1, counts, camera identities) → 13.2 policy file → 13.3 normalisation of the three branches (PyCOLMAP `Sim3d`-style transforms applied to the model; saves normalised COLMAP binaries, `sparse_normalized.ply`, `transform.json`) → 13.4 alignment of learned and SIFT to hybrid → plots (`run_level13_plots.py`) → 13.5 independent audit: every point and observation checked for all five transformations, independent NumPy SIMPLE_RADIAL projections and direct PyCOLMAP projections.
Original models are preserved unchanged; no point or camera is removed.

## 6. Scripts and modules
| File | Responsibility |
|---|---|
| `scripts/verify_level13_inputs.py` | 13.1 gate (also hard-codes expected registration/ring counts for the three branches) |
| `scripts/run_level13_normalization.py` | policy, rotation/scale construction, transformed models and files |
| `scripts/run_level13_alignment.py` | Umeyama alignment of learned/SIFT to hybrid (expects 96 and 20 common cameras) |
| `scripts/run_level13_plots.py` | two diagnostic plots |
| `scripts/verify_level13_checkpoint.py` | independent audit |
| `configs/level13_normalization_v1.json` | policy |
Import structure: Level 13 scripts import helpers from `verify_level12_inputs.py`.

## 7. Parameters and documented rationale (`configs/level13_normalization_v1.json`)
| Parameter | Value | Rationale in the repository |
|---|---|---|
| `coordinate_system` | right_handed | convention |
| `canonical_up_axis` | [0, 0, 1] | convention |
| `up_axis_method` | `top_minus_bottom_camera_centroids` | uses the capture rings; no independent rationale |
| `yaw_method` | `common_mid_ring_camera_reference` | fixes the horizontal rotation across branches |
| `reference_camera_order` | lexicographic image name | determinism |
| `centering_method` | `arithmetic_sparse_point_centroid` | simple; sensitive to outliers (not discussed) |
| `scale_method` | `rotated_full_bounding_box_diagonal` | simple; sensitive to extreme points |
| `target_diagonal` | 1.0 | unit scale (no physical meaning) |
| `missing_ring_policy` | `preserve_original_rotation` | SIFT |
| `numerical_axis_relative_tolerance` | 1e-6 | numerical |
| `preserve_intrinsics/observation_ids/original_models` | true | invariance |
| `remove_points` | false | read-only policy |
| **`metric_scale`** | **false** | no physical scale claim |
| `prototype_branch` / `comparison_branch` / `cross_branch_reference` | hybrid / learned / hybrid | project design |

## 8. Experimental results [R/D] (`coordinate-normalization-20261219-110102-313471`, `cross-branch-alignment-20261219-110424-132205`, audit `coordinate-alignment-audit-20261219-110828-680270`)
### 8.1 Normalisation
| Metric | SIFT | Learned | Hybrid |
|---|---:|---:|---:|
| Registered images / points / observations | 20 / 1,410 / 5,040 | 96 / 42,866 / 220,093 | 96 / 43,459 / 216,420 |
| Normalisation scale \(s\) | 0.1152640444 | 0.2713364049 | 0.2389093329 |
| Original bounding-box diagonal \(1/s\) [C] | 8.676 | 3.685 | 4.186 |
| Normalised diagonal | 1.0 | 1.0 | 1.0 |
| Centroid norm after | 1.080e-15 | 2.616e-15 | 1.371e-15 |
| Central (1–99 %)/full extent ratio | 0.6014 | 0.8704 | 0.7661 |
| Ring separation / camera spread | unavailable | 1.0355 | 1.0301 |
| Orientation status | `UNRESOLVED_MISSING_BOTTOM_RING` (identity rotation) | estimated | estimated |

### 8.2 Alignment to the normalised hybrid
| Metric | Learned (96 cameras) | SIFT (20 cameras) |
|---|---:|---:|
| Numerical source / reference rank | 3 / 3 | 3 / 3 |
| Alignment scale | 0.8784106353 | 1.0177365450 |
| Camera RMSE before → after | 0.1265587929 → 0.0077882285 | 1.0922978825 → 0.0649091862 |
| RMSE reduction [D; C = 1 − after/before] | 93.846 % | 94.058 % |
| Relative RMSE (after/reference spread) | 0.008885951 | 0.159824008 |
| Residual P95 / maximum | 0.017921720 / 0.030534663 | 0.075889690 / 0.253235956 |
| Mean rotation error before → after (°) | 0.146005 → 0.133728 | 98.126674 → 4.002792 |
| Aligned bounding-box diagonal | 0.878542 | 1.037644 |

### 8.3 Independent audit
| Transformation | Points | Observations | Max projection difference (px) |
|---|---:|---:|---:|
| Hybrid normalisation | 43,459 | 216,420 | 2.046363e-12 |
| Learned normalisation | 42,866 | 220,093 | 1.639615e-12 |
| SIFT normalisation | 1,410 | 5,040 | 7.190187e-13 |
| Learned alignment | 42,866 | 220,093 | 1.271057e-12 |
| SIFT alignment | 1,410 | 5,040 | 1.023182e-12 |
Totals: 132,011 point checks, 666,686 observation checks (repeated across stages, not unique geometry), 656 direct projection samples, 15/15 original binaries, 37/37 generated artifacts; track and observation identities, intrinsics preservation, and preservation of original/normalised/aligned models PASS; 0 points removed.

## 9. Significant observations and research findings
- **[V] Validity of the transformations:** all five similarity transformations reproduce every projection to ≤2.05e-12 px; normalisation and alignment are exact reparametrisations that **do not change reprojection error or internal geometry** and cannot correct inaccurate geometry.
- **[O]** Learned and hybrid frames agree closely even *before* alignment in rotation (mean orientation difference 0.146°), and camera RMSE falls from 0.127 to 0.0078 (relative 0.89 %) after a similarity fit. **[I]** The two models are nearly the same solution (identical graphs and 96/96 registration), so agreement shows consistency between runs, not accuracy; both share the same intrinsics, masks and features.
- **[O]** SIFT (20 cameras) aligns much less well (relative RMSE 16 %, rotation 4.0° after; 98.1° before, since its orientation is unresolved); the plot `camera_alignment_comparison.png` shows the same contrast.
- **[O]** The normalisation scale is **sensitive to extreme points**: hybrid's central/full extent ratio (0.766) is lower than learned's (0.870), i.e. more extreme points inflate its bounding box. [I] The alignment scale of 0.878 (rather than 1.0) shows that the two normalised models differ in size by about 12 %, plausibly because of different extreme points (not tested). A robust scale (e.g. percentile extent) would change \(s\); the choice of full bounding box is a convention.
- **[O]** The ring-based up axis is stable across branches (ring separation ≈ 1.03 camera spreads for learned and hybrid) but is an assumption: the physical vertical was **not independently verified**; the Level 12 camera plots show bottom-ring cameras at larger \(Z\) in the raw COLMAP frame, i.e. COLMAP's frame orientation is arbitrary, which is why a convention is needed.
- **Normalisation vs physical calibration:** setting the bounding-box diagonal to 1.0 gives a *unitless* frame; it neither measures real dimensions nor tells whether the statue's proportions are right. Metric scale would need a known dimension, a scale bar or reference geometry — none exists (`metric_scale: false`).
- **Selected artifact:** `runs/coordinate-normalization-20261219-110102-313471/hybrid/sparse/0` is the primary dense-reconstruction input; fallback: the original hybrid model; learned remains the comparison baseline. The decision rests on the Level 12 readiness labels (mixed evidence; hybrid superiority not established).

## 10. Output artifacts and downstream dependencies
| Artifact | Location | Used by |
|---|---|---|
| Normalised models | `coordinate-normalization-…/{sift,learned,hybrid}/{sparse/0/*.bin, sparse_normalized.ply, transform.json}` | **Level 14 (hybrid)**; comparison |
| Aligned comparison models | `cross-branch-alignment-…/{learned,sift}/{sparse/0/*.bin, sparse_aligned.ply, alignment_transform.json, camera_residuals.csv}` | comparison only |
| Plots | `coordinate-alignment-plots-…111358-051300/{camera_alignment_comparison,normalization_invariance}.png` (identical duplicate run `…111157-731117`) | documentation |
| Policy / inputs / audit | `configs/level13_normalization_v1.json`; `alignment-inputs-…`; `coordinate-alignment-audit-…` (SHA-256 `75888aa8…185bf`) | provenance |
Run SHA-256: normalisation `595567db…c28ec`, alignment `b3b2e78e…6a32b`.

## 11. Verification and checkpoint status
Technical PASS: 13.1 input verification; normalised diagonals 1.0 and centroids ≈ 1e-15; forward/inverse transform consistency; Umeyama rank diagnostics; independent audit as in §8.3. Claim boundaries recorded: physical accuracy, vertical axis, metric scale, surface completeness NOT_ESTABLISHED; dense reconstruction NOT_RUN at this level; general hybrid superiority NOT_ESTABLISHED.
Note: two identical plot runs exist and neither is named as the pin in the docs.

## 12. Challenges and limitations
1. **Convention, not measurement:** the up axis (ring centroid difference), yaw reference and scale (bounding-box diagonal) are conventions; the physical vertical and metric scale are unknown.
2. **Outlier sensitivity:** centroid and full bounding-box diagonal are not robust; extreme points change \(s\) and the centre.
3. **SIFT frame unresolved** (no bottom ring); its alignment quality is poor and only comparison-grade.
4. **Alignment uses camera centres only** and assumes name-matched images correspond to the same physical views; relative agreement ≠ accuracy.
5. **Transformations cannot fix geometric errors**: if intrinsics/focal–depth are wrong, the normalised model inherits the error.
6. **Provisional calibration, possible crops, pending mask approval** carry through.
7. The audit totals repeat checks across stages; they are not independent evidence of unique geometry.
8. The scripts hard-code expected branch counts (96/20) and the three-ring model.

## 13. Viva questions
1. **Why do different SfM reconstructions have different coordinate systems?** The mapper fixes the gauge from its initial pair and has no absolute reference; the model is determined only up to rotation, translation and uniform scale.
2. **State the similarity transformation and how poses change.** \(x'=sQx+T\); camera pose \(R'=RQ^\top\), \(t'=st-R'T\), centre \(C'=sQC+T\); projections are unchanged.
3. **How did you define the canonical frame?** Up axis from top-minus-bottom ring camera centroids; yaw from a common mid-ring camera; origin at the sparse-point centroid; scale so the rotated bounding-box diagonal is 1; right-handed.
4. **Why is that frame not physical?** The vertical is inferred from the assumed ring structure and the scale is set to 1 by convention; no real dimension or reference is available.
5. **What did you do about the SIFT model?** It has no bottom cameras so the up axis is undefined; I only centre and scale it (identity rotation), and align it to hybrid for comparison.
6. **Explain Umeyama alignment.** Closed-form least-squares similarity between matched point sets via SVD of the cross-covariance, with reflection correction and scale \(\mathrm{tr}(DS)/\sigma_x^2\); applied to common registered camera centres matched by image name.
7. **What do the alignment results show?** Learned and hybrid camera centres agree to 0.78 % of the unit diagonal after alignment (relative RMSE 0.89 %); SIFT residuals are far larger (relative 16 %). This indicates consistency of the learned/hybrid solutions, not accuracy.
8. **How do you know the transformation is valid?** Independent NumPy and PyCOLMAP projections of all points/observations agree to ≤2.05e-12 px; \(M^{-1}M=I\); intrinsics and observation IDs are preserved.
9. **Does normalisation improve the reconstruction?** No; it is a reparametrisation and leaves reprojection error and shape unchanged.
10. **What is a weakness of the scale choice?** The bounding-box diagonal depends on extreme points (hybrid central/full ratio 0.77), so the scale is not robust.
11. **Which model goes to dense reconstruction and why?** The normalised hybrid (prototype priority from Level 12); the original hybrid model is the fallback and learned the baseline; this reflects the project aim and mixed evidence, not proven superiority.
12. **How could metric scale be obtained?** From a known dimension, scale marker or measured reference geometry; none exists in this dataset.

## 14. Evidence references
`scripts/{verify_level13_inputs,run_level13_normalization,run_level13_alignment,run_level13_plots,verify_level13_checkpoint}.py` (normalisation and Umeyama code read); `configs/level13_normalization_v1.json`; `docs/LEVEL_13.md`, `LEVEL_13_RUN.md`, `LEVEL_13_HANDOFF.md`, `STATUS.md` (Level 13 Checkpoint); `runs/{alignment-inputs-20261219-105115-243083, coordinate-normalization-20261219-110102-313471, cross-branch-alignment-20261219-110424-132205, coordinate-alignment-audit-20261219-110828-680270, coordinate-alignment-plots-20261219-111157-731117, coordinate-alignment-plots-20261219-111358-051300}`; Umeyama, S. (1991), IEEE TPAMI 13(4):376–380, DOI 10.1109/34.88573; `defense/PROJECT_AUDIT.md`, `defense/05_LIMITATIONS.md` §6.
