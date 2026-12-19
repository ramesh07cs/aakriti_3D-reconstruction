# Level 12 — Sparse Reconstruction Quality Assessment

Status: **IMPLEMENTED — technical PASS (independent audit); read-only assessment (0 points/cameras removed). Hybrid superiority is NOT established; absolute geometric accuracy, scale and completeness are NOT_ESTABLISHED.**
Object/session: Buddha-S01; three sparse models (SIFT, learned, hybrid) from Level 11.
Evidence tags: **[R]** read from run files/scripts in this task, **[D]** from `docs/`/`STATUS.md`, **[C]** calculated here (formula/source given), **[I]** interpretation, **n/a** not recorded.
All Level 12 code is project-specific (NumPy/pandas/SciPy/PyCOLMAP readers); no third-party reconstruction algorithm is involved.

## 1. Objective and pipeline role
Quantify the three Level 11 sparse reconstructions beyond point counts — registration, reprojection error, tracks, camera geometry, point distribution — and decide which model(s) proceed to normalisation and dense reconstruction. The assessment is deliberately **observational**: it flags but never deletes cameras or points, and it avoids an arbitrary composite score.

## 2. Problem and motivation
Point count and mean reprojection error alone mislead: the SIFT model has the *lowest* mean error (0.634 px) because it contains only 20 images and 1,410 points. A fair comparison needs coverage (registered images per ring), error *distributions*, track/view support, triangulation geometry, camera plausibility and a comparison restricted to commonly registered images. Without ground truth, only internal-consistency and plausibility diagnostics are possible.

## 3. Inputs and dependencies
| Input | Detail |
|---|---|
| Models | `runs/sfm-{sift,learned,hybrid}-primary-…/sparse/0` (15 binary files fingerprinted; Level 11 audit) |
| Metadata | image inventory with ring labels (Level 1/3), historical summaries |
| Tooling | PyCOLMAP 4.2.1 (reader), NumPy, pandas, SciPy (`cKDTree`), Matplotlib |
| Config | none (thresholds in scripts and `docs/LEVEL_12.md`) |

## 4. Metrics and mathematical definitions (verified against `scripts/run_level12_*.py`)
### 4.1 Registration
Registered-image ratio \(=\) registered/96, also by ring (bottom/mid/top).

### 4.2 Reprojection error (`run_level12_reprojection.py`)
For observation \(j\) of point \(X\) in image \(i\) with pose \((R_i,t_i)\) (world-to-camera) and SIMPLE_RADIAL parameters \((f,c_x,c_y,k)\) — recomputed independently of COLMAP:
\[
X_c=R_iX+t_i,\ \ (x_n,y_n)=\tfrac{(X_c)_{1,2}}{(X_c)_3},\ \ \hat u=f\,(x_n,y_n)\,(1+k\,r^2)+(c_x,c_y),\ \ e_{ij}=\|\hat u_{ij}-u_{ij}\|_2,
\]
valid only if depth \(>0\) and all values are finite (invalid projections: 0; non-positive depths: 0 in every branch).
- **Observation-weighted** statistics: mean, median, std, RMSE \(=\sqrt{\overline{e^2}}\), P95, P99 over all observations.
- **Point-weighted** error: for each 3D point \(j\), \(\bar e_j=\tfrac1{|T_j|}\sum_{i\in T_j}e_{ij}\) (\(T_j\)= track); "mean point error" \(=\overline{\bar e_j}\) over points (equals COLMAP's reported mean reprojection error).
- **Common-image error:** observation-weighted mean restricted to the 20 images registered by all three branches (controls coverage, not feature identity).
- High-error points: points above the branch-specific P95.

### 4.3 Tracks
Track length \(=|T_j|\) (observations per point); mean track length \(=\)observations/points. **Distinct views** \(=\) number of distinct images in a track; a **repeated-image track** has distinct views \(<\) length (a point observed more than once in one image). Bidirectional track consistency (image→point and point→image) was verified.

### 4.4 Sparse-point geometry (`run_level12_sparse_geometry.py`)
- **Normalised coordinates:** \(x'=(x-x_{ref})/s\) with \(x_{ref}\) the median point and \(s\) the **median camera distance** to that reference (`camera_summary`); the "normalised nearest-neighbour distance" is the distance to the nearest other point in these units (via `cKDTree`).
- **Ring support:** the number of distinct rings observing a point (single-, two-, three-ring; **cross-ring** \(=\) ≥2 rings).
- **Effective triangulation angle** for a pair of cameras \(p,q\) viewing point \(X\) with unit rays \(r_p,r_q\) (camera centre − point): \(\theta_{pq}=\arccos|r_p\!\cdot r_q|\in[0^\circ,90^\circ]\) (i.e. \(\min(\theta,180^\circ-\theta)\): parallel and antiparallel rays are both weak). **Best** angle \(=\max_{p<q}\theta_{pq}\); **typical** angle \(=\mathrm{median}_{p<q}\theta_{pq}\) over unique cameras.
- **Spatial spread:** eigenvalues of the covariance of normalised points (PCA variance ratios) and 5–95 percentile extents along principal axes.
- **Flags:** Tukey's fences \([Q_1-1.5\,\mathrm{IQR},\,Q_3+1.5\,\mathrm{IQR}]\) per branch on normalised NN distance (upper), normalised radius (upper) and best triangulation angle (lower); a separate radius-outlier flag. These are **exploratory, branch-relative** statistics, not error labels.

### 4.5 Camera metrics (`run_level12_camera_quality.py`)
- Normalised focal \(f/\max(w,h)\); radial coefficient \(k\); camera centre \(C=-R^\top t\).
- **Viewing angle:** angle between the optical axis and the direction from the camera to the reference (median-point) location; **relative camera distance** \(=\|C-x_{ref}\|/\mathrm{median}\); nearest-viewpoint angle between unit radial directions.
- **Radial monotonicity:** for \(r_d=r(1+kr^2)\), check \(1+kr_{max}^2>0\) and \(1+3kr_{max}^2>0\) over the maximum observed ray radius; flag if violated (0 in every branch).
- **IQR flags** on camera metrics (including \(k\)) with Tukey fences — the "17 radial distortion flags" are Tukey outliers of the radial coefficient, **not** monotonicity failures.

## 5. Actual implementation workflow
12.1 input verification (PyCOLMAP compatibility, 15 binary fingerprints, counts) → 12.2 statistical extraction (registration/ring coverage, intrinsics, poses, points, observations; track consistency) → 12.3 reprojection assessment → 12.4 camera assessment → 12.5 sparse geometry assessment → 12.6 comparison (all branches; hybrid vs learned; readiness) → 12.7 independent audit (6 summaries, 75 artifacts, 10 plots decoded, 15 binaries, 400 direct PyCOLMAP projection samples).

## 6. Scripts and modules
| File | Responsibility |
|---|---|
| `scripts/verify_level12_inputs.py` | 12.1 gate |
| `scripts/run_level12_extraction.py` | 12.2 extraction |
| `scripts/run_level12_reprojection.py` | 12.3 independent reprojection |
| `scripts/run_level12_camera_quality.py` | 12.4 camera diagnostics |
| `scripts/run_level12_sparse_geometry.py` | 12.5 sparse geometry |
| `scripts/run_level12_comparison.py` | 12.6 comparison/readiness (no composite score) |
| `scripts/verify_level12_checkpoint.py` | 12.7 audit |

## 7. Parameters and documented rationale
| Parameter | Value | Rationale |
|---|---|---|
| Outlier rule (points/cameras) | Tukey 1.5×IQR per branch | "exploratory diagnostic flags"; branch-relative |
| High-error points | above the branch P95 | exploratory |
| Reference point / scale | median sparse point / median camera distance | "robust reference point, not a measured object centre" |
| Effective angle | \(\min(\theta,180^\circ-\theta)\) | treat parallel/antiparallel rays as weak |
| Composite quality score | none | "avoided an arbitrary composite quality score" |
No threshold is calibrated against ground truth; flag counts are not comparable across branches with very different sizes.

## 8. Experimental results [R] (`sparse-quality-comparison-20261219-102717-472990`: `comparison.csv`, `hybrid_vs_learned.csv`)
| Metric | SIFT | Learned | Hybrid |
|---|---:|---:|---:|
| Registered images (bottom / mid / top) | 20 (0 / 12 / 8) | 96 (35 / 33 / 28) | 96 (35 / 33 / 28) |
| Sparse points / observations | 1,410 / 5,040 | 42,866 / 220,093 | 43,459 / 216,420 |
| Mean track length / mean distinct views | 3.574 / 3.572 | 5.134 / 5.050 | 4.980 / 4.907 |
| Repeated-image tracks (count, %) | 3 (0.21) | 2,692 (6.28) | 2,413 (5.55) |
| Mean point error (px) | 0.6344 | 1.3397 | 1.3183 |
| Observation error mean / median / RMSE (px) | 0.6749 / 0.5339 / 0.8679 | 1.5594 / 1.4421 / 1.7965 | 1.5360 / 1.4152 / 1.7756 |
| Observation error P95 / P99 (px) | 1.745 / 2.643 | 3.195 / 3.643 | 3.182 / 3.630 |
| **Common-image (20) mean error (px)** | **0.6749** | **1.6438** | **1.5724** |
| Median best / typical triangulation angle (°) | 16.77 / 12.80 | 42.28 / 27.72 | 41.69 / 27.89 |
| Median normalised NN distance | 0.004052 | 0.003121 | 0.003085 |
| Single- / two- / three-ring points | 133 / 1,277 / 0 | 15,061 / 18,671 / 9,134 | 14,346 / 20,170 / 8,943 |
| Cross-ring points (share) | 1,277 (90.6 %) | 27,805 (64.9 %) | 29,113 (67.0 %) |
| Geometry diagnostic flags (share of points) | 165 (11.7 %) | 2,010 (4.69 %) | 2,023 (4.65 %) |
| Radius-outlier flags | 76 | 120 | 244 |
| Camera-metric radial flags | 0 | 17 | 17 (16 shared with learned) |
| Median normalised focal / median radial \(k\) | 0.830 / −0.0521 | 1.083 / −0.0235 | 1.081 / −0.0214 |
| Median viewing angle (°) | 17.11 | 5.20 | 5.70 |
| Invalid projections / non-positive depths / non-monotonic radial | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
Readiness labels (`readiness.json`): SIFT `INCOMPLETE_RECONSTRUCTION`; learned and hybrid `CONDITIONAL_DENSE_PILOT_CANDIDATE`; `prototype_priority: hybrid`, `comparison_baseline: learned`.

### Hybrid vs learned (`hybrid_vs_learned.csv`; change \(=(\mathrm{hybrid}-\mathrm{learned})/\mathrm{learned}\)) [R]
| Metric | Learned | Hybrid | Change | Favours |
|---|---:|---:|---:|---|
| Sparse points | 42,866 | 43,459 | +1.38 % | hybrid (more) |
| Observations | 220,093 | 216,420 | −1.67 % | learned |
| Point mean error (px) | 1.3397 | 1.3183 | −1.60 % | hybrid |
| Observation mean error (px) | 1.5594 | 1.5360 | −1.50 % | hybrid |
| Common-image mean error (px) | 1.6438 | 1.5724 | −4.34 % | hybrid |
| Mean distinct-view support | 5.050 | 4.907 | −2.84 % | learned |
| Median best triangulation angle (°) | 42.28 | 41.69 | −1.41 % | learned |
| Median typical triangulation angle (°) | 27.72 | 27.89 | +0.58 % | hybrid |
| Cross-ring points | 27,805 | 29,113 | +4.70 % | hybrid |
| Three-ring points | 9,134 | 8,943 | −2.09 % | learned |
| Median normalised NN distance | 0.003121 | 0.003085 | −1.15 % | (denser) |
| Flagged points | 2,010 | 2,023 | +0.65 % | learned |
| Radius-outlier flags | 120 | 244 | +103.3 % | learned |
Audit: 6 summaries, 75 artifacts, 10 plots decoded, 15 binaries, 212 camera records, 87,735 points, 441,553 observations (aggregates over three separate models), 400 direct projection samples with maximum discrepancy 6.845e-13 px; originals unchanged; 0 points removed.

### Camera focal lengths by ring (calculated from `…/camera_quality.csv`, `normalized_focal_length` = \(f/\max(w,h)\)) [C]
| Ring | SIFT (median; n) | Learned (min / median / max) | Hybrid (min / median / max) |
|---|---|---|---|
| bottom | no cameras | 1.064 / 1.368 / 1.617 | 1.061 / 1.376 / 1.611 |
| mid | 0.826 (12) | 0.772 / 0.814 / 0.894 | 0.764 / 0.809 / 0.884 |
| top | 1.491 (8) | 0.784 / 1.582 / 1.820 | 0.822 / 1.566 / 1.838 |
The initial prior was 1.2 for every camera (Level 10).

## 9. Significant observations and research findings
1. **[V]** Coverage dominates the comparison: SIFT registers 20/96 images (no bottom ring), so its error, track and flag statistics are not comparable; even on the 20 common images, SIFT's mean observation error (0.675 px) is less than half of learned's (1.644) and hybrid's (1.572), so lower error here reflects an easier, self-selected image subset and/or tighter but sparser features, **not** better overall reconstruction (cause not tested).
2. **[O]** Hybrid vs learned: six metrics favour hybrid, six favour learned (one, nearest-neighbour density, is neutral); all differences are within ±5 % except the radius-outlier flags (+103 %). The most relevant signed differences: error −1.5 to −4.3 %, distinct-view support −2.8 %, observations −1.7 %. **[I]** With one run per branch, no replicate variance, a different initial pair for hybrid (Level 11), and provisional intrinsics, these differences cannot be attributed to the selector.
3. **[V]** **Hybrid superiority is not established** (documented: "General hybrid superiority: NOT_ESTABLISHED"). The documented prototype priority ("hybrid") follows the project's research aim and the modest favourable differences; no quantitative decision rule is recorded, and learned retains stronger distinct-view support. Learned is kept as the principal comparison baseline.
4. **[O]** Reprojection-error distributions (viewed in `error_histograms.png`): SIFT peaks near 0.2–0.3 px; learned and hybrid are broad (mode near 1 px, tail to >3.5 px) and almost overlap each other.
5. **[O]** Triangulation geometry differs strongly: SIFT's median best effective angle is 16.8° vs 41.7° (hybrid) and 42.3° (learned); the SIFT model's points are seen from near-neighbouring viewpoints within mid/top rings only (also visible in the camera plot).
6. **[O]** Repeated-image tracks are 6.3 % (learned) and 5.6 % (hybrid), 0.2 % (SIFT): a point observed twice in the same image, which suggests duplicate or merged features; hybrid's fewer repeated-image tracks may reflect SIFT/SuperPoint features in separate tracks (**not tested**).
7. **[O/I] Unexpected finding — per-ring focal lengths.** Because each image has its own camera, the final focal lengths are free parameters. Across **independent** reconstructions the pattern is reproduced: mid-ring cameras are tightly clustered near \(f/\max(w,h)\approx0.81\) (range 0.76–0.89), bottom-ring near 1.37 and top-ring near 1.5–1.6 with wide spread (0.78–1.84), all different from the 1.2 prior. [I] Possible explanations: different zoom/distance or cropping per ring (top images have different sizes/aspect), or focal–distance compensation in an unconstrained model; this was **not tested**, and no ground-truth calibration exists. The result shows intrinsics cannot be assumed constant and that provisional intrinsics may influence all later geometry.
8. **[O]** The 17 radial flags in both learned and hybrid (16 shared) are IQR outliers of the radial coefficient; no camera violates radial monotonicity.
9. **Trade-offs:** hybrid has more points and cross-ring points but fewer observations and distinct views; learned has longer tracks and better multi-view support; SIFT has the lowest error but incomplete coverage. Point count, registration, error and geometric coverage point in different directions, so no single scalar summarises the models.
10. **Limits of internal-consistency metrics:** reprojection error is computed with the same provisional intrinsics the optimiser used; a perfectly consistent model can still be inaccurate (e.g. scale/focal–depth ambiguity, systematic distortion). Lower error is not proof of better absolute accuracy or surface completeness.

## 10. Output artifacts and downstream dependencies
| Artifact | Location | Used by |
|---|---|---|
| Tables | `runs/sparse-quality-comparison-…/{comparison.csv, hybrid_vs_learned.csv, readiness.json, radial_flag_overlap.json}`; per-branch `camera_quality.csv`, `flagged_cameras.csv`, `flagged_points.csv`, `track_histogram.csv`, `observation_errors.csv`, `image_errors.csv`, `common_image_comparison.csv` | analysis, Level 13 decision |
| Plots (10 PNG) | `sparse-quality-{camera,geometry,reprojection}-…/` | documentation |
| Audit | `runs/sparse-quality-audit-20261219-102922-654474/summary.json` (SHA-256 `ccec1052…d523a`) | Level 13 pins |
| Decision | prototype priority hybrid; learned baseline; SIFT incomplete | Levels 13–14 |

## 11. Verification and checkpoint status
Technical PASS: 6/6 checkpoint summaries, 75/75 artifacts, 10/10 plots decoded, 15/15 original binaries, 400 direct projection samples (max 6.845e-13 px), original models unchanged, no points removed; seven stage summaries are SHA-256-pinned in `docs/LEVEL_12_RUN.md` and match the files on disk. Readiness: dense reconstruction NOT_RUN; absolute accuracy, scale and surface completeness NOT_ESTABLISHED.
Note: plots were decoded, not interpreted, by the audit.

## 12. Challenges and limitations
1. **No ground truth, scale or calibration;** all metrics are internal.
2. **Provisional intrinsics and possible crops** (and the ring-dependent focal pattern) affect every reprojection and triangulation metric.
3. **Single object, one execution per branch;** differences between hybrid and learned are small and unreplicated.
4. **Branch-relative flags:** Tukey fences are computed per branch, so flag counts depend on each branch's own distribution and size (SIFT: 20 cameras, 1,410 points).
5. **Common-image comparison controls coverage, not feature identity** or point sets.
6. **Repeated-image tracks** in all branches indicate duplicated features; not removed.
7. **Mask approval pending**, residual background features may be in the models.
8. **Only model 0** (`sparse/0`) was assessed; no multi-component analysis of the SIFT run.
9. The readiness labels are descriptive, not accuracy certificates.
10. The ring-dependent focal pattern and the −/+ signs of differences have not been investigated further.

## 13. Viva questions
1. **Why assess sparse models beyond point count?** Counts hide coverage and quality: SIFT has the lowest error but only 20 registered images; reliable comparison needs registration by ring, error distributions, tracks, triangulation angles and a common-image control.
2. **Define the reprojection error you computed.** For each observation, the Euclidean distance between the observed keypoint and the point projected with the camera's pose and SIMPLE_RADIAL intrinsics; reported observation-weighted (mean/median/RMSE/P95/P99) and point-weighted (mean of per-point means).
3. **Why recompute reprojection independently of COLMAP?** To audit the model (400 direct PyCOLMAP projections agree to 7e-13 px) and to obtain distributions and per-image statistics.
4. **What is the effective triangulation angle?** \(\arccos|r_p\cdot r_q|\) between the rays from two cameras to a point; the best angle (max over pairs) and the median angle indicate depth conditioning; medians 16.8° (SIFT) vs 42° (learned/hybrid).
5. **What is a repeated-image track and why does it matter?** A point whose track contains more than one observation from the same image, i.e. duplicate or merged features; it occurs in 6.3 % (learned) and 5.6 % (hybrid) of tracks.
6. **How do hybrid and learned compare?** Hybrid: +1.38 % points, −1.5 to −4.3 % error, +4.7 % cross-ring points; learned: more observations, +2.8 % distinct-view support, fewer outlier flags; mixed, single-run, not conclusive.
7. **Is hybrid superiority established?** No; the documentation states so explicitly. Hybrid was chosen as the prototype for the project's research aim, with learned as comparison baseline and mixed evidence.
8. **Does a lower reprojection error prove higher accuracy?** No; SIFT has the lowest error on a self-selected subset, and any error is computed under provisional intrinsics that can absorb inconsistencies.
9. **What do the 17 radial flags mean?** Tukey outliers of the radial coefficient among cameras in learned and hybrid (16 shared); there are no monotonicity violations.
10. **What did you notice about focal lengths?** Mid-ring cameras cluster near \(f/\max(w,h)\approx0.81\), bottom near 1.37 and top near 1.5–1.6, consistently across branches and far from the 1.2 prior, suggesting ring-specific zoom/crop or compensation effects — untested.
11. **Why was nothing removed?** The module is read-only so that downstream results keep the original models; flags are exploratory and not error labels.
12. **What would make the comparison conclusive?** Reference geometry/scale, calibrated intrinsics, repeated reconstructions and statistics, and evaluation on additional objects.

## 14. Evidence references
`scripts/{verify_level12_inputs,run_level12_extraction,run_level12_reprojection,run_level12_camera_quality,run_level12_sparse_geometry,run_level12_comparison,verify_level12_checkpoint}.py` (formula blocks read); `docs/LEVEL_12.md`, `LEVEL_12_RUN.md`, `LEVEL_12_HANDOFF.md`, `STATUS.md` (Level 12 Checkpoint); `runs/sparse-quality-{inputs-20261219-101219-364760, extraction-20261219-101520-931107, reprojection-20261219-101758-875929, camera-20261219-102144-840472, geometry-20261219-102426-574539, comparison-20261219-102717-472990, audit-20261219-102922-654474}` (`comparison.csv`, `hybrid_vs_learned.csv`, `readiness.json`, `camera_quality.csv` read; plots `error_histograms.png`, `camera_geometry.png` viewed); `defense/03_EXPERIMENT_RESULTS.md`, `defense/04_RESEARCH_FINDINGS.md` §7, `defense/05_LIMITATIONS.md` §6.
