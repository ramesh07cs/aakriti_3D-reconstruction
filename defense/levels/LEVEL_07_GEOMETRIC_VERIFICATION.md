# Level 7 — RANSAC Geometric Verification

Status: **IMPLEMENTED — technical execution PASS; independent archive audit PASS.** Pair acceptance NOT_ASSESSED; camera poses NOT_RUN; reconstruction accuracy NOT_ESTABLISHED.
Evidence tags: **[R]** read from run files in this task, **[D]** from `docs/`/`STATUS.md`, **[C]** calculated here, **[I]** interpretation, **n/a** not recorded.
The robust estimator is OpenCV's (third-party). Project-specific work: de-duplication, rank/degeneracy checks, the "common" Sampson residual and inlier definition, homography diagnostics, spatial-coverage statistics and archives.

## 1. Objective and role in the pipeline
Independently test, for every candidate pair and each branch, whether the raw correspondences from Level 6 are consistent with a single epipolar geometry, and record the model, per-correspondence residuals and inlier masks. This separates correspondences that support a geometric model from those that do not. Output feeds Level 8 (pair-quality features) and, via Level 9, the hybrid selector. **No pair is accepted or rejected here.**

## 2. Input data and preceding dependencies
| Input | Detail |
|---|---|
| Raw matches | `runs/matching-full-20261218-181657-630627/{sift,lightglue}` (934 archives each; manifest SHA-256 pinned in the runner: SIFT `17213bb6…fee4`, LightGlue `c27d893d…5ae1`) |
| Pilot subset | 12 matching-pilot pairs + BOTTOM-030/MID-019 = 13 pairs |
| Images | working PNGs (coordinates are working-image pixels; used only for overlays and coverage grids) |
| Input audit | `runs/geometry-inputs-20261218-185154-987453` (synthetic math test, estimator API smoke tests) |
| Calibration | **none** (no EXIF), so no essential matrix |

## 3. Algorithmic and mathematical foundations
### 3.1 Why verify
Descriptor matches contain outliers. Corresponding points of a rigid scene seen by two pinhole cameras satisfy the epipolar constraint, so a model of that constraint can be fitted robustly and used to reject inconsistent matches.

### 3.2 Models: what exists vs what the code estimates
| Model | Definition | Used? |
|---|---|---|
| **Fundamental matrix \(F\)** | \(x_b^\top F x_a=0\); 3×3, rank 2, 7 DOF; works with uncalibrated cameras | **Yes — the verification model** (`cv2.findFundamentalMat`) |
| Essential matrix \(E=K_b^\top F K_a\) | needs known intrinsics \(K\); 5 DOF | **No** — intrinsics are unavailable (`LEVEL_7.md`) |
| **Homography \(H\)** | \(x_b\sim Hx_a\); valid for planar scenes or pure rotation, where \(F\) is degenerate | **Diagnostic only** (`cv2.findHomography`, RANSAC, same threshold) to flag homography-dominated pairs; not used for inlier selection |
Camera poses were not estimated at this level.

### 3.3 RANSAC / USAC / MAGSAC
- **RANSAC:** repeatedly draw a minimal sample (7–8 correspondences for \(F\)), fit a model, count inliers (residual ≤ threshold), keep the best; iterations needed \(N=\log(1-p)/\log(1-w^s)\) for confidence \(p\), inlier ratio \(w\), sample size \(s\).
- **USAC** (universal framework) adds guided sampling, degeneracy checks, local optimisation and better termination; **MAGSAC/MAGSAC++** replaces a hard threshold by marginalising the score over a range of noise scales up to a maximum threshold. The project uses OpenCV's `cv2.USAC_MAGSAC` flag with the parameters below; internals were not modified.
- Parameters passed: threshold 2.0 px, confidence 0.999, `maxIters` 10,000; `cv2.setRNGSeed(42)` before each call; one CPU thread.

### 3.4 Geometric error formulation used in the code
The code computes the **first-order Sampson distance** (pixels) for **all** raw matches with the estimated \(F\) (normalised to Frobenius norm 1):
\[
d_S=\frac{|x_b^\top F x_a|}{\sqrt{(Fx_a)_1^2+(Fx_a)_2^2+(F^\top x_b)_1^2+(F^\top x_b)_2^2}},
\]
where \(x_a,x_b\) are homogeneous pixel coordinates. A correspondence is a **(common) inlier** if \(d_S\le t\) (\(t=2.0\) px). The OpenCV-returned mask is stored separately as the "native" mask; the stored/used inliers are the project's own Sampson-threshold mask, so a "native/common disagreement" count is recorded (0 SIFT, 5 LightGlue).

### 3.5 Counting conventions
- **Raw** = all matches from Level 6; **unique** = matches after coordinate de-duplication (below).
- raw inlier ratio = inliers/raw; **unique inlier ratio** = unique inliers/unique matches.

## 4. Implementation workflow (`scripts/run_level7_geometry.py`)
1. Verify the input audit and that the pinned match manifests/archives match their hashes.
2. **De-duplication:** sort matches by descending score; keep a match only if neither its source coordinate nor its target coordinate has already been used ("unique coordinates"). This yields the estimation set \(k\).
3. **Sufficiency/degeneracy gate:** require ≥ 8 unique matches **and** a non-collinear point set in both images (rank of the centred coordinates = 2); otherwise status `INSUFFICIENT`. (`FM_RANSAC` additionally needs ≥ 15.)
4. Fit \(F\) with the chosen method; normalise; take its SVD \(\sigma_1\ge\sigma_2\ge\sigma_3\) and accept only if \(\sigma_3/\sigma_2<10^{-6}\) and \(\sigma_2/\sigma_1>10^{-12}\) (numerical rank 2, not rank 1); otherwise `NO_MODEL` (or `F_ESTIMATION_ERROR` on an OpenCV exception).
5. Compute \(d_S\) for all raw matches; inliers: finite and \(\le t\). Store residuals, native and common masks.
6. Fit a homography (RANSAC, same threshold) as a diagnostic and store its inlier mask.
7. Compute 8×8 **grid coverage** of the inliers in each image (occupied cells/64, over the whole image, not foreground-normalised).
8. Save one NPZ per pair/branch/configuration (`matches, xy_a, xy_b, scores, F, H, estimation_indices, native_inlier_mask, inlier_mask, sampson_px, homography_mask`), plus `geometry_manifest.csv`; pilot mode also writes overlay JPGs (≤80 lines per class: green inliers, red outliers).
**Pilot → full:** the pilot (13 pairs × 2 branches × {FM_RANSAC, USAC_MAGSAC} × {1, 1.5, 2, 3 px} = 208 rows) selected the configuration; full mode requires an explicitly supplied method and threshold, then processed 934 pairs per branch.

## 5. Scripts and source modules
| File | Responsibility |
|---|---|
| `scripts/verify_level7_inputs.py` | Input and estimator-compatibility gate (synthetic math test; `--math-only` option) |
| `scripts/run_level7_geometry.py` | Estimation, Sampson residuals, inlier masks, homography diagnostic, archives (no `src/` module) |
| `scripts/verify_level7_checkpoint.py` | Independent audit: archive integrity, residual recomputation, SVD rank, native mask inside estimation set, graph diagnostics |
| `scripts/run_level7_geometry.pilot.py` | Untracked earlier variant (pilot runner hash differs from the full runner's) |

## 6. Parameters and documented rationale
| Parameter | Value | Rationale in the repository |
|---|---|---|
| Estimator | `USAC_MAGSAC` | "selected from the pilot"; the pilot compared it with `FM_RANSAC` (no detailed numeric selection rule documented) |
| Threshold | 2.0 working-image pixels | "compromise between correspondence support and geometric residuals"; "not a ground-truth-validated optimum" (`LEVEL_7.md`) |
| Confidence | 0.999 | not justified |
| Max iterations | 10,000 | not justified |
| Seed | 42 (`cv2.setRNGSeed`) | determinism |
| CPU threads | 1 | determinism (not stated) |
| Minimum for estimation | ≥ 8 unique + non-collinear | algorithmic minimum for the 8-point model; stated in code |
| SVD rank tolerances | \(10^{-6}\), \(10^{-12}\) | not justified |
| Exploratory graph cut-off | ≥ 15 unique inliers | "not a final acceptance rule" |
| OpenCV | 4.11.0 | environment |

### Pilot sweep (13 pairs; `runs/geometry-pilot-20261218-185645-073572/summary.json`, runner SHA `e1fffb20…`) [R]
| Branch | Method | t (px) | Estimated / 13 | Unique inliers | Median unique ratio | Median residual (px) |
|---|---|---:|---:|---:|---:|---:|
| SIFT | FM_RANSAC | 1.0 / 1.5 / 2.0 / 3.0 | 11 | 1,508 / 1,546 / 1,569 / 1,593 | 0.444 / 0.474 / 0.476 / 0.500 | ≈7.2e-13 (3.0: 1.2e-12) |
| SIFT | USAC_MAGSAC | 1.0 / 1.5 / 2.0 / 3.0 | 9 | 1,517 / 1,547 / 1,561 / 1,574 | 0.444 / 0.444 / 0.500 / 0.500 | 0.195 |
| LightGlue | FM_RANSAC | 1.0 / 1.5 / 2.0 / 3.0 | 12 | 5,042 / 6,304 / 7,264 / 8,235 | 0.442 / 0.556 / 0.613 / 0.692 | 0.329 / 0.577 / 0.754 / 0.995 |
| LightGlue | USAC_MAGSAC | 1.0 / 1.5 / 2.0 | 12 | 5,421 / 6,795 / 7,657 | 0.508 / 0.577 / 0.650 | 0.412 / 0.506 / 0.522 |
(LightGlue MAGSAC at 3.0 px is also in the summary; not quoted here.)
**[O]** Inlier support grows monotonically with the threshold; median residual also grows. SIFT FM_RANSAC reports median residuals of ~1e-12 px, which is not physically plausible for noisy matches — [I] it suggests exact fits to small inlier sets; this was not documented as the reason for choosing MAGSAC. The sweep is a **pilot-only** (13-pair) comparison, not a dataset-wide sensitivity study.

## 7. Experimental results — full run (`geometry-full-20261218-190218-811376`, audit `geometry-audit-20261218-192446-122909`) [R]/[D]
| Metric | SIFT | LightGlue |
|---|---:|---:|
| Pairs: ESTIMATED / NO_MODEL / INSUFFICIENT | 666 / 257 / 11 | 867 / 16 / 51 |
| Share of 934 pairs with a model [C] | 71.3 % | 92.8 % |
| Raw matches | 34,608 | 717,917 |
| Unique matches (after de-duplication) | 33,228 | 717,917 |
| Raw inliers / unique inliers | 20,041 / 19,030 | 499,644 / 499,644 |
| Inlier share of raw matches [C] | 57.9 % | 69.6 % |
| Median unique-inlier ratio (per pair) | 0.4286 | 0.6093 |
| Pooled unique-inlier median Sampson residual | 0.221443 px | 0.765415 px |
| Models with < 15 / ≥ 15 unique inliers | 496 / 170 | 85 / 782 |
| Homography models fitted (diagnostic) / dominant / errors | 923 / 0 / 0 | 883 / 0 / 0 |
| Native/common disagreements | 0 | 5 |
| Estimated pairs with median residual < 1e-6 px | 0 | 64 |
| Non-finite residual entries (from L8) | 4,783 | 689 |
| Processing time | 120.162 s | 293.238 s |
Model overlap: both 631; SIFT-only 35; LightGlue-only 236; neither 32; union 902. Exploratory ≥15-inlier graph: SIFT 170 edges, 6 components, largest 91, 5 isolated images; LightGlue 782 edges, 1 component, largest 96. BOTTOM-030/MID-019 has no valid model in either branch. The all-model graphs (without the 15-inlier cut-off) are connected for both branches.
Note: `geometry-full-…/summary.json` also records median-of-pair-medians residuals (0.00145 / 0.7758 px); this is a different statistic from the pooled medians above.

## 8. Observations and research findings
- **[O]** LightGlue is verified for 92.8 % of pairs vs 71.3 % for SIFT and yields 26× more unique inliers (499,644/19,030 [C] = 26.3).
- **[O]** SIFT's inliers are tighter (0.22 vs 0.77 px pooled median) but far fewer; the two statistics rank the branches in opposite directions, so neither alone indicates which correspondences are more reliable. [I] A larger inlier set drawn from many weaker matches naturally has a wider residual distribution; this was not tested.
- **[O]** SIFT models exist for 35 pairs that LightGlue could not fit, but SIFT adds no edges beyond LightGlue at the 15-inlier cut-off.
- **[O]** 64 LightGlue pairs have median residual below 1e-6 px — suspiciously perfect geometry (possible degenerate/near-duplicate configuration); they were kept and flagged in Level 8.
- **[O, one pair]** For MID-014/MID-013 (pilot, MAGSAC 2 px): SIFT 125 raw → 98 unique inliers (0.83 of unique); LightGlue 1,480 raw → 1,213 inliers (0.82). In the viewed overlay (SIFT) the steeply crossing lines are the red outliers.
- **[V]** Homography dominance flags are 0 in both branches (as tested), so no pair was flagged as plane/rotation-dominated.
- **Why rejecting false correspondences matters:** matches that violate the epipolar geometry would corrupt triangulation and bundle adjustment in Level 11. But **geometric consistency is necessary, not sufficient**: matches along the epipolar line, repeated structure or static-background matches can be consistent yet wrong, and a valid \(F\) does not imply sufficient parallax.

## 9. Output artifacts and downstream dependencies
| Artifact | Location | Used by |
|---|---|---|
| Geometry archives (934 per branch) | `runs/geometry-full-…/{sift,lightglue}/USAC_MAGSAC-2/…npz` layout as in manifest; files named by `pair_id` | L8 (residuals, masks), L9 (selected correspondences), L10 |
| `geometry_manifest.csv` | 1,868 rows: status, raw/unique/inlier counts and ratios, residual stats (median, mean, RMSE, p95), homography counts, `rank_ratio`, grid coverage, hashes | L8, L9 |
| Pilot overlays | `runs/geometry-pilot-…/{sift,lightglue}/{FM_RANSAC,USAC_MAGSAC}-{1,1.5,2,3}/*.jpg` (208) | review only; none for the full run |
| Diagnostics | `geometry-inputs-…/pair_input_diagnostics.csv` (1,869 lines) | audit |

## 10. Verification and checkpoint status
- Input audit PASS; full run PASS; independent audit PASS (`docs/LEVEL_7_RUN.md`): 1,868 geometry and 1,868 matching archives audited (archive immutability, recomputed residuals, SVD rank, native mask inside the estimation set, graph diagnostics).
- Provenance: runner SHA-256 `cc602a57…1da`, manifest `72d1b876…19f9`, verifier `65795ef6…4220f`.
- **Recorded conflicts:** the pilot runner hash (`e1fffb20…`) differs from the full runner (`cc602a57…`); no pilot-vs-full geometry comparison exists; `LEVEL_7.md` itself lists "complete pilot/full reproducibility" as pending.
- Pair acceptance: NOT_ASSESSED. Camera pose verification: NOT_RUN. Mask review/overlay approval: PENDING.

## 11. Challenges and limitations
1. **Threshold sensitivity:** 2.0 px was chosen from a 13-pair pilot with no ground truth; inlier counts change substantially with the threshold (e.g. LightGlue MAGSAC 5,421 → 7,657 unique inliers from 1 to 2 px in the pilot).
2. **Degeneracy:** non-collinearity and SVD-rank gates are implemented, but planar/rotation-only configurations were only checked through a diagnostic homography; 64 near-zero-residual pairs are unexplained.
3. **Weak spatial distribution:** inliers may cluster; coverage statistics were computed (Level 8) but not used as acceptance criteria here.
4. **Dependence on geometry/overlap:** short baselines give ill-conditioned \(F\); not analysed.
5. **Inlier counts and ratios are not reliability measures:** no ground truth; consistent-but-wrong matches are possible; ratios depend on how many raw matches were proposed.
6. Two residual statistics (pooled vs median-of-medians) coexist; use the pooled one when quoting.
7. No camera calibration → fundamental (not essential) geometry only; no poses.
8. Overlays exist only for the pilot; mask approval pending (features were mask-filtered upstream).

## 12. Viva questions
1. **Why verify geometrically after matching?** Descriptor matches contain false positives; a rigid scene seen by two cameras satisfies the epipolar constraint, so matches that violate it can be removed before reconstruction.
2. **State the epipolar constraint.** \(x_b^\top F x_a = 0\), where \(F\) is a rank-2 3×3 fundamental matrix mapping a point in image A to its epipolar line in image B.
3. **Why a fundamental, not an essential, matrix?** Camera intrinsics are unknown (no EXIF); \(E=K_b^\top F K_a\) requires \(K\).
4. **Was a homography used?** Only as a diagnostic: pairs whose inliers are explained by a homography (planar/rotation-only) would make \(F\) degenerate. Zero pairs were flagged.
5. **How does RANSAC work, and how does MAGSAC differ?** RANSAC samples minimal sets, fits a model and counts inliers under a hard threshold; MAGSAC/MAGSAC++ marginalises over a range of noise scales up to a maximum threshold instead of fixing one scale. The project uses OpenCV's `USAC_MAGSAC` as implemented.
6. **What error is thresholded?** The Sampson distance (first-order geometric error), in working-image pixels, at 2.0 px; inliers are all matches with \(d_S\le2\), computed by the project from the estimated \(F\).
7. **Why 2.0 px?** Documented as a compromise between support and residuals from a 13-pair pilot; it is not validated against ground truth, and no dataset-wide sensitivity analysis was run.
8. **What does the inlier count tell you, and what not?** It measures agreement with one epipolar model; it cannot detect consistent-but-wrong matches or guarantee enough parallax, and it depends on the raw match count.
9. **Compare classical and learned verification results.** LightGlue: 867 models and 499,644 unique inliers vs SIFT 666 and 19,030; SIFT residuals are tighter (0.22 vs 0.77 px). LightGlue yields a connected graph at ≥15 inliers; SIFT leaves 5 images isolated. These support "learned gives more geometric support", not accuracy or hybrid superiority.
10. **What are the failure cases?** `INSUFFICIENT` (<8 unique or collinear), `NO_MODEL` (OpenCV failed or rank test failed; 257 SIFT, 16 LightGlue), near-zero residual pairs (64), and BOTTOM-030/MID-019 failing in both branches.

## 13. Evidence references
`scripts/run_level7_geometry.py`, `verify_level7_inputs.py`, `verify_level7_checkpoint.py`; `docs/LEVEL_7.md`, `docs/LEVEL_7_RUN.md`, `STATUS.md` (Level 7 Checkpoint); `runs/geometry-{inputs-20261218-185154-987453, pilot-20261218-185645-073572, full-20261218-190218-811376, audit-20261218-192446-122909}` (pilot `summary.json` and `geometry_manifest.csv` read for the sweep and pair `ade17d46…`); `defense/PROJECT_AUDIT.md`; `defense/06_FIGURE_CATALOG.md` (F-07).
