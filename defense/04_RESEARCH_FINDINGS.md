# 04 — Research Findings (Buddha-S01, Levels 0–16)

Scope: interpretation of the executed Buddha-S01 experiments. Numbers are cited, not re-tabulated; full tables are in `defense/03_EXPERIMENT_RESULTS.md` (cited as **03 §x**). A comprehensive limitations discussion is reserved for `05_LIMITATIONS.md`.
Evidence base: `defense/PROJECT_AUDIT.md`, `03_EXPERIMENT_RESULTS.md`, `STATUS.md`, `docs/LEVEL_*_RUN.md`, and a few original run files opened for verification (`selector-full-20261218-210013-306417/decisions.csv`, `graph_metrics.csv`; `sparse-quality-comparison-20261219-102717-472990/*.csv`; `mesh-optimization-…`, `mesh-topology-repair-…`, `mesh-component-repair-…`, `mesh-selection-…` summaries). Nothing was executed or modified.

## 0. Reading conventions

| Label | Meaning |
|---|---|
| **Observation (O)** | Directly recorded in a run file or checkpoint doc |
| **Calculation (C)** | Derived by me from recorded values; formula given |
| **Interpretation (I)** | Reasoned reading of observations; not experimentally tested |
| **Hypothesis (H)** | Plausible explanation or open question; no evidence yet |
| **Verified conclusion (V)** | Follows from recorded data without further assumption |

**Standing caveats (apply to every finding):** one object (Buddha statue), one capture session, one run per configuration, no ground truth, no metric scale, no repeat runs, mask approval pending, provisional intrinsics. "Technical PASS" never implies visual approval or geometric accuracy.

## 1. Executive research summary

| # | Finding | Type | Strength |
|---|---|---|---|
| 1 | On this dataset, learned correspondences (SuperPoint–LightGlue) produced far more geometrically consistent matches than SIFT (≈26× more unique RANSAC inliers) and yielded a complete 96/96 reconstruction; SIFT alone yielded 20/96 and no bottom-ring images. | V (for this object/capture) | Strong |
| 2 | Raw match count was a poor indicator of usable geometry for SIFT (27.5 % of pairs had no valid model) and a better but imperfect one for LightGlue (1.7 % no model). | V | Strong |
| 3 | The rule-based selector chose LEARNED for 750, SIFT for 29 and REJECT for 155 of 934 pairs; **the hybrid graph is identical in size and topology to the learned graph** (779 edges, 1 component), because SIFT never rescued a pair that learned rejected. | V | Strong |
| 4 | In the 29 pairs where the selector chose SIFT, SIFT had 8,128 unique inliers against 52,774 for LightGlue; this accounts exactly for the 44,646-inlier gap between learned (498,659) and hybrid (454,013). | C (checked, see §6) | Strong |
| 5 | Downstream, hybrid and learned sparse models differ marginally and with mixed sign (e.g. +1.38 % points, −1.60 % point error, −2.84 % distinct-view support, +103 % radius-outlier flags). **Hybrid superiority is not established.** | V | Strong |
| 6 | The Level 16 trimming/repair chain reduced "unsupported surface" from 11.89 % to 0.018 % and removed all non-manifold edges while leaving cloud-to-mesh error unchanged — but the support criterion and the evaluation metric share the same reference (the input cloud), so part of the improvement is by construction. | I (supported by numbers) | Moderate |
| 7 | The selected mesh (M6A) fails the original 90 % total-area gate (≈87.66 %, C) and is not watertight/orientable/vertex-manifold; selection rests on a documented exception. | V | Strong |
| 8 | Every downstream quality statement is conditional on provisional masks, unknown calibration and single-object evidence; no absolute accuracy, scale or completeness was established. | V | Strong |

## 2. Input data and segmentation findings

### 2.1 Capture conditions and image quality
- **O:** 96 handheld images (35/33/28), manual rotation, uneven steps; EXIF camera model, focal length and capture time absent on all 96 (`data/reports/metadata-…`). Source sizes are heterogeneous: 68 images 9000×12000 (bottom + mid), 28 top images of varying size (03 §1.2).
- **O:** Image quality varies by ring. For the bottom ring, Laplacian-variance median is 83.18 vs 98.26 globally; median mean intensity 89.0 vs 102.2; median RMS contrast 47.5 vs 58.0 (`quality-20261218-103946-358191/quality_summary.json`). Mid and top ring statistics were not extracted for this document.
- **O:** Global sharpness spans 40.89–291.30 (7.1× range); a cut-off of 100 would drop 49/96 views (`docs/LEVEL_1.md`); none were removed.
- **I:** Ring-level quality differences (darker, lower-contrast, softer bottom views) co-occur with the bottom ring being the hardest to match (§4.3, §7). The causal link was not tested.

### 2.2 Cropping, calibration and viewpoint coverage
- **O:** Eleven distinct image sizes were observed at database creation (`verify_level10_inputs` output; `docs/LEVEL_10.md`); possible crops remain unresolved.
- **O:** With no calibration, every camera received a provisional SIMPLE_RADIAL model with f = 1.2·max(w,h) (L10), and focal length was refined by the mapper (L11).
- **O:** Learned/hybrid radial coefficients are small (median −0.0235 / −0.0214) with 17 radial flags in each and 16 shared (L12).
- **H:** Per-image differing sizes and possible crops mean a single focal prior may fit some images poorly; the 17 shared radial flags may reflect that, but no calibration reference exists to test it.
- **O:** Viewpoints were assigned to three rings by capture account, not measured elevation; L13 later estimates the ring axis from camera centroids and records the physical vertical axis as NOT_ESTABLISHED.
- **O:** Dense pilot reference views "mainly covered the rear of the statue" (`docs/LEVEL_14_RUN.md`), showing that pilot selection by overlap/baseline is not viewpoint-balanced.

### 2.3 Segmentation pilots and masking challenges
| Observation | Source |
|---|---|
| Box-only SAM agreed with U²-Net (IoU ≈0.99) on 7 of 12 pilot views but diverged (IoU ≈0–0.002) on 5 (MID-018, MID-022, TOP-001, TOP-008, TOP-028) | `segmentation-rembg-u2net-…/results.csv`, `docs/LEVEL_2.md` |
| Several box-only SAM masks "retained backdrop or excluded parts of Buddha" | `docs/LEVEL_2.md` |
| GrabCut depended on hand-drawn boxes; the first box set was replaced by a corrected set | two GrabCut runs |
| SAM + adaptive points was executed and showed prompt disagreement (1 of 12) and highly fragmented masks for some views (e.g. BOTTOM-015: 395 components) | `segmentation-sam-points-…/run.json`; docs list it as "prepared only" (inconsistency) |
| U²-Net chosen by qualitative review; full run flagged 46/96 masks (38 border contact, 12 multiple components, 3 coverage outliers) | `masking-full-u2net-…/summary.json` |
| Contact-sheet review judged head ornament, torso, hands and pedestal "largely retained"; red overlay on a red backdrop made subtle leakage hard to see | `docs/LEVEL_2.md` |

- **I:** The pilot disagreements suggest that automatic masking of a red-backdrop scene is sensitive to prompt/method; the red backdrop is explicitly noted as hampering overlay review. Why U²-Net succeeded where box-SAM failed was not investigated.
- **V:** Mask agreement and 12/12 pixel-identical repeats demonstrate reproducibility, **not** accuracy; no ground-truth masks exist.
- **I:** Border contact (38) is expected for close, large-format framing; multiple components (12) may include true sub-regions or leakage — undetermined.

### 2.4 Implications of foreground/background contamination
- **O:** Masks enter pair similarity (L3), feature filtering (L4/L5), pair-quality features (L8) and selector gates (foreground occupancy ≥ 0.10, L9). They were **not** applied during dense fusion (L14), and residual background points, isolated points and contamination near the base/pedestal are recorded in L14, L15 and L16 docs.
- **I:** Mask errors can bias three different stages (pairing, correspondence filtering, selection) in opposite directions; 4 LightGlue pairs carry a native/common mask disagreement warning. No experiment varied the mask to measure sensitivity.
- **H:** Tighter or approved masks might reduce the dense background points; not tested.

## 3. Candidate pairing findings

| Observation | Value | Source |
|---|---|---|
| Exhaustive vs candidate pairs | 4,560 → 934 (−79.52 %, C = 1 − 934/4,560) | L3 summary |
| Pair sources | sequential 270, adjacent-ring retrieval 504, non-adjacent retrieval 142, loop closure 18 | L3 |
| Candidate graph | connected, no bridges/articulation points, degree 15–29 | `candidate-graph-…` |
| Cross-ring edges | 646 of 934 (69.2 %, C) | L3 |
| Recovery pairs preserved, never matched | 3,626 | L3 |

- **V:** The reduction preserves a connected, bridge-free graph; the *candidate* graph connectivity does not imply geometric connectivity (see §6).
- **O/C:** Candidates fared differently after verification. Reject rate by ring pair (rejects / candidates from L9 `ring_strategy_counts.json` and L3): bottom-top 54/142 = 38.0 %; bottom-mid 67/278 = 24.1 %; mid-top 23/226 = 10.2 %; bottom-bottom 6/105 = 5.7 %; top-top 4/84 = 4.8 %; mid-mid 1/99 = 1.0 %. 127 of 155 rejects (81.9 %, C) involve the bottom ring.
- **I:** Retrieval-based cross-ring pairs (appearance similarity, provisional weights) were the least reliable, especially those spanning bottom ↔ other rings. The role of recovery pairs could not be assessed because none were matched; whether they would add useful edges or only noise is unknown.
- **O:** No experiment varied window size, top-k or similarity weights; parameters are recorded as provisional.
- **Trade-off (I):** The 79.5 % reduction saved matching/geometry compute (L6 total ≈152 s, L7 ≈413 s for 934 pairs), but computation avoided on the other 3,626 pairs, and any correspondences lost, were not measured.

## 4. Feature extraction and matching findings

### 4.1 SIFT vs SuperPoint
- **O:** Retained keypoints are similar (371,946 vs 339,043; ratio 0.9115, C) because both are capped at 4,096 per image; SIFT hit the cap in the median image (median 4,096) whereas SuperPoint's median is 3,567.5 (min 2,338 vs SIFT 2,034).
- **O:** Median 8×8 foreground-grid coverage 94.8 % (SIFT) vs 100 % (SuperPoint).
- **O:** SuperPoint extraction was 4.40× faster (GPU vs CPU, C = 66.869/15.1914) — not a controlled benchmark.
- **V:** Boundary-risk shares (8.18 % vs 16.33 %) are not comparable (different definitions); no conclusion about relative boundary behavior is drawn.
- **I:** Both detectors yielded ample features everywhere (0 weak/zero images), so downstream differences arise at matching/verification rather than detection count.

### 4.2 Classical vs learned matching
- **O:** LightGlue produced 717,917 raw matches vs 34,608 (20.74×, C); median per pair 619 vs 21; the minimum for SIFT was 4, for LightGlue 0 (one pair, BOTTOM-030/MID-019, also unsuccessful in SIFT).
- **O:** 415 SIFT pairs contained duplicate coordinates (L7 input diagnostics, per the audit); deduplication reduced raw 34,608 to 33,228 unique correspondences.
- **O:** Matching times were similar (73.8 s vs 78.7 s) despite the 20× difference in output.

### 4.3 Did larger match counts translate to useful geometry?
| Measure | SIFT | LightGlue | Reading |
|---|---:|---:|---|
| Inlier share of raw matches | 57.9 % (C = 20,041/34,608) | 69.6 % (C = 499,644/717,917) | LightGlue's higher raw volume also had the higher inlier share |
| Pairs with valid model | 666 | 867 | — |
| No valid model | 257 (27.5 %, C) | 16 (1.7 %, C) | SIFT fails on a large share of candidate pairs |
| Pairs ≥ 15 unique inliers | 170 | 782 | 18.2 % vs 83.7 % of 934 (C) |
| Pooled median Sampson residual | 0.221 px | 0.765 px | SIFT inliers are tighter, but on far fewer, easier pairs |

- **V:** For this dataset, more matches did translate into more geometrically supported pairs (782 vs 170 pairs at ≥15 inliers), a connected 96-image graph, and complete registration.
- **I:** The lower residual of SIFT inliers is probably a selection effect: ratio-test matches that survive RANSAC are few and strong, whereas LightGlue's large inlier set includes weaker but consistent matches. This was not tested; it matters because the selector (§6) scores residuals.
- **O:** 64 LightGlue pairs have near-zero pair-median residuals (flagged as a warning), consistent with degenerate or near-duplicate geometry; they remain in the data as diagnostics (L7, L8).
- **Unexpected (O):** SIFT-only models (35 pairs) exist where LightGlue found none, but none were enough to add edges at the 15-inlier level beyond the learned graph. SIFT's "complementarity" is therefore at the level of individual models, not of graph connectivity.

## 5. Geometric verification and pair-quality findings

- **O:** RANSAC (USAC_MAGSAC, 2 px) turned 34,608/717,917 raw matches into 19,030/499,644 unique inliers; it removed 42.1 % and 30.4 % of raw matches respectively (C = 1 − inlier/raw).
- **O:** Estimation failure was branch-dependent: SIFT 257 no-model + 11 insufficient; LightGlue 16 + 51. Homography-dominant and homography-error flags were 0 in both branches.
- **O:** Non-finite raw residual entries occurred (SIFT 4,783; LightGlue 689) and were carried into the L8 features.
- **O (L9 rejection reasons, both branches):** the most frequent causes of ineligibility were insufficient unique inliers (916 branch-pair entries), low foreground-grid occupancy (368), high boundary risk (326), and — for the 335 branch-pairs with no valid fundamental matrix — a cascade of dependent reasons (zero hull coverage, undefined residual, low ratio). These counts are reason occurrences from `decisions.json`, not distinct pairs.
- **V:** Rejecting unreliable correspondences matters: 155/934 pairs (16.6 %, C) had no eligible branch and were excluded from reconstruction; 611 additional pairs were eligible only for LightGlue.
- **I:** No single metric is sufficient. Inlier count favors LightGlue; residual favors SIFT; foreground occupancy and boundary risk capture mask-dependent behavior; support alone cannot detect degenerate (near-zero residual) geometry. The pair-quality schema (215 fields per branch record) records these jointly, but **no labels exist** to determine which features predict reconstruction usefulness (ML selector postponed).
- **O:** L8 includes per-pair spatial coverage (grid occupancy, hull) as features, but only occupancy ≥ 0.10 and hull > 0 are used as gates; richer spatial criteria were not evaluated against outcomes.

## 6. Confidence-guided hybrid selector findings

### 6.1 Motivation and design
The selector aims to use classical correspondences where they are reliable and learned correspondences otherwise, per pair, with explicit rules (gates → quality score → winner). It is rule-based, provisional (single object, weights chosen by engineering judgment, `configs/level9_selector_v1.json`), and makes no cross-detector fusion.

### 6.2 Observed behavior
| Observation | Value | Source |
|---|---|---|
| Decisions | LEARNED 750 / SIFT 29 / REJECT 155 | `decisions.csv` |
| Reason codes | ONLY_ELIGIBLE_BRANCH 611 (all LEARNED); HIGHER_QUALITY_SCORE 168 (LEARNED 139, SIFT 29); NEITHER_BRANCH_ELIGIBLE 155 | `decisions.csv` (counted) |
| Pairs where both branches were eligible | 168; SIFT won 29 (17.3 %, C), LEARNED 139 (82.7 %) | C |
| SIFT-only-eligible pairs | 0 | `eligibility_overlap.json` |

- **V:** The selector acted as a **filter plus tie-breaker**, not as a source of new edges: 611 pairs are accepted only because learned was eligible; only 168 pairs ever had a real choice.
- **Bottom-ring behaviour (O):** SIFT was chosen in 0 of 142 bottom-top and 0 of 278 bottom-mid pairs; its 29 selections occur in mid-top (14), mid-mid (7), bottom-bottom (4) and top-top (4).

### 6.3 Why SIFT was chosen in 29 pairs (new analysis from `decisions.csv`)
| Group | n | Mean SIFT score Q | Mean LG score Q | Sum SIFT inliers | Sum LG inliers |
|---|---:|---:|---:|---:|---:|
| SIFT chosen | 29 | 0.7185 | 0.6663 | 8,128 | 52,774 |
| LEARNED chosen (both eligible) | 139 | 0.4036 | 0.6372 | 6,365 | 175,037 |

(C = column sums/means over rows with that strategy; columns `sift_score`, `lightglue_score`, `sift_inliers`, `lightglue_inliers`.)

- **O:** Where SIFT won, the mean score margin was small (0.052, C) while LightGlue held 6.5× more inliers (C = 52,774/8,128).
- **Check (C):** 52,774 − 8,128 = 44,646 = 498,659 − 454,013, i.e. the entire learned→hybrid inlier difference is explained by these 29 substitutions.
- **I:** The score Q = 0.35·S + 0.25·C + 0.40·E saturates support at 200 inliers (S) and gives 40 % weight to residual quality (E = 1 − p90/2). Pairs with ≥200 inliers on both branches therefore compete mainly on residual and occupancy, where SIFT's smaller, tighter inlier sets score well. Whether choosing SIFT in these pairs improved or harmed reconstruction was **not tested** (no ablation or per-pair downstream outcome).
- **O:** The configuration documents the weights and the saturation point as provisional; no sensitivity analysis was run (`LEVEL_9_RULES.md` proposes one; `LEVEL_9_4_FULL.md` says no tuning).

### 6.4 Rejected pairs and connectivity
- **O:** 155 pairs were rejected, concentrated in bottom-involving pairs (127/155). Despite this, the accepted learned/hybrid graph remains connected (779 edges, 1 component, 96/96, 0 isolated, 0 bridges, degree 6–26). The SIFT-only graph is fragmented (168 edges, 7 components, largest 80, 5 isolated images, 11 bridges).
- **V:** Connectivity of the accepted graph, not the quantity of edges, is the property that allowed complete registration for learned/hybrid.

### 6.5 Learned vs hybrid graphs and downstream differences
| Comparison | Observation |
|---|---|
| Graph | identical edge count, components, cross-ring edges, degree distribution (`graph_metrics.csv`) |
| Pair-level inliers | hybrid −8.95 % unique inliers vs learned (C = 1 − 454,013/498,659) |
| Registration | 96/96 for both |
| Points / observations | +1.38 % / −1.67 % |
| Point / observation / common-image error | −1.60 % / −1.50 % / −4.34 % |
| Distinct-view support / best triangulation angle | −2.84 % / −1.41 % |
| Cross-ring points | +4.70 % |
| Geometry flags / radius-outlier flags | +0.65 % / +103 % (120 → 244) |
| Mapper time | 280.2 s vs 297.7 s (−5.89 %, one run each) |

- **I:** The differences are of the order that run-to-run variation in bundle adjustment could plausibly produce; **no repeat runs exist to estimate that variance**, so the sign and size of these differences cannot be separated from noise.
- **O:** Hybrid has the better point/observation error and cross-ring point count, while learned has better distinct-view support and fewer radius-outlier flags. The L12 readiness labels are identical (CONDITIONAL_DENSE_PILOT_CANDIDATE); L12 itself records "general hybrid superiority: NOT_ESTABLISHED".
- **H:** Mixed SIFT/SuperPoint keypoint stacking without cross-detector association could fragment tracks, which may explain fewer distinct-view observations in hybrid; this was not tested (track fragmentation is listed as a risk, not measured).

### 6.6 Evidence assessment
| Claim | Verdict | Basis |
|---|---|---|
| Confidence-guided selection runs deterministically and is auditable | Supported | L9 audit: 3,950 hashes, independent re-implementation of gates/scores, pilot agreement |
| Rules reject unreliable pairs while preserving a connected graph | Supported (single object) | 155 rejected; graph connected |
| Classical correspondences add value over learned | **Not shown** | SIFT-only-eligible pairs = 0; no edge gain; 29 SIFT substitutions reduce inliers |
| Hybrid improves reconstruction over learned | **Not established** | mixed, small, unreplicated differences |
| Hybrid improves over classical-only | Supported but trivial | SIFT-only reconstruction is incomplete (20/96) |
| Selector weights/gates are well calibrated | Not established | no sensitivity/ablation; no labels |

## 7. Sparse reconstruction findings

- **Registration (O):** SIFT 20/96 (0/35 bottom, 12/33 mid, 8/28 top); learned and hybrid 96/96. The mapper discarded seven undersized SIFT models (the SIFT verified graph also has 7 components; whether these discarded models correspond to those components was not verified).
- **I:** The SIFT failure is consistent with its fragmented verified graph (§6.4): the mapper cannot register images not connected through verified pairs. The graph fragmentation and the registration outcome are observed together; the mechanism is the standard SfM connectivity requirement, not an experimentally isolated effect.
- **Reprojection error (O):** 0.634 px (SIFT), 1.340 (learned), 1.318 (hybrid). The SIFT value is not comparable because it covers 20 images; on the 20 images registered by all three, mean observation error is 0.675 / 1.644 / 1.572 px (`comparison.csv`, `common_image_mean_error_px`).
- **Unexpected (O):** On those common images SIFT's error is less than half that of the other two. **I:** This could reflect easier-to-register views (the SIFT subset is a self-selected set of well-matched images, so the comparison is biased in SIFT's favor), higher per-point precision of SIFT, or differences in the BA solution; none was tested. It shows reprojection error is not a measure of overall reconstruction quality.
- **Track quality (O):** mean track length 3.57 / 5.13 / 4.98; mean distinct-view support 3.57 / 5.05 / 4.91; repeated-image tracks 3 / 2,692 / 2,413 (0.21 % / 6.28 % / 5.55 %). Repeated-image tracks (a point observed twice in the same image) in the learned/hybrid models point to duplicate or merged features; the hybrid stacked layout reduces them by 10.4 % (C = 1 − 2,413/2,692) relative to learned.
- **Geometry (O):** median best triangulation angle 16.8° (SIFT) vs 42.3° (learned) vs 41.7° (hybrid): the SIFT model contains only small-baseline triangulations, reflecting the missing bottom ring and fragmented connectivity (I).
- **Camera distribution (O):** 17 radial-distortion flags in each of learned and hybrid (16 shared), zero in SIFT; no nonmonotonic radial projections; invalid projections and non-positive depths 0.
- **Quantity vs quality (I):** the models with more points and registered images have larger reprojection error (1.32–1.34 px vs 0.63 px). This is a trade-off between coverage and per-observation precision visible in the data, not an established causal relationship.
- **Normalization/alignment (O):** normalization is a similarity transform that preserved projections to ≤2.05e-12 px; learned→hybrid camera RMSE dropped 0.1266 → 0.0078 (mean rotation 0.134°), SIFT→hybrid 1.092 → 0.065 (mean rotation 4.0°, 20 cameras).
- **I:** The small learned–hybrid camera disagreement after alignment indicates the two models are nearly the same camera solution — consistent with their graphs being identical; it is **not** evidence about physical accuracy (both share the same provisional intrinsics and masks).

## 8. Dense reconstruction findings

- **O:** Full PatchMatch on the normalized hybrid model: 96 references, mean geometric valid depth 36.23 % (22.34–52.41 %), photometric valid ≈99.99 %. 636,440 fused points (14.6× sparse, C).
- **I:** The large gap between photometric (99.99 %) and geometric (36.2 %) validity shows that geometric-consistency filtering removes about two thirds of the per-pixel depth estimates; that is the intended behavior, but how much removed surface was true vs noisy was not assessed.
- **O:** Coverage varies by ring: bottom 35.95 %, mid 30.88 %, top 42.89 % (from `docs/LEVEL_14_RUN.md`). Validity is measured over the whole image, not within the mask, so the ring differences mix object and background.
- **O:** Pilot vs full on the same 12 references: 30.55 % → 35.19 % (9/12 improved), but source-view settings changed between pilot and full, so this is not a controlled comparison (I: improvement may come from more source views).
- **O (visual, text-only):** recognizable front/side/rear geometry; isolated points around the statue; residual background contamination near the base; uneven density and surface noise.
- **Observed links to upstream stages (I, untested):**
  - Background points: masks were not applied in fusion; the mask-flag rate (46/96) and the base contamination co-occur.
  - Uneven density: bottom-ring views (softer, lower contrast) show intermediate coverage, and mid-ring coverage is the lowest, which is not explained by image-quality statistics alone.
  - Provisional calibration may limit depth consistency; no calibration reference to test.
- **O:** Dense reconstruction exists only for the hybrid branch; whether learned or SIFT models would produce a different dense cloud is unknown.

## 9. Point cloud processing findings

| Observation | Value | Reading |
|---|---|---|
| SOR (k=20, σ=2) | removed 2,836 (0.45 %) | conservative; removes far outliers |
| Radius (8 nbrs, P99) | removed 6,365 (1.00 %) | by construction removes ≈1 % (radius set at the 99th percentile of the 8th-neighbor distance) |
| Overlap | both 2,630; SOR-only 206; radius-only 3,735 | radius removes many points SOR retains (I: it targets locally sparse but not statistically extreme points) |
| Clustering on SOR output | 68 components, 21 removed (545 points) | small isolated pieces |
| Final primary cloud | 633,059 points (99.47 % retention) | |
| Max NN distance | 0.442 → 0.0265 (SOR) → 0.0053 | outliers far from the object dominate the raw extent |
| Extent | [1.106, 0.526, 0.905] → [0.392, 0.336, 0.690] | raw cloud extent is ≈2–3× the cleaned extent, i.e. substantial background points defined the raw bounding box |

- **O:** The radius filter was set at P99 so its removal fraction (≈1 %) is a consequence of the parameter; that it removed more points than SOR is not a finding about quality.
- **I:** Radius-only removals (3,735) may include genuine fine surface structure in low-density regions (e.g. detail areas); SOR was selected "because it removed fewer points" (`docs/LEVEL_15.md`). That rationale is conservative-by-preference, not quality-validated.
- **O:** After cleaning, the extent shrinks dramatically, yet only 0.53 % of points were removed: the large bounding box was caused by a tiny number of far points. Statistical filters and component analysis therefore strongly improve robust extent and max NN distance at negligible retention cost.
- **O:** Normal handling was deliberately conservative: 13 sign flips out of 633,059 (negative-dot share 1.4714 % → 1.4679 %); no global orientation. **I:** The near-zero change shows the COLMAP-provided normals were already mostly consistent locally; whether they are correct globally (outward) is unknown, and Poisson (L16) was run with them as-is.
- **Full-resolution vs voxel (O):** the voxel candidate (381,259 pts) has 3,279 fallback normals; the full-resolution cloud was chosen as the mesh input because it preserves all measured points. The voxel candidate was never meshed, so the trade-off between speed and detail is unmeasured.

## 10. Mesh generation and optimization findings

### 10.1 Meshing techniques and parameters compared
Only one meshing algorithm (Open3D screened Poisson) was used; the comparison is between **depths** and **post-processing chains**. (Alternatives such as ball-pivoting or TSDF fusion were not implemented.)

| Comparison | Observation | Interpretation |
|---|---|---|
| Depth 8 → 9 | vertices 85,604 → 351,691 (4.1×); cloud→mesh RMSE 0.001060 → 0.000857 (−19.1 %, C); non-manifold edges 5 → 31; components 11 → 69; Poisson time 2.26 → 7.66 s | higher depth follows the cloud more closely but produces more fragments (I) |
| Self-intersection | depth 8: `true`; depth 9: not evaluated (deferred) | depth-9 intersection status is unknown; the only evaluated mesh (depth 8) was self-intersecting |
| Mesh→cloud RMSE of M0 | 0.0138 (depth 9), 0.0144 (depth 8) | ≈16× larger than cloud→mesh RMSE: Poisson extrapolates surface into regions with no data |

### 10.2 What the raw mesh looked like numerically
- **O:** M0 has 11.892 % unsupported surface (surface farther than 8× spacing from any cloud point) and a mesh-to-cloud P95 of 0.0342 vs 0.00158 cloud-to-mesh P95; 69 components with 78 boundary edges and 31 non-manifold edges.
- **I:** The low boundary count (78) with a large unsupported fraction suggests Poisson closed the surface over missing data (the signature of watertight-seeking extrapolation); trimming to the support therefore *opens* the mesh.

### 10.3 Candidate-by-candidate findings
| Candidate | What it tested | Result | Verdict |
|---|---|---|---|
| M1 (density < P1) | mild density trimming | area 87.87 %, unsupported 0.201 %, RMSE +0.09 % | passes quality gates, fails area gate |
| M2 (P2) | stronger trimming | RMSE +21.0 %, area 86.57 % | **rejected** (RMSE and area) |
| M3 (P5) | aggressive trimming | RMSE +57.5 %, area 83.59 %, boundary 3,996 | **rejected**; also lowest coverage (97.997 %) |
| M4 (density < P5 AND distance > 8×spacing) | combine density with cloud-distance support | RMSE unchanged, unsupported 0.011 %, area 87.66 % | best preservation/support trade-off by the docs; still fails area gate |
| M5 (exact cleanup) | remove 2 duplicate vertices, 4 zero-area, 12 duplicate faces | non-manifold edges 31 → 25; others unchanged | purely technical clean-up |
| M6A (edge repair) | resolve over-shared edges by keeping 2 largest faces (38 triangles removed) | non-manifold edges 25 → 0; boundary 1,412 → 1,474; components 74 → 77 | selected primary |
| M6B (dominant component) | keep largest component (6,038 triangles removed) | 1 component; RMSE +58.5 %, P95 +5.0107 %, coverage −0.38 pp | demonstration only |

- **Observation (key):** density-only trimming (M1–M3) gives a monotone trade — more removal improves mesh→cloud RMSE (0.000877 → 0.000706) but degrades cloud→mesh RMSE (+0.09 % → +57.5 %) and coverage (98.320 → 97.997 %). Removing low-density vertices removes real, sparsely sampled surface. The **joint** rule (M4) avoids this: its cloud→mesh RMSE is identical to M0's to 8 significant figures (0.000857320 vs 0.000857319) while unsupported surface drops from 11.892 % to 0.011 %.
- **I:** Combining density with distance-to-cloud selects exactly the vertices lacking data support, which density alone confuses with low-density-but-real surface.

### 10.4 Rationale for repair and component removal
- **O:** M5 and M6A were created to remove technical defects (duplicates, over-shared edges) without altering geometry — cloud RMSE change from M5 +1.3e-5 %.
- **O:** M6B tested removal of detached components for a cleaner display; docs report "cleaner silhouette" but cloud→mesh RMSE +58.5 %, which means some removed components were supported by cloud points. (I: detached but real fragments near the ears/base could be genuine surface, genuine contamination, or both.)
- **O:** The L16 config marks `component_removal: false` yet M6B removes components — a config/practice inconsistency (it governs the M1–M4 trimming only).

### 10.5 Surface support, topology, fragmentation and noise
- **V:** The edge-manifold defect was fully resolved (31 → 0 non-manifold edges) but 21 non-manifold vertices remain; the mesh is not watertight, orientable or vertex-manifold.
- **C:** Boundary edges grew 18.9× from M0 to M6A (1,474/78); components rose 69 → 77. Trimming the unsupported surface therefore trades a closed-but-extrapolated surface for an open one with more fragments.
- **O:** Near-zero-area triangles are 104 in M6A (110 in M0) — unaffected by trimming.
- **O (visual, text-only):** facial features rough; detached fragments near ears and base remain in M6A; underside incomplete; pedestal contamination persists.

### 10.6 Selection of primary vs demonstration mesh
- **Primary M6A**, rationale recorded: preserves cloud agreement, eliminates non-manifold edges, reduces unsupported surface, avoids indiscriminate component removal.
- **Demonstration M6B**: single component; fails the stricter RMSE/P95 criteria relative to M5 (P95 +5.0107 % vs 5 % limit) so is not the research mesh.

### 10.7 The exception to the selection criteria (reported with original evidence)
- **O:** Original criteria (`configs/level16_mesh_optimization_v1.json`): total surface area retention ≥ 90 %; cloud RMSE and P95 increase ≤ 5 %. M1–M4 all fail the area gate (83.6–87.9 %). M5/M6A/M6B have no recorded constraint block. Selection record: `original_area_retention_constraint: FAIL`, `selection_exception: DOCUMENTED`, reason "removed surface was predominantly poorly supported by the reconstructed point cloud".
- **C:** M6A total area = 0.5203165 vs 0.5935867 (M0) = 87.656 %; removed area = 0.07327 (C = 0.5935867 − 0.5203165); M0's own estimated unsupported area = 0.07059 — the removed area is 103.8 % of the unsupported area (C = 0.07327/0.07059). Supported-area retention reported by the run: 99.4695 %.
- **I (important qualification):** The exception is **internally consistent but partly circular**: the removal rule (distance > 8×spacing = 0.004891) and the "support threshold" used to compute unsupported area (0.004891) are the same quantity, measured against the same cloud that generated the Poisson surface. Hence "the removed surface was unsupported" follows nearly by definition, and the 94 % mesh-to-cloud RMSE reduction and 99.85 % unsupported-fraction reduction reported in `LEVEL_16_RUN.md` are partly built into the procedure. They do **not** show the removed surface was wrong relative to the true object. The 90 % gate was chosen before the experiments and was not re-justified; no independent reference shows whether the 12 % removed area was extrapolated or real.
- **Conflict (flagged):** `STATUS.md` cites supported-area retention (99.47 %) while the gate is defined on total area (87.66 %, C). Both are shown in `03 §2 L16`.

## 11. Cross-level research insights

| Relationship | Observed | Not verified |
|---|---|---|
| Input quality → downstream | Bottom ring is lowest in sharpness/intensity/contrast (O) and also has 82 % of selector rejects and 0/35 SIFT registrations (O) | That image quality *causes* these outcomes (H); capture geometry/viewpoint difficulty is an equally plausible factor |
| Segmentation → geometric reliability | Masks gate pairing, features and selection; 4 mask-disagreement warnings; unmasked fusion yields background contamination | Any sensitivity of geometry to mask choice (no ablation) |
| Match quantity vs quality | LightGlue's 20× volume gave a 26× inlier count and complete registration; SIFT matches had tighter residuals | That residual tightness reflects better matches rather than fewer, easier ones (H) |
| Connectivity vs reconstruction quality | SIFT's 7-component graph ↔ 20/96 registration; learned/hybrid 1 component ↔ 96/96 | Connectivity is necessary for SfM; beyond that, edge count (779 vs 934) and inlier volume did not distinguish learned from hybrid |
| Graph identity vs model difference | Identical graphs, yet hybrid and learned sparse models differ slightly | Whether the difference is from the 29 SIFT substitutions or from run-to-run BA variability (no repeat runs) |
| Reprojection error vs coverage | Lowest error comes from the incomplete SIFT model; common-image error still favors SIFT | Error is not an accuracy measure; subset selection bias |
| Point cloud quality → mesh quality | Cleaning removed 0.53 % of points yet shrank the extent 2–3×; Poisson then produced 11.9 % unsupported surface from the cleaned cloud | How much of that extrapolation comes from residual contamination/density gaps vs Poisson's closure behavior |
| Visual vs numerical | Visual notes (rough face, detached fragments, incomplete underside, pedestal contamination) do not appear in any RMSE (cloud→mesh RMSE is unchanged by M6A) | The numerical measures are blind to incompleteness and contamination because they only measure agreement with the cloud |
| Numerical improvement vs circularity | mesh→cloud RMSE −94 %, unsupported −99.85 % | Improvement partly by construction (§10.7) |

## 12. Research contribution assessment

| Contribution (as stated in the project title/design) | Classification | Evidence / note |
|---|---|---|
| End-to-end SIFT, SuperPoint–LightGlue and hybrid pipeline from images to mesh with hash-verified checkpoints | **Implemented; technically verified** (not a research improvement) | L1–L16 PASS; audits |
| Learned matching outperforms classical matching on this object | **Supported** (single object) | 26× inliers; 96/96 vs 20/96 |
| Confidence-guided rule-based selector | **Implemented and technically validated; research benefit not established** | audit PASS; hybrid = learned graph; 29 SIFT substitutions reduce inliers |
| Hybrid correspondences improve sparse reconstruction | **Not established** | marginal mixed differences; no repeats; L12 states NOT_ESTABLISHED |
| Hybrid improves dense/mesh results | **Not established / not tested** | dense and mesh exist for hybrid only |
| Confidence-guided matching rejects unreliable pairs | **Partially supported** | 155 rejects, graph stays connected; reject correctness has no ground truth; no downstream ablation |
| Learned selector (ML) | **Deferred** | no labels; postponed |
| Custom COLMAP database integration of selected correspondences | **Supported** (functional) | all three DBs mapped successfully; audited |
| Cross-detector track merging | **Not implemented / not established** | stacked layout only |
| Coordinate normalization & alignment | **Supported** (relative frame) | invariance to ~1e-12 px; metric scale not established |
| Quality-constrained mesh optimization | **Partially supported** | candidate chain implemented and audited; the primary mesh fails the original area constraint (exception); gains partly circular |
| Quality-guided mesh repair | **Partially supported** | non-manifold edges eliminated; topology still not manifold/watertight; self-intersection unevaluated |
| Formal mesh quality assessment (Level 17) | **Deferred** | not implemented |
| Absolute geometric accuracy / metric scale / completeness | **Not established** | no ground truth |
| Texture-mapped model | **Not established / not implemented** | vertex colors only |
| Generalization to other objects | **Not established** | one object |

Distinguishing achievements: the implementation (framework, audits, reproducibility tooling) is substantial and verified. The demonstrated *research* result is mainly comparative: learned correspondences are decisive on this dataset, and a rule-based selector can be run and audited — but its benefit over learned-only is not demonstrated.

## 13. Future research hypotheses (remaining objects: Karuwa, clay pot, clay cup, Shivlinga; no experiments performed)

| # | Question / hypothesis | Why it matters |
|---|---|---|
| H1 | On objects with less texture (clay pot, cup, Shivlinga), does SIFT fail more often, widening the learned–classical gap — or does SIFT's residual advantage matter more? | Tests whether Buddha's SIFT weakness is object-specific |
| H2 | Does a SIFT-only-eligible pair class appear on any object? (This is the condition under which a hybrid can add graph edges.) | Buddha had 0; hybrid benefit requires them |
| H3 | Is selector behavior stable across objects when thresholds are unchanged — decision proportions, rejection concentration by ring/pose? | Tests whether provisional thresholds are object-dependent |
| H4 | Do the 29-style SIFT substitutions correlate with later reconstruction gain or loss when downstream outcomes are measured per pair? | Needs per-pair attribution; requires ablation |
| H5 | Do repeated reconstruction runs show variance comparable to the observed hybrid–learned differences? | Needed before attributing any difference to the selector |
| H6 | Is the bottom-ring pairing/matching difficulty reproduced on other objects (viewpoint effect) or Buddha-specific (lighting/image quality)? | Separates capture geometry from object properties |
| H7 | How do objects with symmetry (pot, cup, Shivlinga) affect the sequential/loop-closure assumptions and retrieval-based pairs? | Candidate pairing uses filename order and appearance similarity |
| H8 | Does mask quality sensitivity differ (reflective/glazed clay, thin handles for Karuwa)? | Segmentation was chosen qualitatively for Buddha |
| H9 | Does the unsupported-surface fraction of raw Poisson meshes, and the effect of the joint density/distance rule, replicate on closed, convex shapes? | Tests whether M4's behavior is generic |
| H10 | For objects with a physical reference dimension (cup/pot), can scale and an accuracy bound be established? | Currently all metrics are internal |
| H11 | Does a calibrated or EXIF-bearing capture change the radial-flag and reprojection-error pattern? | Buddha lacks calibration |
| H12 | Do dense-cloud background points scale with mask-flag rate across objects? | Tests the mask → contamination hypothesis |

## 14. Source inconsistencies noted while preparing this document

| # | Inconsistency | Handling |
|---|---|---|
| 1 | `LEVEL_16_RUN.md` and `STATUS.md` report supported-area retention (99.47 %) whereas the gate is total area (87.66 %, C) | Both shown; gate result FAIL |
| 2 | `docs/LEVEL_2*.md` describe SAM point refinement as not run; run directory exists | Treated as executed pilot |
| 3 | `configs/level16…json` `component_removal: false` vs M6B | Reported |
| 4 | `STATUS.md` header stale | Checkpoint sections used |
| 5 | The brief's reference file `defense/00_PROJECT_OVERVIEW.md` does not exist | Not used |
