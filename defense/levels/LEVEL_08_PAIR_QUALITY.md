# Level 8 — Pair-Quality Feature Extraction

Status: **IMPLEMENTED — input verification, pilot, full extraction and independent audit all PASS.** Numerical measurement only: **no pair acceptance, no hybrid selection, no labels, no model training.**
Evidence tags: **[R]** read from run/schema/source files in this task, **[D]** from `docs/`/`STATUS.md`, **[C]** calculated here, **[I]** interpretation, **n/a** not recorded.
Everything here is project-specific code (`src/aakriti/pair_quality.py`) built on NumPy/SciPy; the underlying quantities come from Levels 4–7.

## 1. Objective and role in the pipeline
Turn each (pair, branch) outcome of Levels 4–7 into a fixed-width numerical record describing support, geometric consistency, spatial distribution, mask context, matcher confidence and image quality, **before** any selection rule exists. The tables serve (a) the rule-based selector of Level 9 and (b) future lightweight ML training once independent labels exist. They also preserve failed and insufficient pairs.

## 2. Input data and preceding dependencies
| Input | Source |
|---|---|
| Candidate pairs (934), ring pair, `combined_similarity` | Level 3 |
| Feature archives (192) and manifests, boundary flags | Levels 4–5 |
| Match archives (1,868: 934 × 2 branches) | Level 6 |
| Geometry archives (1,868): `F`, `H`, masks, `sampson_px`, estimation indices | Level 7 |
| Foreground masks (96) | Level 2 (provisional) |
| Catalog quality table: sharpness, brightness, contrast, saturation per image | Level 1 SQLite (`data/metadata/catalog-20261218-111125-674518/aakriti.sqlite`, opened read-only) |
| Input verification | `runs/pair-quality-inputs-20261218-194148-051903` (feature schema `feature_schema.json`) |

## 3. Foundations: why several measurements are needed
No single number captures the reliability of a correspondence set: inlier count favours dense matchers, residual favours small sets, coverage can be low even when counts are high, and mask context matters because the object rotates against a fixed background. Level 8 therefore records families of complementary statistics. The definitions below are those **implemented** in `pair_quality.py` (verified by reading the module).

### 3.1 Definitions (per pair \(p\), branch \(b\))
Let \(n\) = raw matches, \(u\) = unique matches (Level 7 de-duplication), \(I\) = raw inliers, \(I_u\) = unique inliers (Sampson distance \(d_S\le 2\) px), \(m=\min(\#\text{features}_A,\#\text{features}_B)\).
- **Support:** `raw_matches`=\(n\), `unique_matches`=\(u\), `raw_inliers`=\(I\), `unique_inliers`=\(I_u\), outliers = \(n-I\), \(u-I_u\); `raw_inlier_ratio`=\(I/n\); `unique_inlier_ratio`=\(I_u/u\); `duplicate_coordinate_fraction`=\((n-u)/n\); `raw_feature_support`=\(n/m\); `unique_inlier_feature_support`=\(I_u/m\).
- **Model validity:** `f_valid` (status ESTIMATED), singular values \(\sigma_1,\sigma_2,\sigma_3\) of the normalised \(F\), `f_sv3_over_sv2`, `f_sv2_over_sv1`, numerical rank; `minimal_support_flag` = valid ∧ \(I_u<15\).
- **Homography diagnostic:** `homography_unique_inliers`, `homography_unique_ratio`, `homography_dominant_legacy` = (homography inliers ≥ 0.9 × \(I_u\)), `homography_error`, `h_available`.
- **Sampson residual statistics** (mean, median, std, RMSE, p90, p95) over three subsets: all raw matches, raw inliers, unique inliers; **near-zero flags** `near_zero_*_flag` = (median < \(10^{-6}\) px).
- **Native/common disagreement:** count/fraction of unique matches where the OpenCV mask differs from the common Sampson mask; `nonfinite_residual_count`.
- **Spatial distribution** (computed on unique inliers, for each image side a/b): `grid_occupancy` = occupied 8×8 cells/64; `fg_grid_occupancy` = occupied cells among foreground inliers / cells containing foreground; `bbox_coverage` = bounding-box area / image area; `hull_coverage` = convex-hull area / image area (0 if < 3 points or collinear); `grid_entropy` = \(-\sum_c p_c\ln p_c/\ln 64\) with \(p_c\) the inlier share of cell \(c\); `grid_concentration` = largest cell share; `near_duplicate_fraction` = share of inliers whose nearest other inlier lies within 1 px.
- **Mask/foreground context:** `fg_match_fraction` (raw match endpoints inside the mask), `fg_inlier_fraction`, `…_both` (both endpoints inside), `background_leakage_fraction`, `background_inlier_leakage_fraction`; **boundary** statistics: exact Euclidean distance to the mask boundary for each inlier endpoint (mean, median, min, p10, max), `boundary_risk_fraction` (distance ≤ **8 px**), `legacy_boundary_risk_fraction` (the Level 4/5 flags).
- **Matcher confidence statistics** (mean, median, std, min, max, p10, p90, p95): SIFT — distance, second distance, ratio, score (= 1 − ratio), each over raw matches and raw inliers (64 fields); LightGlue — score over raw matches, inliers and outliers (24 fields). Only the record's own branch is populated; the other branch's confidence fields are null.
- **Image quality (whole image, per side):** `sharpness` (Laplacian variance), `brightness` (mean intensity), `contrast` (RMS), `saturation_pct` — taken from the Level 1 catalog and therefore including the background.
- **Retrieval context:** `ring_pair`, `combined_similarity` (Level 3).
- **Provenance/cost:** IDs, paths and SHA-256 of feature/match/geometry archives and masks, run IDs, `matching_seconds`, `geometry_seconds`, `matching_status`, `estimation_status`.
- **Graph connectivity features: none.** Level 8 computes no graph-level features; graph metrics appear at Level 3 (candidate graph), the Level 7 diagnostic (15-inlier graph) and Level 9.

### 3.2 Table structure and dimensionality
| Table | Rows | Fields | Layout |
|---|---:|---:|---|
| `branch_features.csv/.json` | 1,868 (934 pairs × 2 branches) | **215** | key (`branch`, `pair_id`) |
| `paired_features.csv/.json` | 934 | **410** | one row per pair; shared context once; branch-specific columns prefixed `sift_` / `lightglue_`; plus **8 cross-branch deltas** (LightGlue − SIFT): raw matches, unique inliers, unique-inlier ratio, median unique-inlier Sampson residual, foreground-grid occupancy (a, b), hull coverage (a, b) |
| `selected_pairs.csv` | 934 (full) / 16 (pilot) | 6 | selection reason |
| `feature_schema.json` | — | 215 field definitions + 8 paired diagnostics | each field: type, unit, valid range, definition, nullability |
Field-family sizes (counted from the schema field names): confidence statistics 88 of 215; spatial/mask/boundary 36; Sampson 18; support/geometry 29; image quality 8; the remaining 36 are identity, provenance and cost fields (counted from the schema field names; the split is approximate). Schema version string: `8.1-proposed-v1` (still labelled "proposed" although used).

### 3.3 Missing-value handling and validation
- Undefined values are **null in JSON and empty in CSV** (never 0 or NaN): ratios with a zero denominator, statistics over empty sets, geometry of an absent model, branch-specific fields of the other branch, empty-spatial cases (the schema documents these categories). Failed and insufficient pairs are retained with null model fields.
- `validate()` enforces: exactly the schema's field set; type per field (string/boolean/integer/finite float); nullability; documented value ranges. Additional asserts check \(F\) (unit norm, rank) when valid, and that all geometry fields are NaN/false when no model exists.

## 4. Implementation workflow
1. **8.1 input verification** (`verify_level8_inputs.py`): pin Level 3–7 outputs, archives and catalog; write the feature schema.
2. **8.2 pilot** (`run_level8_pair_quality.py --mode pilot`): 16 deliberately chosen pairs — per branch the strongest, a weak-estimated, a near-zero-residual pair; the zero-match pair; pairs where both / neither branch estimated a model; low retrieval similarity as filler. Includes an `--self-test` of the module on synthetic arrays.
3. **8.3 full** (`--mode full --pilot-run …`): refuses to run unless an approved pilot with the same schema, runner and module hashes is supplied; processes all 934 pairs × 2 branches. The Euclidean distance transform is computed once per image.
4. **Independent audit** (`verify_level8_checkpoint.py`): independent recomputation without importing the runner.

## 5. Scripts and source modules
| File | Responsibility |
|---|---|
| `src/aakriti/pair_quality.py` | Per-pair measurements (`extract`, `spatial`, `endpoint_context`, `stats`, `validate`); explicitly "no model fitting or selection" |
| `scripts/verify_level8_inputs.py` | Pins inputs, writes schema, input run |
| `scripts/run_level8_pair_quality.py` | Pilot/full extraction, CSV/JSON writing, self-test |
| `scripts/verify_level8_checkpoint.py` | Independent audit of all records/files |

## 6. Parameters and documented rationale
| Parameter | Value | Rationale in the repository |
|---|---|---|
| Grid | 8 × 8 (as Levels 4–5, 7) | not justified |
| Common boundary-risk distance | 8 working pixels | stated, not justified |
| Near-duplicate distance | 1 working pixel | stated, not justified |
| Near-zero residual cut | median < 1e-6 px | stated |
| Minimal-support flag | unique inliers < 15 | consistent with the exploratory cut-off of Level 7; not justified |
| Homography-dominant (legacy) | ≥ 90 % of unique inliers | stated in code; no rationale |
| Pilot size | 16 | deterministic, selects edge cases; not random |
No thresholds in this level drive any decision; they define diagnostics.

## 7. Experimental results (`pair-quality-full-20261218-195809-989940`, audit `pair-quality-audit-20261218-200827-198321`) [R]/[D]
| Quantity | Value |
|---|---|
| Branch records / fields | 1,868 × 215 |
| Paired records / fields | 934 × 410 |
| Audited field checks | 784,560 = 1,868×215 + 934×410 [C = 401,620 + 382,940] |
| Pilot | 32 branch records, 16 paired records compared pilot-vs-full: PASS |
| Source archives audited | 192 feature, 1,868 matching, 1,868 geometry, 96 masks |
| Aggregates reproduced from Level 7 | raw matches 34,608 / 717,917; unique 33,228 / 717,917; inliers 20,041 / 499,644 (raw) and 19,030 / 499,644 (unique); ESTIMATED 666 / 867; NO_MODEL 257 / 16; INSUFFICIENT 11 / 51; native/common disagreements 0 / 5; non-finite residuals 4,783 / 689; zero-match pairs 0 / 1 (SIFT / LightGlue) |
| CSV/JSON consistency | PASS |
Per-feature distribution tables are not part of this level's reports; they exist in `runs/selector-analysis-20261218-202854-281052/*.csv` (Level 9.1) and are not summarised here.

## 8. Observations and research findings
- **[O]** The extraction reproduces the Level 7 totals exactly, confirming consistent provenance across Levels 6–8.
- **[O]** 4,783 SIFT and 689 LightGlue residual entries are non-finite; they are carried into the tables as diagnostics.
- **[I]** The schema deliberately mixes *predictors* with *metadata/provenance* and cost fields (`LEVEL_8.md`: "The stored fields include metadata and provenance, not only numerical predictors"), so the table is not directly an ML design matrix; a future classifier must restrict itself to inference-time features and avoid fields derived from the outcome (e.g. inlier-based features would be leakage if the label were inlier-based).
- **[I]** Image-quality fields are whole-image values from Level 1, including background; they are weak descriptors of the statue.
- **[O]** The level contains no result about which feature predicts reconstruction usefulness; no labels exist ("no_labels" is an explicit schema note).

## 9. Output artifacts and downstream dependencies
| Artifact | Location | Used by |
|---|---|---|
| Branch-level table | `runs/pair-quality-full-…/branch_features.csv` (+ `.json`) | L9 selector (gates and score), L9.1 analysis |
| Paired table | `…/paired_features.csv` (+ `.json`) | L9 comparison/decisions |
| Selected-pair list, summary | `selected_pairs.csv`, `summary.json` (SHA-256 `688aceb7…ce0b3`) | audit |
| Schema | `runs/pair-quality-inputs-…/feature_schema.json` (SHA-256 `3b85525f…86fe9`), copied into pilot/full | validation |
| Pilot | `runs/pair-quality-pilot-20261218-195535-736736` | approval gate for full run |
The Level 9 selector uses a small subset of these fields (support/ratio, residual p90, foreground-grid occupancy, hull coverage, F-rank checks, boundary-risk, near-duplicate and other diagnostics); the remaining fields are preserved for analysis and future ML.

## 10. Verification and checkpoint status
- Input verification PASS; pilot PASS; full PASS; independent audit PASS: 784,560 field checks, 192 + 1,868 + 1,868 source archives, 96 masks, pilot/full consistency, CSV/JSON consistency (`docs/LEVEL_8_RUN.md`).
- Provenance: schema `3b85525f…86fe9`, input verifier `b0c01b74…3188`, runner `836b968e…66c0`, module `cf9fd113…e516`, checkpoint verifier `05537f57…12be`.
- The audit uses pinned Level 7 residuals without refitting models.
- Mask review PENDING; pair acceptance NOT_ASSESSED; hybrid selection NOT_RUN; ML selector training POSTPONED.

## 11. Challenges and limitations
1. No ground-truth correspondences/poses, so no feature is validated as a predictor of correctness.
2. SIFT and LightGlue confidence scores are not interchangeable or calibrated; confidence statistics are branch-specific and only meaningful within a branch.
3. Spatial features depend on the provisional masks and on the 8×8 grid choice; thresholds (8 px, 1 px, 0.9, 15) are untested for sensitivity.
4. The pilot is a set of edge cases, not a random sample; pilot/full agreement was checked only on those 16 pairs.
5. Whole-image quality fields include background.
6. Schema label "proposed-v1", mixed metadata/predictor fields and absence of graph-level features limit direct reuse for ML.
7. Records depend on the Level 7 choice (USAC_MAGSAC, 2 px); a different threshold would change most support/residual features.
8. 410/215-field tables are wide; no feature selection, redundancy or collinearity analysis was done.

## 12. Viva questions
1. **Why compute many features rather than just the inlier count?** Because counts, residuals, coverage, mask context and confidence capture different failure modes (dense but clustered matches, tight but few matches, background leakage), and a selector or learner needs them jointly.
2. **Define the unique-inlier ratio and why "unique".** \(I_u/u\): inliers divided by matches after coordinate de-duplication; it avoids counting repeated coordinates (415 SIFT pairs had duplicates) more than once.
3. **What is foreground-grid occupancy and why is it normalised?** The number of occupied 8×8 cells containing foreground inliers divided by cells containing any foreground, so objects that fill different fractions of the frame are comparable.
4. **How is spatial spread quantified?** Grid occupancy and normalised entropy \(-\sum p\ln p/\ln 64\), largest-cell concentration, bounding-box and convex-hull area fractions; they are computed on unique inliers per image.
5. **What does the boundary-risk feature measure?** The share of inlier endpoints within 8 px of the mask boundary (exact Euclidean distance transform); such features may describe background texture.
6. **How are undefined values handled?** They are null/empty, never imputed; zero-denominator ratios, absent models and the other branch's confidence fields are null, validated against the schema.
7. **Why prefix branch-specific confidence fields?** SIFT (distance, ratio) and LightGlue (assignment score) scores differ in meaning, so the paired table keeps them separate (`sift_*`, `lightglue_*`) and adds only 8 numeric deltas.
8. **Does Level 8 train or select anything?** No. It only computes features; the rule-based selector is Level 9, and ML training is postponed for lack of independent labels.
9. **Why is the table not yet an ML-ready design matrix?** It mixes predictors with provenance/metadata, includes outcome-derived features that would leak if labels derive from geometry, and no labels exist.
10. **How was the extraction validated?** A schema-driven validator for every record, a module self-test, a pilot gate with hash matching, and an independent audit that re-checks 784,560 field values and pilot/full consistency.

## 13. Evidence references
`src/aakriti/pair_quality.py`; `scripts/verify_level8_inputs.py`, `run_level8_pair_quality.py`, `verify_level8_checkpoint.py`; `docs/LEVEL_8.md`, `docs/LEVEL_8_RUN.md`, `STATUS.md` (Level 8 Checkpoint); `runs/pair-quality-{inputs-20261218-194148-051903, pilot-20261218-195535-736736, full-20261218-195809-989940, audit-20261218-200827-198321}` (`feature_schema.json` field names read to derive family sizes); `defense/PROJECT_AUDIT.md`.
