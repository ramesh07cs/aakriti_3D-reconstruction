# Level 9 — Confidence-Guided Hybrid Selector

Status: **IMPLEMENTED — technical PASS (stages 9.1–9.5, independent audit); a provisional, rule-based, three-strategy selector. Benefit over learned-only is NOT established; no sensitivity analysis of the score/gates exists.**
Object/session: Buddha-S01. Policy `9.2-branch-selection-v1`; config `configs/level9_selector_v1.json`.
Evidence tags: **[R]** read from a run/config/source file in this task, **[D]** from `docs/`/`STATUS.md`, **[C]** calculated here from recorded values (formula given), **[I]** interpretation, **n/a** not recorded.
This level is the project's central methodological contribution, so this document separates (i) what is implemented, (ii) what was executed, (iii) what the evidence does and does not show.

## 1. Objective and pipeline role
For every candidate image pair, decide **which verified correspondence set to use** — classical (SIFT) or learned (SuperPoint–LightGlue) — or reject the pair, using only numerical quality features from Level 8, and export the chosen correspondences together with a stable feature-index layout so that Level 10 can write them into COLMAP. Three exports are produced so that the same machinery serves the baselines: `sift_baseline`, `learned_baseline`, and `hybrid`.

## 2. Problem and motivation
- The two branches behave differently (Levels 6–8): SIFT gives few, tight-residual correspondences and fails on 27.5 % of pairs; LightGlue gives many correspondences and fails on 1.7 %. A per-pair choice could in principle exploit complementary strengths, and an explicit rejection rule could remove unreliable pairs before reconstruction.
- No ground-truth labels or poses exist, so a learned selector could not be trained; the specification therefore calls for an **interpretable rule-based selector first**, with lightweight ML postponed (`docs/Aakriti-Handoff.md` §6).
- The hypothesis that choosing per pair improves reconstruction over fixed matching is a **research question**; the handoff states "no improvement has yet been demonstrated".

## 3. Inputs and dependencies
| Input | Detail |
|---|---|
| Pair-quality tables | `runs/pair-quality-full-20261218-195809-989940/branch_features.csv` (1,868 × 215) and pilot `…pilot-20261218-195535-736736` (Level 8) |
| Archives | 192 feature archives (L4/L5), 1,868 match archives (L6), 1,868 geometry archives (L7) |
| Candidate / recovery pairs | 934 / 3,626 (Level 3) |
| Analysis input | 9.1 run `selector-analysis-20261218-202854-281052` (distributions, correlations, graph sweeps) |
| Config | `configs/level9_selector_v1.json` |

## 4. Algorithms and mathematical foundations
### 4.1 Per-branch evaluation (`selector.evaluate_branch`)
A branch's result for a pair is **eligible** only if **all mandatory checks pass**; otherwise it carries explicit rejection reasons.
| Check | Rule (config value) | Reason code on failure |
|---|---|---|
| Matching status | `PASS` | `MATCHING_NOT_PASS` |
| Model validity | `ESTIMATED` and `f_valid` | `NO_VALID_F` |
| F rank diagnostics | \(\sigma_3/\sigma_2<10^{-6}\) and \(\sigma_2/\sigma_1>10^{-12}\) (Level 7 contract) | `F_RANK_DIAGNOSTIC_INVALID` |
| Counts consistent | integers, \(0\le n\le N\) | `INVALID_SUPPORT_COUNTS` |
| Support | \(n=\)unique inliers \(\ge15\) | `INSUFFICIENT_UNIQUE_INLIERS` |
| Inlier ratio | \(n/N\ge0.25\) and equal to the stored ratio | `LOW_UNIQUE_INLIER_RATIO`, `INLIER_RATIO_*` |
| Foreground coverage | min over both images of foreground-grid occupancy \(\ge0.10\) | `LOW_FOREGROUND_GRID_OCCUPANCY` |
| Spatial extent | min hull coverage \(>0\) (non-degenerate 2-D support at both endpoints) | `ZERO_OR_TOO_SMALL_HULL_COVERAGE` |
| Residuals | \(0\le\mathrm{median}\le p_{90}\le2.0\) px (Sampson, unique inliers) | `INLIER_RESIDUAL_*` |
Missing mandatory values reject; optional diagnostics only **warn** (not reject): near-zero residual, homography dominance/unavailability/error, boundary-risk fraction > 0.15, near-duplicate fraction > 0, non-finite raw residuals, native/common mask disagreement.

### 4.2 Utility score for eligible branches
\[
Q=0.35\,S+0.25\,C+0.40\,E,\quad S=\mathrm{clip}\!\Big(\tfrac{\ln(n/15)}{\ln(200/15)},0,1\Big),\ \ C=\min(\mathrm{occ}_A,\mathrm{occ}_B),\ \ E=1-\tfrac{p_{90}}{2}.
\]
- \(S\): logarithmic support, saturating at 200 unique inliers ("a rounded reference near SIFT support≥15 p90 of 213.1"); it limits domination by LightGlue's larger counts.
- \(C\): the *weaker* image's foreground-grid occupancy; \(E\): tail quality from the 90th-percentile Sampson residual (2 px = the common threshold).
- All components lie in [0,1] and \(Q\in[0,1]\). **These are heuristic utility scores — not calibrated probabilities**; the weights are "provisional explicit grouped weighting" (60 % jointly for correlated support+coverage, 40 % residual), "not fitted or validated; test sensitivity before claims" (config rationale).

### 4.3 Decision hierarchy and conflict handling (`select_pair`)
```
for each candidate pair p:
    a = evaluate_branch(SIFT record);  b = evaluate_branch(LightGlue record)
    if neither eligible:                 -> REJECT            reason NEITHER_BRANCH_ELIGIBLE
    elif exactly one eligible:           -> that branch       reason ONLY_ELIGIBLE_BRANCH
    else (both eligible):
        gap = Q_sift - Q_lightglue
        if |gap| > 1e-12:                -> higher Q          reason HIGHER_QUALITY_SCORE
        else (numerical tie):            -> larger unique inliers, then larger min coverage,
                                            then smaller p90, then branch name   reason NUMERICAL_TIE
```
Raw matcher scores, image quality, retrieval similarity, runtime and ring context are **not** added to \(Q\); they are preserved for diagnostics. No branch is preferred for cost. There is **no connectivity-aware rule**: a pair is accepted or rejected independently of whether it bridges image-graph components, and the 3,626 recovery pairs are never used to repair connectivity.

### 4.4 Strategies: supported, deferred, selected
| Strategy | Status | Count in full run |
|---|---|---:|
| SIFT | implemented | 29 |
| LEARNED | implemented | 750 |
| REJECT | implemented | 155 |
| UNION (verified union with spatial tolerance) | **deferred — not implemented** | 0 |
| INTERSECTION | **deferred — not implemented** | 0 |
The original specification lists five strategies (A SIFT, B learned, C union, D intersection, E reject); the prototype is a **reduced scope** (`LEVEL_9_RULES.md`: "do not claim full fusion"). Union/intersection would need detector-coordinate association at both endpoints, global identity decisions, conflict resolution, deduplication and re-verification.

### 4.5 Unified feature layout and index mapping
Per image, the **hybrid layout** is one immutable array: all SIFT keypoints first (indices \(0..n_S-1\)), then all SuperPoint keypoints offset by \(n_S\) (`build_layout`, `map_native_indices`). A SIFT-selected pair is mapped with offset 0; a LEARNED pair with each image's own SIFT count as offset. The mapper validates bounds, one-to-one mapping, and that mapped coordinates equal the verified original coordinates. **No cross-detector identity is established**: a SIFT keypoint and a SuperPoint keypoint at the same location are different features; hence tracks from the two detectors are never merged ("track fragmentation concern").

## 5. Actual implementation workflow
1. **9.1 analysis** (`verify_level9_inputs.py`): check 4,155 data files, summarise branch cohorts (estimated, support ≥15), correlations and graph sweeps (`selector-analysis-20261218-202854-281052`).
2. **9.2 design** (`test_level9_selector.py`): 50 synthetic checks of gates, score, ties, layouts; writes `selector-design-…` (two byte-identical runs exist: `…204149-419008`, `…204219-076432`; the second is pinned).
3. **9.3 pilot** (`run_level9_selector_pilot.py`): 16 diagnostic pairs from the Level 8 pilot (`selector-pilot-20261218-205231-140668`).
4. **9.4 full** (`run_level9_selector_full.py`): all 934 pairs → decisions, three export groups, 96 layouts (`selector-full-20261218-210013-306417`).
5. **9.5 audit** (`verify_level9_checkpoint.py`): independent re-implementation of gates, scores and graph metrics (`selector-audit-20261218-211247-319450`).
Level 9 never writes COLMAP databases, trains models or fuses detectors.

## 6. Scripts and modules
| File | Responsibility |
|---|---|
| `src/aakriti/selector.py` | gates, score, decision, layout, index mapping, geometry re-indexing (275 lines) |
| `configs/level9_selector_v1.json` | policy parameters and recorded rationale (byte-identical copies in both design runs) |
| `scripts/verify_level9_inputs.py` | 9.1 analysis, pins Level 8 |
| `scripts/test_level9_selector.py` | 9.2 synthetic tests (50 checks) and design run |
| `scripts/run_level9_selector_pilot.py` | 9.3 pilot export/readback |
| `scripts/run_level9_selector_full.py` | 9.4 full run, three export groups, graph comparison |
| `scripts/verify_level9_checkpoint.py` | 9.5 independent audit |

## 7. Parameters and documented rationale (`configs/level9_selector_v1.json`)
| Parameter | Value | Documented rationale (verbatim idea) |
|---|---|---|
| `minimum_unique_inliers` | 15 | "Inherited exploratory 15-inlier cutoff; all 64 near-zero-residual learned cases have fewer than 15. Not independently validated." |
| `minimum_unique_inlier_ratio` | 0.25 | "Conservative provisional screen… below observed support≥15 p10 of 0.46918 (SIFT) and 0.44451 (learned)" |
| `minimum_foreground_grid_occupancy` | 0.10 | "below observed p10 of 0.19505 and 0.175. Simultaneous gate survival is not yet measured." |
| `minimum_hull_coverage_exclusive` | 0 | require non-zero 2-D area at both endpoints |
| `maximum_common_residual_px` | 2.0 | the Level 7 common threshold; p90 as tail measure; "no lower residual cutoff" |
| F-rank tolerances | 1e-6, 1e-12 | inherited Level 7 geometry contract (validated as non-tunable) |
| `support_saturation_count` | 200 | "rounded reference near SIFT support≥15 p90 of 213.1" |
| Weights (support / coverage / residual) | 0.35 / 0.25 / 0.40 | "provisional engineering choices… not fitted or validated; test sensitivity before claims" |
| `tie_epsilon` | 1e-12 | numerical tie |
| Warning thresholds | boundary 0.15; near-duplicate > 0 | "soft warning near the learned p90 0.14257" |
| Deferred | UNION, INTERSECTION | "until association, conflict resolution and re-verification are implemented" |
Calibration data (Level 9.1): for estimated pairs with ≥15 unique inliers — SIFT (n=170) vs learned (n=782): unique inliers p10/median/p90 17/38/213.1 vs 31/525.5/1443.5; inlier ratio median 0.667 vs 0.615; p90 residual median 0.998 vs 1.679 px; weaker-endpoint occupancy median 0.361 vs 0.687 [D, `LEVEL_9_RULES.md`]. Spearman correlations among support/ratio/occupancy are high (e.g. learned support vs occupancy ρ = 0.958), which is why the score does not sum all metrics.

## 8. Experimental results
### 8.1 Pilot (16 pairs; `selector-pilot-…205231-140668`) [R]
Strategies SIFT 3 / LEARNED 3 / REJECT 10; exports: SIFT baseline 3 pairs (2,034 unique inliers), learned baseline 6 pairs (8,424), hybrid 6 pairs (3,763). The pilot is a deliberately edge-case sample (strong, weak, near-zero, no-model, zero-match pairs), not representative.

### 8.2 Full run (`selector-full-20261218-210013-306417`) [R]
| Quantity | Value |
|---|---|
| Decisions | LEARNED 750, SIFT 29, REJECT 155 (sum 934) |
| Reason codes | `ONLY_ELIGIBLE_BRANCH` 611 (all LEARNED); `HIGHER_QUALITY_SCORE` 168 (LEARNED 139, SIFT 29); `NEITHER_BRANCH_ELIGIBLE` 155; `NUMERICAL_TIE` 0 |
| Eligibility overlap | both 168; learned-only 611; SIFT-only **0**; neither 155 |
| Share of both-eligible pairs won by SIFT [C] | 29/168 = 17.3 % |
| Ring-pair decisions (SIFT/LEARNED/REJECT) | bottom–top 0/88/54; bottom–mid 0/211/67; mid–top 14/189/23; mid–mid 7/91/1; bottom–bottom 4/95/6; top–top 4/76/4 |
| Reject rate [C] (rejects / candidates) | bottom–top 38.0 %; bottom–mid 24.1 %; mid–top 10.2 %; bottom–bottom 5.7 %; top–top 4.8 %; mid–mid 1.0 % |
| Recovery pairs preserved | 3,626 (never matched or used) |

Most frequent rejection-reason occurrences (both branches, from `decisions.json`; one pair can carry several reasons): insufficient unique inliers 916, low foreground occupancy 368, no valid F 335, high boundary risk (warning) 326.

### 8.3 Graph comparison (`graph_metrics.csv`) [R]
| Graph | Pairs | Components | Largest | Isolated | Cross-ring edges | Bridges / articulation | Degree min/median/max |
|---|---:|---:|---:|---:|---:|---|---|
| Candidate | 934 | 1 | 96 | 0 | 646 | 0 / 0 | 15 / 18 / 29 |
| SIFT baseline | 168 | 7 | 80 | 5 | 92 | 11 / 11 | 0 / 4 / 7 |
| Learned baseline | 779 | 1 | 96 | 0 | 502 | 0 / 0 | 6 / 16 / 26 |
| **Hybrid** | **779** | **1** | **96** | **0** | **502** | 0 / 0 | 6 / 16 / 26 |
Unique inliers: SIFT 14,493; learned 498,659; hybrid 454,013 (`support_statistics.json`: median per pair 39 / 536 / 472; p90 215.3 / 1,446.2 / 1,284.2).

### 8.4 Why SIFT or LEARNED was chosen (calculated from `decisions.csv`) [C]
| Group | n | Mean \(Q_{SIFT}\) | Mean \(Q_{LG}\) | Σ SIFT unique inliers | Σ LightGlue unique inliers |
|---|---:|---:|---:|---:|---:|
| SIFT chosen | 29 | 0.7185 | 0.6663 | 8,128 | 52,774 |
| LEARNED chosen, both eligible | 139 | 0.4036 | 0.6372 | 6,365 | 175,037 |
- In the 29 SIFT-chosen pairs the mean score gap is only 0.052, while LightGlue has 6.5× more unique inliers (52,774/8,128). Check: 52,774 − 8,128 = 44,646 = 498,659 − 454,013, i.e. **the whole inlier-count difference between learned and hybrid comes from these 29 substitutions**.
- [I] Because \(S\) saturates at 200 inliers and \(E\) rewards low \(p_{90}\) residual (which favours SIFT's tighter, smaller inlier sets) and \(C\) is bounded, pairs with ≥200 inliers on both branches compete mainly on residual and coverage. Whether the substitution helped or hurt reconstruction was **not tested**.
- SIFT was chosen in 0 of the 142 bottom–top and 0 of the 278 bottom–mid candidates; all its 29 selections are mid–top (14), mid–mid (7), bottom–bottom (4), top–top (4).

### 8.5 Pre-selector sensitivity of graph connectivity (`selector-analysis-…/graph_sensitivity.csv`, 48 rows) [R]
| Support threshold | SIFT edges / components / largest / isolated | Learned edges / components |
|---:|---|---|
| ≥ 8 | 624 / 1 / 96 / 0 | 860 / 1 |
| ≥ 12 | 211 / 3 / 94 / 2 | 812 / 1 |
| ≥ 15 | 170 / 6 / 91 / 5 | 782 / 1 |
| ≥ 20 | 140 / 14 / 56 / 9 | 755 / 1 |
| ≥ 30 | 101 / 25 / 46 / 17 | 708 / 1 |
| ≥ 50 | 75 / 42 / 31 / 32 | 665 / 1 |
| ≥ 100 | 42 / 64 / 17 / 53 | 608 / 1 |
Also at support ≥15: raising the ratio gate to 0.5 gives SIFT 144 edges / 13 components and learned 629 edges / 1 component; raising foreground occupancy to 0.1 / 0.2 / 0.3 / 0.5 gives SIFT 7 / 12 / 19 / 55 components and learned stays at 1 component (779 / 678 / 596 / 510 edges). **This is the only sensitivity evidence**: it varies the gate thresholds on raw graphs, not the score weights or saturation, and it does not re-run selector decisions or reconstruction.

## 9. Significant observations and research findings
1. **[V]** The selector is deterministic, auditable and applies identical gates to both branches; it rejects 155 pairs (16.6 % [C]) and provides explicit reasons.
2. **[V]** The hybrid accepted set equals the learned accepted set (779 pairs, identical connectivity), because **no pair was eligible only for SIFT**; the selector therefore acted as a *filter plus tie-breaker* — 611 pairs are accepted only because the learned branch was eligible, and only 168 pairs ever had a genuine choice.
3. **[V]** Hybrid differs from learned only in which branch supplies the correspondences of 29 pairs (3.7 % of accepted pairs [C = 29/779]); inliers drop by 8.95 % [C = 1 − 454,013/498,659].
4. **[O]** SIFT-only reconstruction is fragmented (7 components, 5 isolated images) at every support threshold ≥12, whereas the learned graph stays connected up to ≥100 inliers (608 edges): the learned branch's connectivity is robust to the gate, SIFT's is not.
5. **[O]** 127 of the 155 rejected pairs involve the bottom ring; the selector rejects the hardest cross-ring pairs most often. Whether those pairs were truly unusable (vs. rejected by provisional gates) is unknown.
6. **[I]** The selector contains no safeguard that protects connectivity; the connected learned/hybrid graph is a property of the data (LightGlue's wide coverage), not of the selector design.
7. **Downstream (Levels 11–12, outside this level) [D]:** hybrid and learned both register 96/96 images; hybrid vs learned differs by +1.38 % points, −1.60 % mean reprojection error, −2.84 % distinct-view support, +103 % radius-outlier flags — small, mixed in sign, single run. **Hybrid superiority is not established.**
8. **Evidence for the approach:** feasibility and integrity (a reproducible per-pair policy; audited index mapping; complete reconstruction from the hybrid exports). **Evidence against / not supporting a benefit:** no SIFT-only-eligible pairs; the SIFT substitutions reduce support; no ablation; mixed downstream metrics.
9. **Rule-based vs ML:** the selector is *not* a trained classifier; lightweight ML training is **postponed** because no independent labels (poses, correspondences) exist and a single object cannot support an object-level train/test split.

## 10. Output artifacts and downstream dependencies
| Artifact | Location | Content | Used by |
|---|---|---|---|
| Decisions | `selector-full-…/decisions.csv`, `decisions.json` | per-pair strategy, reason, scores, eligibility, rejection reasons, warnings | audit, analysis |
| Exports | `…/{hybrid,learned_baseline,sift_baseline}/<pair_id>.npz` (779 / 779 / 168) | unified or native matches, coordinates, residuals, F | **Level 10** |
| Layouts | `…/layouts/<image_id>.npz` (96) | `xy` (n_S+n_L, 2), counts | Level 10 |
| Manifests | `correspondence_manifest.csv` (1,726 rows), `layout_manifest.csv` (96) | hashes | Level 10 verification |
| Graph/analysis | `graph_metrics.csv/.json`, `eligibility_overlap.json`, `support_statistics.json`, `ring_strategy_counts.json` | evaluation | Level 10–12 comparison |
| Config | `configs/level9_selector_v1.json` | policy | provenance |

## 11. Verification and checkpoint status
- 9.2: 50 synthetic checks PASS; 9.3: PASS (pilot readback); 9.4: PASS; **9.5 independent audit PASS** (`selector-audit-20261218-211247-319450`): 192 feature archives, 96 layouts, 1,726 exports, 1,868 matching and 1,868 geometry archives, 3,950 source hashes; pilot/full agreement for 16 decisions, 27 layouts, 15 exports.
- The audit independently re-implements gates, scores and graph metrics; auditor SHA `d9d43e83…8738`; summary SHA `0413a805…1ce61`.
- Status lines: union/intersection deferred; final policy sensitivity pending; mask and matching visual approval pending; camera poses and reconstruction accuracy not established.
- Doc inconsistencies: `LEVEL_9_3_PILOT.md`, `LEVEL_9_4_FULL.md` still read "execution pending"; the two `selector-design` runs are byte-identical duplicates.

## 12. Challenges and limitations
1. **Provisional thresholds and weights** from one object; weights, saturation (200) and gates were not tuned or validated; rationale is explicitly "not independently validated".
2. **No score sensitivity or ablation.** The only sweep (§8.5) varies gates on raw graphs; no experiment varies \(Q\)'s weights, replaces the selector with random/always-learned choices, or measures per-pair downstream effects.
3. **No labels or ground truth**, hence no estimate of the selector's error rate; heuristic scores are not calibrated probabilities and are not comparable across branches beyond this common definition.
4. **Reduced strategy set:** union and intersection (specification options C, D) are not implemented.
5. **Feature identity/track fragmentation:** SIFT and SuperPoint keypoints are never associated; tracks cannot link detectors, so hybrid models may fragment tracks (not measured directly).
6. **Gates are branch-agnostic and partly correlated** (support/coverage), and share the same Level 7 residual definition; a pair rejected by both branches because of mask-dependent occupancy is lost.
7. **Dependence on upstream choices:** USAC_MAGSAC 2 px, 4,096 caps, provisional masks, candidate pairs.
8. **Generalisation unknown:** single object; thresholds calibrated on its percentile statistics.
9. **Technical integration ≠ scientific improvement:** the audited selector demonstrates a working per-pair policy, not that it improves reconstruction accuracy.

## 13. Viva questions
1. **Why select correspondences per pair instead of using one matcher?** Because the branches have complementary failure patterns (SIFT fails on 27.5 % of pairs, LightGlue on 1.7 %), and a per-pair rule with explicit rejection could use the better set or drop unreliable pairs. Whether this improves reconstruction is a research question that the data do not answer.
2. **Is the selector learned?** No. It is a deterministic rule-based policy (gates + weighted utility score); lightweight ML was postponed because no independent labels exist.
3. **Explain the eligibility gates.** A branch must have a valid rank-2 F, ≥15 unique inliers, inlier ratio ≥0.25, weaker-endpoint foreground occupancy ≥0.10, non-degenerate hull coverage and p90 Sampson ≤2 px; missing mandatory values reject.
4. **Write the score and explain each term.** \(Q=0.35S+0.25C+0.40E\): log-support saturating at 200 inliers, minimum foreground occupancy, and \(1-p_{90}/2\) residual quality; all heuristic, not probabilities.
5. **How are conflicts resolved?** If neither branch is eligible → REJECT; one eligible → that branch; both → higher \(Q\) (tie within 1e-12 → more inliers, more coverage, lower p90, then branch name).
6. **Which strategies were actually used?** SIFT 29, LEARNED 750, REJECT 155. UNION and INTERSECTION are deferred and were never executed.
7. **Why is the hybrid graph identical to the learned graph?** No pair was eligible for SIFT only, so every accepted pair was learned-eligible; hybrid only swaps the correspondence source in 29 pairs.
8. **Why was SIFT chosen in 29 pairs even though LightGlue had many more inliers?** The score saturates support at 200 inliers and weights residual quality 40 %, and SIFT's tighter residuals gave it slightly higher \(Q\) (mean 0.719 vs 0.666); whether this is beneficial was not tested.
9. **How do you keep feature indices consistent in the hybrid?** One immutable layout per image: SIFT keypoints first, SuperPoint keypoints offset by the SIFT count; indices are validated against the verified coordinates. No cross-detector association is attempted, so tracks can fragment.
10. **What safeguards protect graph connectivity?** None in the decision rule; connectivity is only measured afterwards (learned/hybrid 1 component; SIFT 7). Recovery pairs are preserved but unused.
11. **What evidence supports the selector, and what contradicts or limits it?** Supports: determinism, audit PASS, complete hybrid reconstruction. Limits: hybrid = learned graph, 8.95 % fewer inliers, mixed downstream differences, no ablation or calibration; hybrid superiority is not established.
12. **How would you validate the selector properly?** With reference poses or correspondences as labels, per-pair attribution/ablation (always-learned, random, threshold/weight sweeps), repeated runs for variance, and multiple objects.

## 14. Evidence references
`src/aakriti/selector.py`; `configs/level9_selector_v1.json`; `scripts/{verify_level9_inputs,test_level9_selector,run_level9_selector_pilot,run_level9_selector_full,verify_level9_checkpoint}.py`; `docs/LEVEL_9.md`, `LEVEL_9_RULES.md`, `LEVEL_9_3_PILOT.md`, `LEVEL_9_4_FULL.md`, `LEVEL_9_5_CHECKPOINT.md`, `LEVEL_9_RUN.md`, `docs/Aakriti-Handoff.md` §6, `STATUS.md` (Level 9 Checkpoint); `runs/selector-{analysis-20261218-202854-281052, design-20261218-204149-419008, design-20261218-204219-076432, pilot-20261218-205231-140668, full-20261218-210013-306417, audit-20261218-211247-319450}` (`graph_metrics.csv`, `support_statistics.json`, `eligibility_overlap.json`, `decisions.csv`, `graph_sensitivity.csv`, pilot `summary.json` read); `defense/04_RESEARCH_FINDINGS.md` §6, `defense/05_LIMITATIONS.md` §5, `defense/PROJECT_AUDIT.md`.
