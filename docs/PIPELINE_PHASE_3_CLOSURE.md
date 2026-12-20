# Aakriti Pipeline Phase 3 closure

Phase 3 generalized Levels 4–8 and completed the real Karuwa S01 experiment on 20 December 2026. The implementation is commit `6d62493` on `pipeline-generalization`. This closure records the existing experiment and its verification evidence. The [implementation runbook](PIPELINE_PHASE_3.md) describes the stage APIs. The [Phase 4 handoff](PIPELINE_PHASE_4_HANDOFF.md) pins the Karuwa inputs for Levels 9–12.

## Completed implementation and experiment

| Level | Implemented and verified on Karuwa S01 |
| --- | --- |
| 4 | Masked SIFT extraction and archive verification across 28 views, with a 4,096-feature cap and spatial and boundary diagnostics |
| 5 | Masked SuperPoint pilot and full extraction with verified model provenance and genuine CUDA inference. Four capture groups participated in the pilot. |
| 6 | SIFT BFMatcher with L2 and Lowe ratio 0.75, and SuperPoint–LightGlue with filter threshold 0.1. Each branch completed all 318 candidate matches with zero execution failures. LightGlue returned four successful empty archives. |
| 7 | Pilot estimator sweep and full USAC_MAGSAC at 2.0 working-image pixels, confidence 0.999, 10,000 iterations, seed 42 and one CPU thread. Both branches retain model, residual, inlier and estimation-status evidence. |
| 8 | Quality evidence and independent reconstruction of the tables from pinned inputs. The full run produced 636 branch records with 215 fields and 318 paired records with 410 fields. |

The live state at `runs/karuwa/s01/pipeline_state.json` records all 18 Level 4–8 stages as `PASSED` at attempt 1. The four Phase 3 pilot verifiers have human approvals. SuperPoint and LightGlue record actual inference on an RTX 4050 Laptop GPU with Torch 2.9.1+cu126 and CUDA 12.6. Their pilot/full compatibility checks cover effective settings, checkpoint hashes, source revision and environment.

All 60 recovery pairs remain inactive. The candidate stage, full matching stage and full pair-quality stage carry byte-identical `recovery_pairs.csv` files with SHA-256 `55b1cdc4a0f9572451fa36cbf6ac84916201ea41283f87fe6a657bb9c8e8bc17`.

### Verification scope

- Independent artifact check during closure reread and rehashed every output at its registered path in the current Karuwa state. All 2,169 Phase 3 artifact SHA-256 hashes matched. The complete Levels 1–8 state contained 2,426 registered outputs, also with zero hash mismatches.
- All 39 historical JSON snapshots under `results/multi_object_v1/karuwa/s01/real/` parsed successfully. They include 33 `PASSED` and six historical `NEEDS_APPROVAL` snapshots. This is a readability check of those export files themselves. Artifact hash verification used the registered run artifacts directly.
- The Level 7 and Level 8 verifier outputs are `runs/karuwa/s01/l07_geometry_verify-20261220-134056-443309/geometry_audit.json` and `runs/karuwa/s01/l08_pair_quality_verify-20261220-135105-262568/quality_audit.json`. They verify the pipeline evidence and data contracts. Reconstruction accuracy remains unverified because Karuwa has no verified camera poses, sparse model, metric calibration or ground-truth geometry at this checkpoint.

## Findings and limitations

| Branch | Unique geometric inliers | Pairs with ≥15 unique inliers | Estimated / insufficient / no model / F estimation error |
| --- | ---: | ---: | --- |
| SIFT | 2,804 | 44 | 213 / 20 / 85 / 0 |
| LightGlue | 43,898 | 147 | 202 / 92 / 23 / 1 |

Level 3's 318-edge candidate graph is connected with no bridges. Geometric support is much more uneven. At the exploratory screen of at least 15 unique inliers, SIFT has nine components across 28 views and only one cross-group link, between Extra and Top. LightGlue connects all 28 views, but cross-group support concentrates in Bottom–Mid (63 edges) and Extra–Top (9). Only one edge links Mid to Top. Bottom–Top, Bottom–Extra and Mid–Extra each have zero qualifying edges. Removing the sole bridge `TOP-007/MID-010` separates Bottom/Mid from Top/Extra. The bridge has 8 SIFT and 18 LightGlue unique inliers. Its status is `ESTIMATED` on both branches. The 15-inlier screen is for connectivity diagnosis. Level 9 acceptance remains open.

Retain LightGlue's `MID-008/TOP-008` record, which has eight raw matches, `F_ESTIMATION_ERROR` and zero unique inliers. This is an observed geometry estimator outcome from an otherwise successfully executed matching run. Keep the error record and archive in any later diagnostics.

The pilot reviews identified specular reflections, smooth metallic regions, boundary risk, illumination change and extreme overhead-to-side viewpoints. The geometry review identified visually incorrect Extra-to-Bottom inliers even with a high ratio and near-zero residual, as well as plausible spout correspondences rejected by the estimator. These observations limit the interpretation of support counts and residuals. Operator approval covered the baseline experiment and all views were retained.

## Baseline protection and authorization

The pre-documentation final [verification report](../baseline_protection/reports/baseline-verification-20261220-141942-662582.json) passed against the frozen `buddha-baseline-20261220-023303` manifest and the [verified inventory](../baseline_protection/authorized_additions/phase3-verified.json). It records 8,941 protected records, 8,939 files rehashed, two authorized deletions, 2,566 authorized additions and zero unexpected integrity discrepancies.

The authorization chain keeps the [initial Phase 3 inventory](../baseline_protection/authorized_additions/phase3-final.json), [review corrections](../baseline_protection/authorized_additions/phase3-review-corrections.json), [geometry review image authorization](../baseline_protection/authorized_additions/phase3-closure.json) and [verified inventory](../baseline_protection/authorized_additions/phase3-verified.json). The geometry review authorization lists the four individual JPEGs. The verified inventory records the previous and reviewed digests for six implementation corrections. The reports in that chain retain the verification history, including failed checks before reconciliation.

The [administrative inventory](../baseline_protection/authorized_additions/phase3-administrative-closure.json) carries forward those authorizations and both historical deletions, and adds exactly this closure and the Phase 4 handoff. The post-documentation verification uses that inventory against the same frozen manifest.
