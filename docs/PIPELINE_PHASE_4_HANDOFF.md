# Aakriti Pipeline Phase 4 handoff

Phase 4 covers generalized Levels 9–12 for pair selection, COLMAP database integration, sparse SfM and sparse quality assessment. Its input is the verified Karuwa S01 result from Phase 3 commit `6d62493`. This handoff defines the starting evidence and open checks. See the [Phase 3 closure](PIPELINE_PHASE_3_CLOSURE.md) for findings and verification scope.

## Pinned Karuwa S01 inputs

Use attempt 1 of the applicable passed stages in `runs/karuwa/s01/pipeline_state.json`. All paths below are project-relative. Resolve per-image and per-pair archive references from their manifests and check the artifact role, SHA-256 and session lineage in the state before use.

| State source | Exact path or run directory |
| --- | --- |
| `l01_catalog` | `runs/karuwa/s01/l01_catalog-20261220-052646-589365/aakriti.sqlite` |
| `l01_preprocessing` | `runs/karuwa/s01/l01_preprocessing-20261220-052551-890704/preprocessing_manifest.csv` |
| `l02_full_masks` | `runs/karuwa/s01/l02_full_masks-20261220-114540-494509/mask_manifest.csv` |
| `l02_mask_verification` | `runs/karuwa/s01/l02_mask_verification-20261220-114638-235964/mask_verification.json` and the human approval in state |
| `l03_inputs` | `runs/karuwa/s01/l03_inputs-20261220-115434-336210/input_manifest.csv`, the identity, working PNG, mask and dimension mapping |
| `l03_candidates` | `runs/karuwa/s01/l03_candidates-20261220-115440-432468/` containing `candidate_pairs.csv` and `recovery_pairs.csv` |
| `l03_graph` | `runs/karuwa/s01/l03_graph-20261220-115441-401915/` containing `candidate_graph.graphml`, `graph_summary.json` and `node_diagnostics.csv` |
| `l04_sift` | `runs/karuwa/s01/l04_sift-20261220-131219-285460/feature_manifest.csv` |
| `l05_superpoint` | `runs/karuwa/s01/l05_superpoint-20261220-131855-572733/feature_manifest.csv` |
| `l06_matching` | `runs/karuwa/s01/l06_matching-20261220-132643-851343/` containing `match_manifest.csv`, `matching_summary.json`, `selected_pairs.csv` and `recovery_pairs.csv` |
| `l06_matching_verify` | `runs/karuwa/s01/l06_matching_verify-20261220-132821-948394/matching_audit.json` |
| `l07_geometry` | `runs/karuwa/s01/l07_geometry-20261220-133828-765272/geometry_manifest.csv` with F/H, masks and residual archives |
| `l07_geometry_verify` | `runs/karuwa/s01/l07_geometry_verify-20261220-134056-443309/geometry_audit.json` |
| `l08_pair_quality` | `runs/karuwa/s01/l08_pair_quality-20261220-134944-765869/` containing `branch_features.{csv,json}`, `paired_features.{csv,json}`, `feature_schema.json`, `selected_pairs.csv` and `recovery_pairs.csv` |
| `l08_pair_quality_verify` | `runs/karuwa/s01/l08_pair_quality_verify-20261220-135105-262568/quality_audit.json` |

The research snapshots are under `results/multi_object_v1/karuwa/s01/real/`. Take current status and artifact hashes from state, and use the snapshots for historical parameters, measurements and review context.

### Configuration and approval dependencies

- The actual operator configs are `data/objects/karuwa/s01/operator_inputs/karuwa_s01.json` (Levels 1–4) and `data/objects/karuwa/s01/operator_inputs/karuwa_s01_phase3.json` (Levels 5–8). Their normalized configuration SHA-256 values in state are respectively `0173a0962246f6857e0349095449416e280fc44188a62bf304f64c9ca7214770` and `f13717f224abbde800c7d469f1f3a8b3c0d9b4d9f53e0c11c7f9f9ca3e18645f`.
- Both belong to experiment `multi_object_v1`, object `karuwa`, session `s01`, execution class `real`. There are six Bottom, eleven Mid, eight Top and three supplementary Extra views. The operator configuration declares filename order and an open Extra group. Rotation step is unset. Keep all 28 views and the approved mask lineage. Group order and filename order carry no calibrated angles.
- The Phase 3 config keeps `l02_pilot` and `l02_mask_verification` and records the four downstream pilot-verification gates for SuperPoint, matching, geometry and pair quality. The operator manifests are `data/objects/karuwa/s01/operator_inputs/superpoint_pilot.csv` and `data/objects/karuwa/s01/operator_inputs/geometry_diagnostic.csv`. The latter documents the overhead-to-side case reviewed in the geometry pilot.
- The Karuwa config has an empty `tools` map. Verify and record the local COLMAP launcher/version and PyCOLMAP API/version for the future integration before producing Phase 4 outputs. Historical Buddha notes list `C:/FINAL_YEAR_PROJECT/Tools/COLMAP/COLMAP.bat`, COLMAP 4.2.1 CUDA and PyCOLMAP 4.2.1 CPU as reference values. No Karuwa Level 9 policy or Level 10–12 tool configuration is pinned in Phase 3 state.

## Work for Levels 9–12

1. **Level 9, pair selection.** Generalize the deterministic selector and contract checks from `src/aakriti/selector.py` and the [Level 9 handoff](LEVEL_9_HANDOFF.md). `configs/level9_selector_v1.json` is a provisional Buddha-specific policy with Buddha artifact references. Establish an explicit Karuwa policy and provenance before using it. Retain SIFT, learned and hybrid comparison exports with separate branch evidence, decisions and rejection reasons. The historical strategies are `SIFT`, `LEARNED` and `REJECT`; cross-detector fusion remains deferred. Report graph connectivity after every gate, including the fate of `TOP-007/MID-010`, and preserve the unactivated recovery pool.
2. **Level 10, COLMAP database integration.** Read the [Level 10 handoff](LEVEL_10_HANDOFF.md) and frozen pilot/full importers. Use a pilot and independent readback before full imports. Keep three separate SIFT, learned and hybrid databases with stable image IDs and the appropriate native or unified keypoint indices. Verify orientation, F transposition for reversed pairs, and consistent pixel-center conversions. The historical prototype used per-image `SIMPLE_RADIAL` intrinsics starting at `1.2 * max(width, height)`. Treat this as a provisional reference to evaluate and record. Verify paths, dimensions, SQL integrity and mapper-cache compatibility.
3. **Level 11, sparse SfM.** After Level 10 readback, use separately hashed working copies of the audited databases with equivalent primary settings for branch comparison. Preserve mapper commands, logs, initialization and registration outcomes, sparse models and unsuccessful attempts. Report whether the selected graph actually yields registered views across capture groups and tracks across the bridge. See the [Level 11 handoff](LEVEL_11_HANDOFF.md).
4. **Level 12, sparse quality.** Use registered Level 11 models and their audit as upstream inputs. Report registration by group, camera and track statistics, reprojection errors with units and frame conventions, point distribution, branch comparisons and dense-readiness limitations. Report registration failures explicitly. Reprojection residuals and point count alone cannot establish metric accuracy or completeness. See the [Level 12 handoff](LEVEL_12_HANDOFF.md).

The exploratory support graph has a single cross-cluster bridge at `TOP-007/MID-010` with 8 SIFT and 18 LightGlue unique inliers. It is the only LightGlue Mid–Top edge at ≥15, and its loss disconnects Bottom/Mid from Top/Extra at that screen. The bridge has no automatic acceptance or override. Carry the LightGlue `MID-008/TOP-008` `F_ESTIMATION_ERROR` as an explicit status with its evidence. Retain all 60 recovery pairs inactive. Phase 4 starts from the existing Level 1–8 evidence.
