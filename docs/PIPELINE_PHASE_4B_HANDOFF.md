# Aakriti Phase 4B handoff — Generalized Level 10

Phase 4B will integrate the verified Level 9 correspondence evidence into separate Karuwa S01 COLMAP databases. The [Phase 4A closure](PIPELINE_PHASE_4A_CLOSURE.md) records the completed real experiment. Level 10 implementation and database creation are pending.

## Registered sources

Resolve these roles through current `PASSED` attempt 1 records in `runs/karuwa/s01/pipeline_state.json`, retaining the `multi_object_v1/karuwa/s01/real` identity. Recheck lineage, the named Level 9 pilot approval, and the registered SHA-256 values before use.

| Artifact | Project-relative path | SHA-256 |
| --- | --- | --- |
| Basis | `runs/karuwa/s01/l09_selector-20261220-161004-884475/basis.json` | `06adc72470f99ff427f06210fe2a968f05f94b39842272ab33d20cfc2c17c25d` |
| Full summary | `runs/karuwa/s01/l09_selector-20261220-161004-884475/summary.json` | `3e4ea66ee5f32e68afcda5555c12fc1dc4de08c414d92cdde39dd9b167f24e88` |
| Decisions | `runs/karuwa/s01/l09_selector-20261220-161004-884475/decisions.json` | `bbf6c99f0312533757cb834405e251a587ed8f9d00c194ea330514bd049cee1a` |
| Layout manifest | `runs/karuwa/s01/l09_selector-20261220-161004-884475/layout_manifest.csv` | `1f6cca1593f55a8b12f2a99183950f2427d08c46c2a98b1a01e968c19b01f3f4` |
| Correspondence manifest | `runs/karuwa/s01/l09_selector-20261220-161004-884475/correspondence_manifest.csv` | `a1ddb8564670071919b2889f1abd0062a9e8bd7fccaafa68b7a82c49090da246` |
| Independent audit | `runs/karuwa/s01/l09_selector_verify-20261220-161058-523773/selector_audit.json` | `dceb29d67b06ac92252d8117e62124ea020f28cb94d78cf1ea7a098a5c6c8b15` |
| Recovery pool | `runs/karuwa/s01/l09_selector-20261220-161004-884475/recovery_pairs.csv` | `55b1cdc4a0f9572451fa36cbf6ac84916201ea41283f87fe6a657bb9c8e8bc17` |

Resolve all per-pair and per-image NPZ files through the manifests and artifact roles. The layout manifest pins working PNGs, image IDs, dimensions, native SIFT and learned coordinates and the unified concatenation. The approved image and mask lineage is rooted in `runs/karuwa/s01/l03_inputs-20261220-115434-336210/input_manifest.csv`. The current operator configuration is `configs/pipeline/karuwa_s01_phase4a.json`, with normalized SHA-256 `a3d5606363cc1d435b339025eec71cfad85747467feeae778e8fb052d1ead667`. Prepare a separate Phase 4B configuration and identify the actual local COLMAP and PyCOLMAP versions and API before implementing the pilot.

## Import and verification requirements

1. Use the frozen [Buddha Level 10 handoff](LEVEL_10_HANDOFF.md) and importers as reference for compatibility checks. Pilot the local schema and mapper-cache behavior before full import. Include native and unified index cases, endpoint orientation, the Mid–Top bridge, and rejected-pair exclusion.
2. Build distinct databases for SIFT, learned and hybrid. Use stable image IDs and 28 registered layout entries as the Karuwa input count. The SIFT database has 44 eligible two-view entries and five isolated views. The learned and hybrid databases each have 146 eligible entries. Import the SIFT and learned `matches` arrays in their corresponding native coordinate rows and hybrid `matches` in unified layout rows. Validate bounds and selected coordinates using each database's own keypoint layout.
3. Bind two-view pairs to stable endpoint/image order. If the database order reverses an archive, swap match columns and transpose F. Select and document the pixel-center convention and transform F consistently. The frozen importer used a +0.5 shift in both image axes and transformed F by the inverse-transpose on the left and inverse on the right. The reference used verified two-view geometry with `UNCALIBRATED` configuration and provisional per-image `SIMPLE_RADIAL` intrinsics initialized at `1.2 * max(width, height)`. Confirm these conventions and the enum against the local API. Avoid fabricated descriptors, calibration, poses and raw correspondences.
4. Independently read back database identities and dimensions, image files, keypoints, pair IDs, verified match rows, configuration and F. Check SQLite integrity, mapper-cache visibility, native/unified index correctness and pilot/full consistency. Keep isolated images in the audit even if a mapper cache omits them. Preserve separate database hashes, provenance, the independent reports and immutable research records.

Learned and hybrid carry the same accepted pair set and pairwise geometry for Karuwa, while their keypoint index spaces differ. The single bridge `TOP-007/MID-010` has 18 learned inliers and `HIGH_BOUNDARY_RISK`. Retain it exactly as selected and verify its database representation. `MID-008/TOP-008` is rejected and its LightGlue `F_ESTIMATION_ERROR` remains in source evidence. Preserve all 60 inactive recovery pairs. Database compatibility and graph connectivity leave camera registration and reconstruction quality to subsequent stages.
