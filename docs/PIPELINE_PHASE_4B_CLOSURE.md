# Aakriti Phase 4B closure — Karuwa S01 Level 10

Generalized COLMAP database integration completed on 20 December 2026 for real experiment `multi_object_v1/karuwa/s01`. See the [Phase 4B runbook](PIPELINE_PHASE_4B.md) and [Phase 4C handoff](PIPELINE_PHASE_4C_HANDOFF.md).

## State, approval, and audit scope

All four attempts are current and `PASSED` in `runs/karuwa/s01/pipeline_state.json`.

| Stage | Attempt | Registered directory under `runs/karuwa/s01/` | Files rehashed |
| --- | ---: | --- | ---: |
| `l10_database_pilot` | 1 | `l10_database_pilot-20261220-164023-371247/` | 11 |
| `l10_database_pilot_verify` | 1 | `l10_database_pilot_verify-20261220-164036-986304/` | 2 |
| `l10_database` | 1 | `l10_database-20261220-164840-459572/` | 11 |
| `l10_database_verify` | 1 | `l10_database_verify-20261220-164858-952297/` | 2 |

Ramesh Oli approved the pilot verifier at 16:48:24 Nepal time on 20 December 2026. The approval digest `9121b6a8dc599701db4b74270111f0d0861f4af8e381995987f4217f1c5de4ae` matches the verifier's registered outputs. The full attempt references the exact approved pilot attempts, and both independent audits match the same import basis and environment.

The administrative check independently rehashed all **26 registered files**, including six database files. It checked SQLite integrity and foreign keys through read-only connections, compared imported image names, coordinate rows, active indices and F matrices with Level 9 archives, and rebuilt the full graph for each branch from SQL rows. The full summaries agree with the independent audit. Recorded cache inventories equal the graphs' active endpoint sets. The five research snapshots in `results/multi_object_v1/karuwa/s01/real/` parsed successfully with matching identities and artifact manifests. The four passed snapshots match current state digests. The historical `l10_database_pilot_verify-a01-needs_approval.json` remains separate.

## Pilot subset provenance

`pilot_subset: null` is the intentional pilot-scope value in the writer and independent pilot audit. The comparison only has a result once a full database exists. The registered `import_plan.json` and `image_manifest.csv` in the pilot directory explicitly store its eight images, stable IDs, branch-specific pair scope and diagnostic reasons. The full state references the approved pilot plan, and the full audit records `pilot_subset: "PASS"`. The closure check independently matched every pilot image, camera, rig, frame, frame-data, keypoint and two-view row to its full counterpart in all three databases. It also confirmed equal import basis and compatibility records.

## Verified full results

| Database | Images | Keypoints | Pairs | Pairwise inliers | Components | Isolated images | Cache images | Bridges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SIFT | 28 | 75,750 | 44 | 1,226 | 9 | 5 | 23 | 5 |
| Learned | 28 | 77,894 | 146 | 43,393 | 1 | 0 | 28 | 1 |
| Hybrid | 28 | 153,644 | 146 | 43,393 | 1 | 0 | 28 | 1 |

All pair memberships, correspondence and graph totals reconcile with Level 9. SIFT component sizes are 11, 5, 5, 2, 1, 1, 1, 1 and 1. Learned and hybrid each cover all 28 images with the same geometry in distinct keypoint index spaces. Totals across the three databases are 84 image rows, 336 verified two-view rows and 88,012 pairwise inliers. These are per-database and per-pair counts.

- `TOP-007/MID-010` remains the single learned and hybrid bridge with exactly 18 inliers in each database. The `HIGH_BOUNDARY_RISK` warning remains in the import diagnostics and upstream decision.
- `MID-008/TOP-008` has no two-view entry in any of the three databases. Its upstream LightGlue `F_ESTIMATION_ERROR` remains recorded.
- All 60 recovery pairs remain inactive and absent from the database pair sets. The Level 9, pilot and full recovery CSVs are byte-identical with SHA-256 `55b1cdc4a0f9572451fa36cbf6ac84916201ea41283f87fe6a657bb9c8e8bc17`.

The [administrative inventory](../baseline_protection/authorized_additions/phase4b-closure.json) carries forward prior authorizations and both historical deletions. The audited databases are ready as inputs to a future Phase 4C experiment. Intrinsics are provisional, cross-ring geometry depends on one learned bridge, and camera registration, accuracy, metric scale and completeness remain unverified.
