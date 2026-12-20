# Aakriti Phase 4A closure — Karuwa S01 Level 9

Real rule-based confidence-guided selection and independent verification passed on 20 December 2026 for `multi_object_v1/karuwa/s01`. The implementation used the approved generalized profile `aakriti-generalized-level9/v1`, inherited numerical policy `9.2-branch-selection-v1`, and the pinned Phase 3 evidence. See the [runbook](PIPELINE_PHASE_4A.md), [Karuwa status checkpoint](STATUS_KARUWA.md), and [Phase 4B handoff](PIPELINE_PHASE_4B_HANDOFF.md).

## Execution and approval evidence

The state file is `runs/karuwa/s01/pipeline_state.json`. All four entries below are real, current, and `PASSED` at attempt 1.

| Stage | Registered run directory | Files independently rehashed |
| --- | --- | ---: |
| `l09_selector_pilot` | `runs/karuwa/s01/l09_selector_pilot-20261220-150732-197847/` | 49 |
| `l09_selector_pilot_verify` | `runs/karuwa/s01/l09_selector_pilot_verify-20261220-150758-353107/` | 2 |
| `l09_selector` | `runs/karuwa/s01/l09_selector-20261220-161004-884475/` | 373 |
| `l09_selector_verify` | `runs/karuwa/s01/l09_selector_verify-20261220-161058-523773/` | 2 |

Ramesh oLI approved the pilot verifier on 20 December at 16:09:15 Nepal time. The approval covered 19 pilot decisions (5 learned, 0 SIFT, 14 rejected), 28 layouts, 12 correspondence archives, the Mid–Top bridge warning, the estimator-error rejection, and the inactive recovery pool. The approval digest matches the registered verifier outputs. The full run and audit use the same policy, configuration and evidence basis as the approved pilot.

The closure check reconciled the full `summary.json`, `decisions.json`, `layout_manifest.csv`, `correspondence_manifest.csv` and independent `selector_audit.json`. It rebuilt the four graphs from recorded pairs, checked 336 correspondence archives against their source geometry and per-image coordinates and index layouts, and reread all 28 registered layout archives. All 426 registered Level 9 artifact SHA-256 hashes matched across the four stages.

All five Level 9 snapshots under `results/multi_object_v1/karuwa/s01/real/` were parsed and their artifact manifests reconciled with state. The four passed snapshots match their current state digests. The historical `l09_selector_pilot_verify-a01-needs_approval.json` remains distinct from `l09_selector_pilot_verify-a01-passed.json`. The closure inventory pins all five snapshot hashes.

## Verified full results

The 28-image run evaluated 318 candidates and selected **146 LEARNED, 0 SIFT and 172 REJECT**. All 44 SIFT-eligible pairs were also learned-eligible.

| Graph / comparison | Pairs | Pairwise unique inliers | Components | Isolated views | Bridges | Articulation points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original candidate graph | 318 | — | 1 | 0 | 0 | 0 |
| SIFT baseline | 44 | 1,226 | 9 | 5 | 5 | 2 |
| Learned baseline | 146 | 43,393 | 1 | 0 | 1 | 2 |
| Hybrid | 146 | 43,393 | 1 | 0 | 1 | 2 |

The SIFT component sizes are 11, 5, 5, 2, 1, 1, 1, 1 and 1. Learned and hybrid each connect all 28 views. **Hybrid matches the learned baseline on Karuwa S01.** For every selected pair, both exports hold identical native keypoint indices, source rows, coordinates, residuals and F. The active match indices use native learned indices for the baseline and unified offsets for hybrid. Pairwise unique inlier totals count observations within each pair and can include the same feature in multiple pairs. They are not 3D point counts.

- `TOP-007/MID-010` is the sole bridge in both learned and hybrid graphs, and both endpoints are articulation points. LightGlue had 18 of 38 unique inliers, minimum foreground occupancy 0.20, median residual 0.311832 px and P90 1.420667 px. The boundary-risk fraction was 0.222222 and triggered `HIGH_BOUNDARY_RISK`. SIFT had eight inliers and missed the support gate. The policy selected LightGlue as the only eligible branch.
- `MID-008/TOP-008` rejected both branches. LightGlue preserved `F_ESTIMATION_ERROR` with eight unique matches and zero inliers. SIFT estimated F but had only eight inliers. Neither baseline nor hybrid exported correspondence evidence for this pair.
- All 60 recovery pairs are disjoint from the candidate decisions and remain inactive. The Level 9 recovery CSV is byte-identical to Level 3, with SHA-256 `55b1cdc4a0f9572451fa36cbf6ac84916201ea41283f87fe6a657bb9c8e8bc17`.

The results validate the selector and its export contracts on this session. Hybrid superiority is unestablished. Camera registration, reconstruction accuracy and surface completeness remain unverified. The single Mid–Top edge makes connectivity sensitive to its survival in the database and reconstruction.

## Baseline and project status

The [administrative authorization inventory](../baseline_protection/authorized_additions/phase4a-closure.json) extends the implementation inventory with the reviewed closure documents, runbook update and five existing Level 9 research snapshot hashes. It carries forward both prior authorized deletions. The frozen Buddha manifest remains authoritative. Its `STATUS.md` entry is byte-protected and the verifier does not recognize a protected-file modification allowlist. The Karuwa checkpoint therefore lives in [STATUS_KARUWA.md](STATUS_KARUWA.md).
