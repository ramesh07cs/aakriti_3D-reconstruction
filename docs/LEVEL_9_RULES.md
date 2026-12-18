# Level 9.2 — Provisional confidence-guided branch selector

Date: 18 December 2026. Buddha-S01.
Source analysis: `runs/selector-analysis-20261218-202854-281052`.
This is a design and synthetic-test checkpoint, not a real-data acceptance or reconstruction result.

## Empirical basis

Level 9.1 checked 4,155 data files, 1,868 branch records, 934 paired records and the 3,626 recovery pairs. For the branch-specific estimated/support>=15 cohorts:

| Measurement | SIFT p10 / median / p90 (n=170) | Learned p10 / median / p90 (n=782) |
|---|---|---|
| Unique inliers | 17 / 38 / 213.1 | 31 / 525.5 / 1443.5 |
| Inlier ratio | .46918 / .66667 / .87969 | .44451 / .61523 / .77656 |
| Median residual px | .18494 / .31521 / .47499 | .50984 / .7881 / .88626 |
| p90 residual px | .69185 / .99809 / 1.33 | 1.464 / 1.6789 / 1.7527 |
| Weaker-endpoint foreground occupancy | .19505 / .36131 / .66667 | .175 / .68734 / .92683 |

All 64 learned near-zero-median cases have support below 15. At support 15, the SIFT image graph has 170 edges, 6 components, largest 91; learned has 782 edges, one component, all 96 images. These are not final gate results, nor evidence of camera registration or metric accuracy.

Occupancy, entropy, hull and bbox are highly correlated. SIFT ratio-score medians are perfectly inversely correlated; SIFT support/ratio rho=.917, and learned support/foreground-occupancy rho=.958. Accordingly, the policy does not sum all metrics or use branch confidence values as equivalent probabilities. A shared score still rewards related support and coverage; their combined weight is explicitly limited. The cohort summaries do not measure same-pair advantages.

## Gates and scoring

1. Matching PASS, estimated valid F and inherited Level 7 singular-value ratio criteria.
2. Consistent counts and ratio; support >=15 and unique inlier ratio >=.25.
3. Minimum of both endpoint foreground grid occupancies >=.10; strictly positive convex-hull area at both endpoints.
4. Finite inlier median and p90, 0 <= median <= p90 <= 2 working pixels.
5. Missing or invalid mandatory fields cause explicit rejection; absent optional diagnostics yield warnings where relevant.

Support 15 is the inherited diagnostic reference. Ratio .25 and foreground occupancy .10 are deliberately conservative provisional probes below both branches' support>=15 p10 values. Positive hull area screens collinear/degenerate support, not general geometric degeneracy. Joint gate survival and reconstruction benefit have not been measured. No validation objects or independent correspondence labels exist.

When eligible, score Q = .35*S + .25*C + .40*E, where:
- S = clip(log(N/15) / log(200/15), 0, 1), saturating near the rounded SIFT p90 reference.
- C = min(foreground grid occupancy of image A, of image B).
- E = 1 - p90_Sampson_px / 2.

These are heuristic utility components in [0,1], not probabilities. Support is logarithmic and capped for fairness in scale, not to force selections. The weights are provisional engineering choices: 60% jointly for correlated support/coverage, 40% for the common residual measure. They are not learned or independently validated. Test alternative common gates/weight profiles and report sensitivity in 9.4. The residual is in-sample, and detector localization and support size can differ; low residual does not prove accurate reconstruction.

Both baseline branches use identical validity/adequacy rules. If neither eligible, REJECT; if exactly one, use it; if both, higher utility. At numerical ties (epsilon 1e-12) use larger support, larger coverage, lower p90, then alphabetical native branch name. Raw matcher scores, image quality, retrieval similarity, runtime, and ring context are not directly added to Q: preserve for diagnostics/future modeling. Cross-ring graph connectivity is assessed, not a reason to override a failed gate.

Boundary risk >.15, positive near-duplicates, homography warnings, near-zero residuals, nonfinite raw residuals, and native/common discrepancies are recorded as warnings. H support uses different residuals to F; absence of its dominance flag is not proof of non-degeneracy.

## COLMAP integration design and limitations

Keep one deterministic layout per image: original SIFT rows first, original SuperPoint rows second. SIFT indices unchanged; learned indices offset by that image's SIFT count. Never compare native indices across detectors. Verify all native indices, common-mask/estimation-index intersection, one-to-one mapping and original coordinates. Preserve native row identities and F in the original working-image coordinate system. The selector does not retune F or re-estimate models merely by remapping indices without moving points.

Level 9.3 must verify real archive mapping, counts, consistent global layout and saved provenance. Level 10 will handle COLMAP image/pair IDs, coordinate convention and any transformed model, camera intrinsics, geometry config and selected correspondence database read-back. Do not rerun a matcher that overwrites selected results. Separate detector features can produce fragmented tracks even when image graph is connected; check actual multi-view tracks and registration. This layout does not associate feature identities or produce union/intersection.

Supported prototype outcomes: SIFT, LEARNED, REJECT. Verified UNION and INTERSECTION explicitly deferred. This is a reduced strategy scope relative to the project specification; do not claim full fusion. Later fusion requires detector-coordinate association at both endpoints, global identity decisions, conflict resolution, correspondence deduplication and geometric re-verification. Full five-strategy selector and supervised ML training are postponed pending suitable evidence/time.

## Checkpoint

Files:
- configs/level9_selector_v1.json
- src/aakriti/selector.py
- scripts/test_level9_selector.py

Run from project root: `.\.venv\Scripts\python.exe scripts/test_level9_selector.py`.
Verifies the pinned Level 9.1 summary, its eight output files and Level 8 full summary. Writes a new selector-design run only after synthetic tests and data-pin checks pass. The tests do not execute any real candidate-pair selection. The next step is 9.3 diagnostic real-pair pilot, then 9.4 full experiments and 9.5 independent audit. Preserve all source archives, existing runs and recovery pairs.
