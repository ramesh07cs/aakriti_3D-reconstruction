# Level 9 — Confidence-guided branch selector

Policy: `9.2-branch-selection-v1`. Common gates: valid F, at least 15 unique inliers, ratio >= 0.25, foreground occupancy >= 0.10, positive hull coverage, valid residuals within 2 working pixels, F singular-value ratios s3/s2 < 1e-6 and s2/s1 > 1e-12. Missing mandatory values reject; optional diagnostics warn.

Score: 0.35 * clipped log(N/15)/log(200/15) + 0.25 * minimum endpoint foreground occupancy + 0.40 * (1 - p90 residual/2). Tie epsilon 1e-12. Parameters are provisional, not calibrated probabilities. See policy source for exact tie rules.

Implementation: `configs/level9_selector_v1.json`, `src/aakriti/selector.py`, `scripts/verify_level9_inputs.py`, `scripts/test_level9_selector.py`, `scripts/run_level9_selector_pilot.py`, `scripts/run_level9_selector_full.py`, `scripts/verify_level9_checkpoint.py`.

Stable hybrid layout: SIFT indices unchanged, learned indices offset by the per-image SIFT count. No cross-detector identity merging. Union/intersection deferred explicitly. Separate baseline and hybrid exports. Graph connectivity does not establish track consistency or accuracy. No independent labels; ML postponed. Final policy sensitivity remains pending.

## Level 9 Checkpoint

Date: 18 December 2026. Object: Buddha-S01.

- Levels 9.1–9.5: technical PASS (local execution reported).
- Candidate pairs: 934; branch records: 1868; recovery pairs preserved: 3626.
- Strategies: SIFT 29, LEARNED 750, REJECT 155.
- Accepted pairs (SIFT / learned / hybrid): 168 / 779 / 779.
- Unique inliers: 14493 / 498659 / 454013.
- Largest image component: 80 / 96 / 96; components: 7 / 1 / 1.
- Isolated images: 5 / 0 / 0; cross-ring edges: 92 / 502 / 502.
- Bridges and articulation points: 11 / 0 / 0 each.
- Audit: 192 feature archives, 96 layouts, 1726 exports, 1868 matching and 1868 geometry archives, 3950 source hashes.
- Pilot/full agreement: 16 decisions, 27 layouts, 15 exports.
- Union/intersection deferred; final policy sensitivity pending.
- Mask and matching visual approval pending; camera poses and reconstruction accuracy not established.
- Next: Level 10 — custom COLMAP database integration.
