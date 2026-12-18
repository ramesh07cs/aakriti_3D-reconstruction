# Level 9 — Run report

Pinned runs (do not substitute newer runs):

- 9.1: `runs/selector-analysis-20261218-202854-281052`
- 9.2: `runs/selector-design-20261218-204219-076432` — summary SHA256 `f4f6e5fb75edf2bc161b5ec1b8a08938b82f5a99154e9a733f24cfebce10cce3`
- 9.3: `runs/selector-pilot-20261218-205231-140668` — summary SHA256 `0ce08ee1a3085b7ab8b2ecfd2f06b85e916ca577d596d91981fda058f581f46c`
- 9.4: `runs/selector-full-20261218-210013-306417` — summary SHA256 `2a0831e6bf4e547d16f36e330f1876d95d77a3c6661e59e7c67dc84df79069b9`
- 9.5: `runs/selector-audit-20261218-211247-319450` — summary SHA256 `0413a8055ac07ce56dd32f7da768b59be02d7a3ad1830a536bb86553d2a1ce61`

Pilot: 16 diagnostic pairs, 3 SIFT, 3 learned, 10 rejected. Not representative. Full run: both eligible 168, learned only 611, SIFT only 0, neither 155. Hybrid retains 91.05% of learned support and adds no edges relative to learned.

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
