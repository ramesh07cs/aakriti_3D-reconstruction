# Level 11 - Execution Results

Date: 18 December 2026
Object: Buddha-S01
Input images: 96

## Results

| Metric | SIFT | Learned | Hybrid |
|---|---:|---:|---:|
| Verified pairs | 168 | 779 | 779 |
| Verified inliers | 14493 | 498659 | 454013 |
| Registered images | 20 | 96 | 96 |
| Registration rate (%) | 20.83 | 100 | 100 |
| Sparse points | 1410 | 42866 | 43459 |
| Observations | 5040 | 220093 | 216420 |
| Mean track length | 3.574468 | 5.134442 | 4.979866 |
| Reprojection error (px) | 0.634393 | 1.339665 | 1.318277 |
| Runtime (s) | 6.5791591 | 297.7467736 | 280.2123927 |

## Pinned reconstruction runs

Hybrid:
runs/sfm-hybrid-primary-20261218-223734-7506173

Learned:
runs/sfm-learned-primary-20261218-224855-2115332

SIFT:
runs/sfm-sift-primary-20261218-225820-3839775

All saved models are located in sparse/0.

## Independent audit

runs/sfm-audit-20261218-232439-7556065

- Binary model files audited: 15.
- Working database hashes: PASS.
- Model analyzer validation: PASS.
- Registered image and point counts: PASS.
- Mapper configuration equivalence: PASS.

## Visual inspection

Hybrid: recognizable Buddha geometry from multiple views.
Learned: visually similar to hybrid, as reported by user.
SIFT: visibly incomplete reconstruction.

SIFT produced seven insufficient-size warnings.
Additional initialization attempts were unsuccessful.

Technical checkpoint: PASS.
Geometric accuracy: NOT_ESTABLISHED.
