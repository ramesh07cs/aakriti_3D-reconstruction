# Level 15 - Experimental Run

Date: 19 December 2026
Object: Buddha-S01
Branch: Hybrid

## Raw input

Points: 636440
Exact duplicate points: 0
Raw cloud preservation: PASS

Path:
runs/dense-full-hybrid-20261219-131121-033119/fusion-geometric-20261219-134800-676818/fused.ply

SHA256:
6a98b2f6f00e6bef003d3a1b4c18169e97c27c37940407c3981bc6dbe1db8e86

## Processing results

| Stage | Points |
|---|---:|
| Raw dense cloud | 636440 |
| SOR candidate | 633604 |
| Radius candidate | 630075 |
| Spatially cleaned SOR | 633059 |
| Full-resolution prepared | 633059 |
| Voxel-downsampled | 381259 |

Total points removed from primary candidate: 3381.
Retention from raw: 99.4688 percent.

## Extreme nearest-neighbor distances

| Stage | Maximum NN distance |
|---|---:|
| Raw | 0.4421825142 |
| SOR | 0.0265156354 |
| Spatially cleaned | 0.0052537688 |

Maximum NN distance reduction: approximately 98.81 percent.

This measures extreme spatial isolation, not absolute
geometric reconstruction accuracy.

## Filter overlap

- Both filters: 2630.
- SOR only: 206.
- Radius only: 3735.
- Union: 6571.
- Combined filtering: not performed.

## Spatial clustering

- Components: 68.
- Dominant component points: 632167.
- Removed components: 21.
- Removed points: 545.
- Preserved components: 47.

## Normal preparation

| Metric | Before | After |
|---|---:|---:|
| Mean signed dot | 0.888303596 | 0.888371737 |
| Negative dot percent | 1.471437306 | 1.467852789 |
| Opposite tangent pairs | 3887 | 3713 |
| Opposite tangent percent | 0.106767059 | 0.101987675 |
| Strong flip candidates | 13 | 0 |

Normal flips applied: 13.
Opposite tangent pair reduction: approximately 4.48 percent.

## Voxel comparison

- Points: 381259.
- Retention from cleaned cloud: 60.224876 percent.
- Voxel size: 0.001222825768900691.
- Median aggregation displacement: 0.000286347589.
- P95 aggregation displacement: 0.000668238085.
- Maximum aggregation displacement: 0.001237181651.
- Fallback normals: 3279.

## Execution runtimes

| Operation | Seconds |
|---|---:|
| Input verification | 1.406 |
| Diagnostics | 9.484 |
| Outlier comparison | 13.079 |
| Spatial clustering | 8.796 |
| Normal preparation | 19.430 |
| Independent audit | 6.008 |

These are recorded execution times, excluding development,
manual review and documentation.

## Pinned runs

Input verification:
runs/point-cloud-inputs-20261219-141605-363851

Diagnostics:
runs/point-cloud-diagnostics-20261219-141840-843831

Outlier comparison:
runs/point-cloud-outliers-20261219-142217-111185

Spatial clustering:
runs/point-cloud-clustering-20261219-142538-239731

Normal preparation:
runs/point-cloud-normals-20261219-143948-701968

Independent audit:
runs/point-cloud-audit-20261219-153605-290294

Audit summary SHA256:
7be429be607ce15aca01b09c573c8722d4bf9789fe5f9fbf951ce00ef02ffffe

## Selected primary cloud

Path:
runs/point-cloud-normals-20261219-143948-701968/full_resolution.ply

SHA256:
27948d0870989aa9fb605b94779bd8df0193d84e63a61d2751724aa5c42ae8e6

Points: 633059.

## Fallback cloud

Path:
runs/point-cloud-normals-20261219-143948-701968/voxel_downsampled.ply

SHA256:
b0f7ab9d41bd6076a21ce16e6ca3d5647ea233c7b0d6de3150a73c46aacd2618

Points: 381259.

## Independent verification

- Experiment summaries verified: 5.
- Recorded artifacts verified: 21.
- Diagnostic plots decoded: 6.
- Original coordinates and colors: PASS.
- Normal sign corrections verified: 13.
- Voxel memberships verified: 633059.
- Voxel centroid aggregation: PASS.
- Voxel color aggregation: PASS.
- Voxel normal aggregation: PASS.
- Voxel displacement: PASS.
- Recomputed NN metrics: PASS.
- Raw cloud preservation: PASS.

## Final assessment

Technical checkpoint: PASS.
Visual assessment: CONDITIONAL PASS.
Absolute accuracy: NOT_ESTABLISHED.
Surface completeness: NOT_ESTABLISHED.
Global outward normal orientation: NOT_ESTABLISHED.
