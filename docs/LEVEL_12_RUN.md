# Level 12 - Verified Execution Results

Date: 19 December 2026
Object: Buddha-S01
Technical verification: PASS

## Experimental results

| Metric | SIFT | Learned | Hybrid |
|---|---:|---:|---:|
| Input images | 96 | 96 | 96 |
| Registered images | 20 | 96 | 96 |
| Bottom registration | 0/35 | 35/35 | 35/35 |
| Mid registration | 12/33 | 33/33 | 33/33 |
| Top registration | 8/28 | 28/28 | 28/28 |
| Sparse points | 1410 | 42866 | 43459 |
| Observations | 5040 | 220093 | 216420 |
| Mean track length | 3.574468 | 5.134442 | 4.979866 |
| Mean distinct views | 3.572340 | 5.050040 | 4.906855 |
| Repeated-image tracks | 3 | 2692 | 2413 |
| Mean point error (px) | 0.634393 | 1.339665 | 1.318277 |
| Mean observation error (px) | 0.674937 | 1.559388 | 1.536034 |
| Median observation error (px) | 0.533858 | 1.442129 | 1.415237 |
| Observation RMSE (px) | 0.867917 | 1.796509 | 1.775593 |
| Observation P95 (px) | 1.744869 | 3.195291 | 3.182340 |
| Observation P99 (px) | 2.643123 | 3.642705 | 3.630073 |
| Common-image mean error (px) | 0.674937 | 1.643755 | 1.572365 |
| Invalid projections | 0 | 0 | 0 |
| Nonpositive depths | 0 | 0 | 0 |
| Median normalized focal length | 0.830237 | 1.083320 | 1.080569 |
| Median radial coefficient | -0.052071 | -0.023538 | -0.021416 |
| Radial distortion flags | 0 | 17 | 17 |
| Nonmonotonic radial projections | 0 | 0 | 0 |
| Median viewing angle (deg) | 17.114152 | 5.204672 | 5.696484 |
| Median normalized NN distance | 0.004052330 | 0.003120907 | 0.003084886 |
| Median best triangulation angle (deg) | 16.773130 | 42.283252 | 41.687960 |
| Median typical triangulation angle (deg) | 12.796436 | 27.724441 | 27.886557 |
| Single-ring points | 133 | 15061 | 14346 |
| Two-ring points | 1277 | 18671 | 20170 |
| Three-ring points | 0 | 9134 | 8943 |
| Cross-ring points | 1277 | 27805 | 29113 |
| Radius-outlier flags | 76 | 120 | 244 |
| Geometry diagnostic flags | 165 | 2010 | 2023 |
| Points removed | 0 | 0 | 0 |

## Pinned execution runs

### 12.1 Input verification

Run:
runs/sparse-quality-inputs-20261219-101219-364760

Summary SHA256:
6e5ef39bda91442e4db27bd32d65e5cfc108a0f3a8dd00a0b66316712491baac

### 12.2 Statistical extraction

Run:
runs/sparse-quality-extraction-20261219-101520-931107

Summary SHA256:
d30ce25e7ae098d462b6f5a537937da13792e413d8a55d320a853de1bb079de4

### 12.3 Reprojection assessment

Run:
runs/sparse-quality-reprojection-20261219-101758-875929

Summary SHA256:
666c3e32f98d8185c547e09f6e270ca6f6d1b4bb31c01531f34a5459e1619124

### 12.4 Camera assessment

Run:
runs/sparse-quality-camera-20261219-102144-840472

Summary SHA256:
a7ab6d37a16de4c8f00488988b0dde0f8aa5ca72994d05b7970d2be4d7928458

### 12.5 Sparse geometry assessment

Run:
runs/sparse-quality-geometry-20261219-102426-574539

Summary SHA256:
5edf4441aa3e6a471c173fb29465508dc60f771bde87dc25a13ff3a34c91574b

### 12.6 Comparative evaluation

Run:
runs/sparse-quality-comparison-20261219-102717-472990

Summary SHA256:
2cf15bf842118057f5cfd10c87cb97c35a8ffb270eacaddaee68e344a000d50a

### 12.7 Independent audit

Run:
runs/sparse-quality-audit-20261219-102922-654474

Summary SHA256:
ccec1052ca1613887d88083ba1cfbd588df2d89fbcc3c9e4a0556b884d8d523a

## Independent audit results

- Checkpoint summaries: 6/6 PASS.
- Generated artifacts: 75/75 PASS.
- Diagnostic plots: 10/10 decoded.
- Original binary files: 15/15 PASS.
- Registered camera records: 212.
- Sparse points: 87735.
- Observations: 441553.
- Direct projection samples: 400.
- SIFT direct samples: 82.
- Learned direct samples: 159.
- Hybrid direct samples: 159.
- Maximum direct projection discrepancy: 6.845e-13 px.
- Original models unchanged: PASS.
- Points removed: 0.

Aggregate counts refer to separate experimental branches.

## Readiness

SIFT: INCOMPLETE_RECONSTRUCTION.
Learned: CONDITIONAL_DENSE_PILOT_CANDIDATE.
Hybrid: CONDITIONAL_DENSE_PILOT_CANDIDATE.

Prototype priority: hybrid.
Comparison baseline: learned.
Absolute geometric accuracy: NOT_ESTABLISHED.
Metric scale: NOT_ESTABLISHED.
Surface completeness: NOT_ESTABLISHED.
Dense reconstruction: NOT_RUN.
ML selector training: POSTPONED.
