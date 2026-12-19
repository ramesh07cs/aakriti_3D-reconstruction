# Level 13 - Verified Execution Results

Date: 19 December 2026
Object: Buddha-S01
Technical verification: PASS

## Normalization results

| Metric | SIFT | Learned | Hybrid |
|---|---:|---:|---:|
| Registered images | 20 | 96 | 96 |
| Sparse points | 1410 | 42866 | 43459 |
| Observations | 5040 | 220093 | 216420 |
| Normalization scale | 0.1152640444 | 0.2713364049 | 0.2389093329 |
| Normalized diagonal | 1.0 | 1.0 | 1.0 |
| Centroid norm | 1.080e-15 | 2.616e-15 | 1.371e-15 |
| Central/full extent ratio | 0.601404 | 0.870417 | 0.766090 |
| Ring separation/spread | Unavailable | 1.035546 | 1.030111 |

## Cross-branch alignment

Reference: normalized hybrid.

| Metric | Learned | SIFT |
|---|---:|---:|
| Common cameras | 96 | 20 |
| Numerical source rank | 3 | 3 |
| Numerical reference rank | 3 | 3 |
| Alignment scale | 0.8784106353 | 1.0177365450 |
| Camera RMSE before | 0.1265587929 | 1.0922978825 |
| Camera RMSE after | 0.0077882285 | 0.0649091862 |
| RMSE reduction (%) | 93.846 | 94.058 |
| Relative RMSE | 0.008885951 | 0.159824008 |
| Residual P95 | 0.017921720 | 0.075889690 |
| Maximum residual | 0.030534663 | 0.253235956 |
| Mean rotation error before (deg) | 0.146005 | 98.126674 |
| Mean rotation error after (deg) | 0.133728 | 4.002792 |
| Aligned bounding-box diagonal | 0.878542 | 1.037644 |

## Independent audit

| Transformation | Points | Observations | Maximum projection difference (px) |
|---|---:|---:|---:|
| Hybrid normalization | 43459 | 216420 | 2.046363e-12 |
| Learned normalization | 42866 | 220093 | 1.639615e-12 |
| SIFT normalization | 1410 | 5040 | 7.190187e-13 |
| Learned alignment | 42866 | 220093 | 1.271057e-12 |
| SIFT alignment | 1410 | 5040 | 1.023182e-12 |

- Point transformation checks: 132011.
- Observation transformation checks: 666686.
- Direct projection samples: 656.
- Original binary files: 15/15.
- Generated artifacts: 37/37.
- Track and observation identities: PASS.
- Camera intrinsics preservation: PASS.
- Original, normalized and aligned model preservation: PASS.
- Points removed: 0.

## Pinned runs and fingerprints

### 13.1 Input verification

runs/alignment-inputs-20261219-105115-243083

SHA256:
b6464a2b69f0ca8bf2881f86baf231b3d1a499a3546e026cfea1274a9205a892

### 13.2 Normalization policy

configs/level13_normalization_v1.json

SHA256:
6c5467a4a7974b9de1246d60aadd55e4df21eae9c0b5e1ed3da965b4b013655a

### 13.3 Normalization

runs/coordinate-normalization-20261219-110102-313471

SHA256:
595567db9797f04ec784dcf3fb89123a6ee1e32bbeaf84721ffea0ec870c28ec

### 13.4 Alignment

runs/cross-branch-alignment-20261219-110424-132205

SHA256:
b3b2e78e768248e24c3074d69ea84f2bab948e7572d68b6069a37ee2b2c6a32b

### 13.5 Independent audit

runs/coordinate-alignment-audit-20261219-110828-680270

SHA256:
75888aa8104f6e302368bec9d298b119d1b15e70dc5e93d8b1b0b2fb284185bf

## Research claim boundaries

- Physical geometric accuracy: NOT_ESTABLISHED.
- Physical vertical axis: NOT_ESTABLISHED.
- Metric scale: NOT_ESTABLISHED.
- Surface completeness: NOT_ESTABLISHED.
- Dense reconstruction: NOT_RUN.
- General hybrid superiority: NOT_ESTABLISHED.
