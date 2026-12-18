# Level 7 - Experimental Run Report

Date: 18 December 2026
Object: Buddha-S01

Technical execution: PASS
Independent archive audit: PASS

## Pinned runs

- runs/geometry-inputs-20261218-185154-987453
- runs/geometry-pilot-20261218-185645-073572
- runs/geometry-full-20261218-190218-811376
- runs/geometry-audit-20261218-192446-122909

## Dataset and experiment

- Images: 96
- Candidate pairs: 934
- Recovery pairs: 3626
- Geometry archives audited: 1868
- Matching archives audited: 1868

## Results

| Metric | SIFT | LightGlue |
|---|---:|---:|
| Raw matches | 34608 | 717917 |
| Unique matches | 33228 | 717917 |
| Estimated models | 666 | 867 |
| No model | 257 | 16 |
| Insufficient | 11 | 51 |
| Raw inliers | 20041 | 499644 |
| Unique inliers | 19030 | 499644 |
| Median unique inlier ratio | 0.428571 | 0.609329 |
| Pooled unique-inlier median px | 0.221443 | 0.765415 |
| Models below 15 unique inliers | 496 | 85 |
| Models with at least 15 inliers | 170 | 782 |
| Homography models | 923 | 883 |
| Homography errors | 0 | 0 |
| Homography dominant | 0 | 0 |
| Native/common disagreements | 0 | 5 |
| Processing seconds | 120.161849 | 293.238180 |

## Model overlap

- Both branches: 631
- SIFT only: 35
- LightGlue only: 236
- Neither: 32
- Union: 902

## Graph diagnostics

All estimated-model graphs connect all 96 images.

Using an exploratory minimum of 15 unique inliers:

| Metric | SIFT | LightGlue | Union |
|---|---:|---:|---:|
| Edges | 170 | 782 | 782 |
| Components | 6 | 1 | 1 |
| Largest component | 91 | 96 | 96 |
| Isolated images | 5 | 0 | 0 |

The cutoff is diagnostic and is not an acceptance rule.

## Important findings

LightGlue provides substantially stronger geometric
support and graph connectivity at the diagnostic cutoff.

SIFT estimates models for 35 pairs where LightGlue fails.
However, SIFT adds no new graph edges beyond LightGlue
at the exploratory 15-inlier cutoff.

Hybrid superiority has not been established.

BOTTOM-030/MID-019 fails in both branches.

LightGlue contains 64 estimated pairs with median
residual below 1e-6 pixels. These require caution.

## Provenance

Runner SHA256:
cc602a5740f29582d6a57a47d1c9e932e4bf73ab362c24fe7ada2e1dbde471da

Manifest SHA256:
72d1b876d660e28e651001dd706d5886ef9c0af83c9094140c4b91602a3f19f9

Verifier SHA256:
65795ef617c9a65e446bb2ffe52bc049aae789f2f7b4e6651b7f54b54244220f

## Remaining limitations

- Mask review: PENDING
- Overlay approval: PENDING
- Pair acceptance: NOT_ASSESSED
- Pose verification: NOT_RUN
- Reconstruction accuracy: NOT_ESTABLISHED
- Hybrid selection: NOT_RUN
