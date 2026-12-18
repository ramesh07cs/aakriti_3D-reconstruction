# Level 5 - SuperPoint Feature Detection and Description

Date: 18 December 2026
Object: Buddha-S01
Technical checkpoint: PASS

## Objective

Extract pretrained learned local features for all 96 Buddha
images using SuperPoint, while preserving the same input
images, masks and coordinate system as the SIFT branch.

## Implementation

- scripts/run_superpoint_features.py
  Performs GPU feature extraction, foreground filtering,
  score-based feature selection, diagnostic calculation,
  NPZ serialization and overlay generation.

- scripts/verify_level5_checkpoint.py
  Independently verifies input provenance, file hashes,
  feature dimensions, coordinates, descriptor norms,
  foreground membership, boundary diagnostics, aggregate
  results and pilot/full numerical repeatability.

## Configuration

- Model: pretrained SuperPoint
- Device: NVIDIA RTX 4050 Laptop GPU
- PyTorch: 2.9.1+cu126
- CUDA runtime: 12.6
- Descriptor dimension: 256
- Descriptor dtype: float32
- Detection threshold: 0.0005
- NMS radius: 4 pixels
- Border removal: 4 pixels
- Maximum retained features: 4096 per image
- Feature selection: descending detection score
- Input resizing: disabled
- Coordinates: zero-based working-image pixel coordinates
- Foreground filtering: keypoint centre inside binary mask
- Boundary-risk threshold: 32 pixels
- Spatial coverage grid: 8 x 8
- Automatic image exclusions: none

## Pinned provenance

Input manifest:
runs/pairing-inputs-20261218-161151-801359/input_manifest.csv

Input manifest SHA256:
d14ed10555199daf32aea96e2eebf64a804aee3e05cd24506ee34c9a359b2204

LightGlue revision:
5a650c444718caffc2669dc0094cde908f42dd73

SuperPoint weights SHA256:
52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e

Pilot run:
runs/superpoint-pilot-20261218-173521-788846

Full run:
runs/superpoint-features-20261218-173738-896445

Feature manifest SHA256:
6b16a04324d67989adda75c18008157daac0167125b0da0f64e73d056a6db037

Parameters SHA256:
5ab9e99e18a1073047190c9cc2feee04f8417579381d8eec1af14e29db1d0533

Extractor SHA256:
ba8959dc552ca03222d57117e8225ce11fc8b71ace972bc2a86785cceccc9787

## Experimental results

| Metric | Result |
|---|---:|
| Images processed | 96/96 |
| Failed images | 0 |
| Initially detected keypoints | 417710 |
| Foreground keypoints | 376396 |
| Background keypoints removed | 41314 |
| Foreground keypoints removed by cap | 37353 |
| Retained keypoints | 339043 |
| Minimum keypoints | 2338 |
| Median keypoints | 3567.5 |
| Maximum keypoints | 4096 |
| Median grid coverage | 100% |
| Boundary-risk features | 55382 |
| Boundary-risk percentage | 16.3348% |
| Weak-feature images | 0 |
| Zero-feature images | 0 |
| Extraction time | 15.1914 s |
| Total execution time | 91.9105 s |
| Peak allocated GPU memory | 1553.3555 MiB |
| Automatic exclusions | 0 |

## Independent verification

- All 96 SuperPoint archives audited.
- All 96 SIFT archives rechecked.
- All 96 overlays successfully decoded.
- Input manifest and archive hashes verified.
- Descriptor dimensions and normalization verified.
- Foreground keypoint centres verified.
- Boundary distances and grid coverage recalculated.
- Aggregate results independently checked.
- Exact pilot/full array agreement: 3/3 images.
- Pilot array differences: none.

The initial audit incorrectly assumed identical SIFT and
SuperPoint manifest schemas. The verifier was corrected
to respect the actual SIFT schema and run-relative paths.
The corrected independent audit passed without rerunning
either feature extraction branch.

## Comparison with SIFT

| Metric | SIFT | SuperPoint |
|---|---:|---:|
| Images | 96 | 96 |
| Retained features | 371946 | 339043 |
| Descriptor dimension | 128 | 256 |
| Minimum features | 2034 | 2338 |
| Median features | 4096 | 3567.5 |
| Maximum features | 4096 | 4096 |
| Median grid coverage | 94.8043% | 100% |
| Extraction time | 66.869 s | 15.1914 s |
| Total execution time | 132.159 s | 91.9105 s |
| Device | CPU | GPU |

SuperPoint retained approximately 8.85% fewer features.
Its measured extraction time was approximately 4.40 times
faster under the current implementation and hardware.

These are descriptive implementation results, not proof
of algorithmic superiority or improved reconstruction.

## Limitations

- Individual mask approval remains pending.
- Overlay visual approval remains pending.
- The 32-pixel boundary threshold is diagnostic only.
- Foreground keypoint centres do not guarantee that
  descriptor receptive fields exclude background content.
- SIFT and SuperPoint boundary-risk definitions differ.
- CPU/GPU runtime comparison is not hardware-controlled.
- Equal maximum feature caps do not imply equal counts.
- Detection scores are not correspondence probabilities.
- Exact repeatability was tested on only three images.
- Geometric verification has not been performed.
- Real-object reconstruction quality remains unknown.

## Outputs

Full run contains:
- features/
- overlays/
- feature_manifest.csv
- parameters.json
- summary.json
- checkpoint.json
- sift_comparison.csv

Independent execution evidence:
docs/LEVEL_5_RUN.md

## Next module

Level 6: Classical SIFT matching and learned LightGlue
matching using the same candidate image pairs.
