# Level 14 - Experimental Run

Date: 19 December 2026
Object: Buddha-S01
Branch: Hybrid

## Pilot execution

Run:
runs/dense-pilot-hybrid-20261219-123046-081548

- Reference images: 12
- Generated maps: 48
- Runtime: 159.501 seconds
- Mean geometric depth coverage: 30.552821%
- Average sampled GPU utilization: 93.41%
- Maximum sampled GPU temperature: 67 C
- Peak reported VRAM usage: 249 MiB

Pilot reference views mainly covered the rear of the statue.

## Full PatchMatch execution

Run:
runs/dense-full-hybrid-20261219-131121-033119

- Reference images: 96
- Bottom: 35
- Middle: 33
- Top: 28
- Generated maps: 384
- Decoded maps: 384
- Runtime: 1342.606 seconds
- Exit code: 0
- Resource samples: 622
- Average sampled GPU utilization: 93.86%
- Peak reported VRAM usage: 329 MiB
- Maximum sampled GPU temperature: 70 C
- Minimum available system RAM: 5.029 GiB

## Full map quality

- Mean photometric coverage: 99.988186%
- Mean geometric coverage: 36.233224%
- Median geometric coverage: 36.598974%
- Minimum geometric coverage: 22.342473%
- Maximum geometric coverage: 52.409702%
- Empty geometric depth maps: 0
- Bottom mean geometric coverage: 35.950649%
- Middle mean geometric coverage: 30.883908%
- Top mean geometric coverage: 42.890992%

On the same 12 pilot references, mean geometric coverage
increased from 30.552821% to 35.193465%.

Nine of twelve paired references improved.

The source-view configuration also changed. This is not a
controlled experiment isolating the effect of image count.

## Stereo fusion

Fusion run:
runs/dense-full-hybrid-20261219-131121-033119/fusion-geometric-20261219-134800-676818

- Images processed: 96
- Runtime: 39.365 seconds
- Exit code: 0
- Dense points: 636440
- Sparse points: 43459
- Dense-to-sparse point count ratio: approximately 14.64
- File size: 16.39 MiB

## Dense cloud assessment

Audit:
dense-cloud-audit-20261219-135135-400019

- Finite coordinates: PASS
- Colors: available
- Normals: available
- Exact duplicate points: 0
- Approximately unit-length normals: 100%
- Nearest-neighbor samples: 50000
- Median nearest-neighbor distance: 0.0006119945
- Nearest-neighbor p05: 0.0002364309
- Nearest-neighbor p95: 0.0012746831

Distances use normalized reconstruction units.

## Pinned raw dense cloud

File: fused.ply

SHA256:
6a98b2f6f00e6bef003d3a1b4c18169e97c27c37940407c3981bc6dbe1db8e86

## Visual findings

- Recognizable front, side and rear geometry.
- Main body, posture, robe and pedestal reconstructed.
- Isolated points visible around the statue.
- Residual background contamination around the base.
- Uneven density and surface noise remain.

## Checkpoint

Technical verification: PASS
Visual assessment: CONDITIONAL PASS
Raw dense cloud preservation: PASS
Absolute geometric accuracy: NOT_ESTABLISHED
Surface completeness: NOT_ESTABLISHED
