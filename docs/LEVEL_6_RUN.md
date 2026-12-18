# Level 6 — Verified Experiment Record

Date: 18 December 2026
Object: Buddha-S01
Technical audit: PASS

## Pinned experiment directories

Input verification:
runs/matching-inputs-20261218-181030-166443

Pilot:
runs/matching-pilot-20261218-181425-267561

Full matching:
runs/matching-full-20261218-181657-630627

Independent audit:
runs/matching-audit-20261218-182853-742808

## Verified results

| Metric | SIFT | LightGlue |
|---|---:|---:|
| Successful pairs | 934 | 934 |
| Failed pairs | 0 | 0 |
| Total raw matches | 34608 | 717917 |
| Minimum | 4 | 0 |
| Median | 21 | 619 |
| Maximum | 1431 | 2654 |
| Zero-match pairs | 0 | 1 |
| Matching seconds | 73.8113993 | 78.7242660 |
| Pilot/full exact indices | 12/12 | 12/12 |
| Pilot/full exact scores | 12/12 | 12/12 |

LightGlue peak allocated GPU memory: 531.568359375 MiB.

Zero-match pair: BOTTOM-030/MID-019.

## Audit coverage

- Feature archives: 192
- Full matching archives: 1868
- Pilot matching archives: 24
- Pilot overlays decoded: 24
- Recovery pairs preserved: 3626

## SHA-256 provenance

Matching runner:
e01fd0716fe7c2428e93357bca7dabb0c76c1a5e39d4a3353479f75cd816ca6f

Independent verifier:
eca650c384c3dc18eda5a0ec34dc18fb6fb7a15f3f5262b5005b695ecf4ecd21

SIFT matching manifest:
17213bb650f909c158fc49c833019c1c507f5226c5249af362e4fe459cb3fee4

LightGlue matching manifest:
c27d893dc69bb59b71afb97bf01f7c845fe693da10d547197f445c9606e45ae1

LightGlue weights:
6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a

LightGlue revision:
5a650c444718caffc2669dc0094cde908f42dd73

## Scientific status

Geometry verified: false
Mask review: PENDING

These results establish matching execution and output integrity,
not correspondence accuracy or reconstruction quality.
