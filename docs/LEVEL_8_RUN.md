# Level 8 - Experimental Run Report

Date: 18 December 2026
Object: Buddha-S01

Technical execution: PASS
Independent checkpoint audit: PASS

## Pinned runs

- runs/pair-quality-inputs-20261218-194148-051903
- runs/pair-quality-pilot-20261218-195535-736736
- runs/pair-quality-full-20261218-195809-989940
- runs/pair-quality-audit-20261218-200827-198321

## Experimental results

| Metric | SIFT | LightGlue |
|---|---:|---:|
| Raw matches | 34608 | 717917 |
| Unique matches | 33228 | 717917 |
| Raw inliers | 20041 | 499644 |
| Unique inliers | 19030 | 499644 |
| Estimated models | 666 | 867 |
| No model | 257 | 16 |
| Insufficient | 11 | 51 |
| Native/common disagreements | 0 | 5 |
| Nonfinite residuals | 4783 | 689 |
| Zero-match pairs | 0 | 1 |

## Independent audit

- Candidate pairs: 934
- Recovery pairs preserved: 3626
- Branch records audited: 1868
- Paired records audited: 934
- Branch fields checked: 401620
- Paired fields checked: 382940
- Total field checks: 784560
- Matching archives audited: 1868
- Geometry archives audited: 1868
- Feature archives audited: 192
- Masks audited: 96
- Pilot branch records compared: 32
- Pilot paired records compared: 16
- CSV/JSON consistency: PASS
- Pilot/full consistency: PASS

## Provenance

Schema SHA256:
3b85525fadda7772b50e2ae4bb7569d6c2bfba6653322fe368726c4942786fe9

Input verifier SHA256:
b0c01b74be458096a6c6cdf186c215e7b5b8dffa036cca341f98d8a2621d3188

Extraction runner SHA256:
836b968e4e8768534d0c7302ce5328ca8df4484ce95018e97cbbec384da366c0

Numerical module SHA256:
cf9fd113ebc042b1e23232929a6b1c75e1f3129449ad59d3abe3b4499618e516

Checkpoint verifier SHA256:
05537f57b9549cc567c627ff3c31afa1f9c297fa02cb9fc4c99e9bb1c19012be

Full summary SHA256:
688aceb711fc83cfc137586c0ace352f79f86ca95920f6e46fd69b13f81ce0b3

## Findings

LightGlue provides substantially greater geometric
correspondence support on the current Buddha dataset.

SIFT retains complementary model-estimation cases.
Greater support alone does not establish greater
reconstruction accuracy.

The pilot is diagnostic rather than a representative
random sample.

## Limitations

- Mask review: PENDING
- Pair acceptance: NOT_ASSESSED
- Hybrid selection: NOT_RUN
- Independent geometric ground truth: UNAVAILABLE
- Camera pose verification: NOT_RUN
- Reconstruction accuracy: NOT_ESTABLISHED

The independent audit uses pinned Level 7 residuals
without refitting geometric models.
