# Aakriti Phase 4C handoff — Generalized Level 11 sparse reconstruction

The [Phase 4B closure](PIPELINE_PHASE_4B_CLOSURE.md) validates database integration for real Karuwa S01. Level 11 implementation and execution remain pending. Preserve the original inputs and use separate working copies for all three comparisons.

## Exact audited databases

| Branch | Project-relative database path | SHA-256 |
| --- | --- | --- |
| SIFT | `runs/karuwa/s01/l10_database-20261220-164840-459572/sift_baseline.sqlite` | `9cec43aa51c2746aea7af70057edd1c821df2bf7e665dac01850261f67e4b47e` |
| Learned | `runs/karuwa/s01/l10_database-20261220-164840-459572/learned_baseline.sqlite` | `5ecd998e2df958bbb30279bae763c26b5c8093c32afe87b3fb4ce7a45a688c89` |
| Hybrid | `runs/karuwa/s01/l10_database-20261220-164840-459572/hybrid.sqlite` | `a5489647bd4d95b1af7bbc43e6d33cbf2d7b7977ef07c5b5bdca2d6a48ade30c` |

Resolve the three roles from current `l10_database` attempt 1 in `runs/karuwa/s01/pipeline_state.json`. Require the real `multi_object_v1/karuwa/s01` scope, passed `l10_database_verify` attempt 1, and the named approved pilot verifier in its lineage. The audit is `runs/karuwa/s01/l10_database_verify-20261220-164858-952297/database_audit.json` (SHA-256 `bbbacbc97804b8c97bd780b90055da16baf91e0deb36cd6fa03429113b153378`). The Level 10 full `basis.json` has SHA-256 `e07c919230c1040d8b3627445640e6d861e1c2728266ddda60d7db11a2799a65`. Its Level 9 source and independent audit are `runs/karuwa/s01/l09_selector-20261220-161004-884475/` and `runs/karuwa/s01/l09_selector_verify-20261220-161058-523773/`.

## Environment and image convention

- Local executable is `C:\FINAL_YEAR_PROJECT\Tools\COLMAP\bin\colmap.exe`, COLMAP 4.2.1 CUDA, build `bd1fcf6`. Its verified executable SHA-256 is `9418a14c93d4a5eec5eb33ebf48a917403b5faa7ab5d2232f23e50c206d9e427`. Python tooling used PyCOLMAP 4.2.1 CPU. Verify the executable fingerprint before the experiment.
- Use `C:\FINAL_YEAR_PROJECT\Aakriti` as the image root. Each SQLite `images.name` is a project-root-relative working PNG path, as verified against the registered `image_manifest.csv` and preprocessing inputs. Preserve all 28 IDs, image names, approved asset lineage and native or unified keypoint indices.
- There is one provisional `SIMPLE_RADIAL` camera and trivial rig and frame per image. The initial focal length is `1.2 * max(width,height)`, with the focal prior flag disabled. Stored keypoints use the +0.5 pixel-center shift and F is consistently transformed and oriented. The databases contain `UNCALIBRATED` (3) verified two-view geometry and no raw matches or descriptors. Do not extract or rematch features for the primary experiment.

## Phase 4C execution requirements

1. Before mapper execution, validate the registered database digests and lineage. Copy each audited database to a separate stage-attempt working path, verify the copy hash before use and preserve the source and working-copy provenance. Protect the audited originals even if the mapper changes a working copy.
2. Use equivalent COLMAP version, mapper options, input image root, intrinsics policy, initialization rules and stopping criteria across SIFT, learned and hybrid. Record any branch-dependent initialization outcome and each command, runtime and log. Keep outputs, working databases and failure records separate. Diagnose changes in a separately labeled later experiment rather than changing the primary comparison.
3. Independently verify output model identity, registration counts by capture group, partial or failed reconstructions and whether tracks cross the Mid–Top bridge. Preserve isolated SIFT views as input inventory records even if the mapper omits them. The Level 10 cache contained 23 SIFT images and 28 learned and hybrid images. These are cache counts, not registration counts.

Learned and hybrid contain the same accepted pairwise geometry for this session. The single `TOP-007/MID-010` bridge retains 18 inliers with `HIGH_BOUNDARY_RISK`. `MID-008/TOP-008` was excluded, and all 60 recovery pairs remain inactive. Intrinsics are provisional, and camera registration, track consistency, metric scale, reconstruction accuracy and surface completeness remain to be established.
