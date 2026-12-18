# Level 11 Handoff - Structure from Motion

## Current status

Levels 0 through 10 are technically complete.
Level 10 independent checkpoint: PASS.

## Project environment

Project root:
C:\FINAL_YEAR_PROJECT\Aakriti

COLMAP launcher:
C:\FINAL_YEAR_PROJECT\Tools\COLMAP\COLMAP.bat

COLMAP version: 4.2.1 CUDA.
PyCOLMAP version: 4.2.1 CPU.

Hardware:
- AMD Ryzen 7 8845HS.
- NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM.
- 16 GB RAM.
- Windows 11.

## Input databases

Directory:
runs/colmap-db-full-20261218-220816-896611

Files:
- sift_baseline.sqlite
- learned_baseline.sqlite
- hybrid.sqlite

Working image root:
data/processed

Verify actual image names and paths before mapping.

## Independent audit

runs/colmap-db-audit-20261218-221637-654399

Summary SHA256:
a883538e4a2819e3cd12605efe7a1ee062b794790f58e70a7231e65e4487fb42

## Objective

Estimate camera poses and sparse 3D structure using
the existing custom COLMAP databases.

## Proposed implementation

11.1 - Verify database hashes, image paths and mapper
       compatibility using the installed COLMAP version.

11.2 - Attempt an initial hybrid sparse reconstruction.

11.3 - Diagnose initialization and registration results.

11.4 - Run the learned and SIFT baselines under equivalent
       reconstruction settings.

11.5 - Independently verify generated sparse models and
       preserve all successful and failed experiments.

## Experimental rules

- Do not rerun feature extraction or matching.
- Do not overwrite the audited databases.
- Use working database copies if necessary.
- Keep all three experimental branches separate.
- Preserve mapper settings, commands, logs and runtimes.
- Preserve every generated sparse model.
- Use equivalent primary settings for fair comparison.
- Record recovery experiments separately.
- Do not silently relax geometric acceptance criteria.
- Do not fabricate successful registration or 3D points.
- Do not train an ML selector.

## Known limitations

- Unknown camera calibration.
- Potentially cropped photographs.
- Turntable capture with mostly stationary physical camera.
- Background contamination may affect geometric consistency.
- Hybrid feature tracks may fragment across detector branches.
- SIFT graph is disconnected.
- Mask and matching visual approval remains pending.
- No metric scale or ground-truth geometry is available.

## Priority

Obtain one valid Buddha sparse reconstruction first.
Then preserve the controlled baseline comparison.

The hybrid-first execution order is a proposed
deadline-oriented strategy, not evidence of superiority.

## Next modules

Level 12 - Sparse reconstruction quality assessment.
Level 13 - Coordinate alignment and normalization.
Level 14 - Dense multi-view stereo.
Level 15 - Point cloud processing.
Level 16 - Mesh generation.
Level 17 - Mesh quality assessment.
