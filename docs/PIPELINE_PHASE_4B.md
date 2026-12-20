# Aakriti Phase 4B — Level 10 COLMAP integration

Generalized Level 10 completed on real Karuwa S01. The pilot, its human-approved verifier, the full import and the independent full verifier all passed at attempt 1. The [Phase 4B closure](PIPELINE_PHASE_4B_CLOSURE.md) records the verified results. The [Phase 4B handoff](PIPELINE_PHASE_4B_HANDOFF.md) pins the Level 9 inputs and the [Phase 4C handoff](PIPELINE_PHASE_4C_HANDOFF.md) pins the audited databases.

## Source and database conventions

`configs/pipeline/karuwa_s01_phase4b.json` adds the Level 10 approval gate and local tool paths to the Phase 4A config. `configs/pipeline/karuwa_s01_level10_evidence.json` pins the closed selector roles, pilot approval digest and Karuwa diagnostic expectations. Generic stages resolve current passed attempts and verified roles through session state. The basis binds registered source hashes, operator configuration, implementation, numerical conventions and environment. Full execution checks the approved pilot basis and byte-level pilot/full SQL agreement on their common scope.

The installed COLMAP executable reports 4.2.1 CUDA (`bd1fcf6`) and the Python 3.11.7 environment reports PyCOLMAP 4.2.1 CPU and SQLite 3.43.1. CLI `database_creator` and PyCOLMAP produced the same schema with SQLite `user_version=4020100`. `UNCALIBRATED` is 3. The implementation uses one provisional `SIMPLE_RADIAL` camera and trivial rig/frame per image, focal length `1.2 * max(width,height)`, and clears the focal prior. Stable numeric image IDs follow sorted project image IDs across all branches and scopes. Database names point to project-root-relative working PNG paths.

Separate native SIFT, native learned and unified hybrid layouts retain original row order. The +0.5 pixel-center shift is applied consistently to keypoints and F, with columns swapped and F transposed on reversed endpoints. Reversal is covered in temporary synthetic databases. Only verified two-view correspondences are imported. SQL readback independently reconstructs values and graph topology. Cache verification uses the inherited 15-inlier option on disposable copies, leaving the registered databases read-only during audit. Isolated images remain in the SQLite inventories even when omitted by the cache.

## Real pilot results

The pilot deterministically takes the strongest available pair per comparison branch and includes the operator diagnostics and a rejection control. All three databases use the same eight-image pilot scope.

| Database | Images | Keypoints | Verified pairs | Pairwise inlier rows | Cache images |
| --- | ---: | ---: | ---: | ---: | ---: |
| SIFT | 8 | 22,128 | 1 | 53 | 2 |
| Learned | 8 | 23,113 | 3 | 2,015 | 5 |
| Hybrid | 8 | 45,241 | 3 | 2,015 | 5 |

The writer and independent verifier checked SQLite integrity, foreign keys, persisted fields, correspondence orientation, source-to-database coordinate transformations, exact pair membership and cache coverage. The Mid–Top bridge `TOP-007/MID-010` retains exactly 18 inliers in both learned and hybrid imports, with `HIGH_BOUNDARY_RISK` preserved in the diagnostic record. The rejected pair `MID-008/TOP-008` has no two-view entry in any database and its upstream LightGlue `F_ESTIMATION_ERROR` remains intact. All 60 recovery pairs remain inactive, with SHA-256 `55b1cdc4a0f9572451fa36cbf6ac84916201ea41283f87fe6a657bb9c8e8bc17`.

The databases, import plan, stable ID mapping, compatibility report, recovery copy, diagnostics and summary are in `runs/karuwa/s01/l10_database_pilot-20261220-164023-371247/`. The independent pilot audit is `runs/karuwa/s01/l10_database_pilot_verify-20261220-164036-986304/database_audit.json`. Ramesh Oli approved the pilot verifier at 16:48:24 Nepal time on 20 December 2026. Both the pending-approval and approved snapshots are retained.

The real full databases are in `runs/karuwa/s01/l10_database-20261220-164840-459572/`. Independent verification is in `runs/karuwa/s01/l10_database_verify-20261220-164858-952297/database_audit.json`. Each database contains 28 images. Actual SIFT, learned and hybrid keypoint counts are 75,750, 77,894 and 153,644. Accepted pair counts are 44, 146 and 146, with 1,226, 43,393 and 43,393 pairwise inliers. The full audit reports `pilot_subset: "PASS"`. The pilot audit's `null` value is expected at pilot scope, and its exact image and pair selection is in the registered pilot plan and image manifest.

## Recorded commands

These commands document the completed attempts. The workflow requires a named reviewer to approve the verified pilot before full execution.

```powershell
Set-Location 'C:\FINAL_YEAR_PROJECT\Aakriti'
$env:PYTHONPATH = 'src'
$cfg = 'configs/pipeline/karuwa_s01_phase4b.json'

# Completed pilot commands
.\.venv\Scripts\python.exe -B -m aakriti_pipeline.stages.level10 pilot --config $cfg --execution-class real
.\.venv\Scripts\python.exe -B -m aakriti_pipeline.stages.level10 verify-pilot --config $cfg --execution-class real
```

After review, the reviewer supplies their own name and note.

```powershell
$reviewer = Read-Host 'Named human reviewer'
$note = Read-Host 'Describe the Level 10 pilot evidence you reviewed'
if ([string]::IsNullOrWhiteSpace($reviewer) -or [string]::IsNullOrWhiteSpace($note)) {
    throw 'A named human reviewer and review note are required.'
}
$approvalCode = @'
import sys
from aakriti_pipeline.config import load_config
from aakriti_pipeline.results import export_attempt
from aakriti_pipeline.session import Session

stage, attempt = "l10_database_pilot_verify", 1
with Session(".", load_config(sys.argv[1])) as session:
    print(session.approve(stage, attempt, approver=sys.argv[2], note=sys.argv[3]))
    print(session.guard.to_rel(export_attempt(session, stage, attempt)))
'@
.\.venv\Scripts\python.exe -B -c $approvalCode $cfg ($reviewer.Trim()) ($note.Trim())
if ($LASTEXITCODE -ne 0) { throw 'Approval or research export failed. Check status before retrying.' }
```

The approval returned `PASSED` and exported `l10_database_pilot_verify-a01-passed.json` alongside the historical `needs_approval` snapshot. These commands performed full integration and the independent audit after approval:

```powershell
.\.venv\Scripts\python.exe -B -m aakriti_pipeline.stages.level10 full --config $cfg --execution-class real
if ($LASTEXITCODE -ne 0) { throw 'Full Level 10 import failed' }
.\.venv\Scripts\python.exe -B -m aakriti_pipeline.stages.level10 verify-full --config $cfg --execution-class real
if ($LASTEXITCODE -ne 0) { throw 'Independent full Level 10 verification failed' }
```

All five Level 10 research snapshots are under `results/multi_object_v1/karuwa/s01/real/`. Read the latest attempt status and registered artifact hashes from `runs/karuwa/s01/pipeline_state.json`.

If lineage, pilot basis, executable fingerprints or hashes differ, inspect the state and recorded evidence before any new attempt. A changed basis requires a fresh verified pilot and fresh human review. If a database has SQLite sidecars, close any open connections and investigate before registering or approving it. Database compatibility leaves camera registration and 3D accuracy unverified. Intrinsics are provisional. Karuwa learned and hybrid carry the same geometric evidence, the single Mid–Top bridge remains a reconstruction risk, and metric scale and completeness remain unestablished.
