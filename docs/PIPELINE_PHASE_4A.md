# Aakriti Phase 4A — Generalized Level 9

Level 9 selects one eligible detector branch per candidate pair and exports separate SIFT, SuperPoint–LightGlue and hybrid evidence for future reconstruction. It uses verified Phase 3 state and preserves every rejected decision and the inactive recovery pool. Real Karuwa S01 execution, pilot approval and independent full verification are complete. See the [verified closure](PIPELINE_PHASE_4A_CLOSURE.md) and [Level 10 handoff](PIPELINE_PHASE_4B_HANDOFF.md).

## Policy and evidence

The generalized `configs/pipeline/level9_policy_v1.json` records a separate experiment profile. Its numerical settings equal the frozen selector policy. A verified matching result needs an estimated valid F with sv3/sv2 < 1e-6 and sv2/sv1 > 1e-12, at least 15 unique inliers, an inlier ratio of at least 0.25, foreground occupancy of at least 0.10 at both endpoints, strictly positive hull coverage and valid inlier residuals within 2.0 working pixels.

The heuristic utility combines clipped log support with saturation at 200, minimum endpoint coverage and the P90 residual term, weighted 0.35, 0.25 and 0.40. At ties within 1e-12, priority goes to higher support, higher coverage, lower P90 and then ascending branch name. The inherited warning thresholds are 0.15 for boundary-risk fraction and 0.0 for near-duplicate fraction. Warnings are logged separately from eligibility. Utility scores are uncalibrated.

Session lineage, identity, artifact roles and digests bind inputs to the current approved Level 3–8 evidence. The runner cross-checks sample dimensions, native coordinates, matching and geometry identity, Level 8 schemas and the archive-derived inlier evidence. It uses the frozen selector for decisions and index mapping. The independent verifier uses the hash-pinned frozen audit to reconstruct decisions and independently verify graph connectivity by traversal and deletion checks. It also reconstructs native and unified indices directly and reads back all selected archives. The policy snapshot, input fingerprint and implementation digests are compared with the approved pilot before a full run. Pilot decisions, feature layouts and correspondence arrays must agree with the full output on their common scope.

## Outputs

- `policy.json`, `basis.json`, `design.json` and the research record document the numerical policy, runtime, source attempts and diagnostic scope.
- `decisions.json` records both eligibility decisions, rejection reasons, warnings, observed estimation status, utility components, strategy, score gap and tie-breaking.
- `layout_manifest.csv` and per-image archives retain native SIFT and learned arrays and their stable SIFT-then-learned layout. Baseline archives use native index spaces. Hybrid archives use unified indices. Per-pair correspondence archives preserve selected common inliers on the geometry uniqueness subset and carry the native indices, unified indices, coordinates, residuals and F.
- `summary.json` distinguishes the candidate graph from the three eligibility and selection graphs. Every graph includes all image nodes, component sizes, isolated images, bridges, articulation points and capture-group edge counts. Pilot eligibility graphs cover the pilot subset. The final graph covers all candidates.
- `recovery_pairs.csv` preserves the existing bytes and SHA-256. `selector_audit.json` records the independent audit. Each stage attempt has its own session-scoped run and immutable research export.

## Karuwa execution record

The separate operator config `configs/pipeline/karuwa_s01_phase4a.json` preserves the Karuwa Phase 3 settings and adds the Level 9 pilot verification gate. The pilot used the verified Level 8 diagnostic cases and the named pairs below. These commands document the completed pilot.

```powershell
Set-Location 'C:\FINAL_YEAR_PROJECT\Aakriti'
$env:PYTHONPATH = 'src'
$level9Config = 'configs/pipeline/karuwa_s01_phase4a.json'
.\.venv\Scripts\python.exe -B -m aakriti_pipeline.stages.level9 pilot --config $level9Config --execution-class real --diagnostic 'TOP-007/MID-010' --diagnostic 'MID-008/TOP-008'
if ($LASTEXITCODE -ne 0) { throw 'Level 9 pilot failed' }
.\.venv\Scripts\python.exe -B -m aakriti_pipeline.stages.level9 verify-pilot --config $level9Config --execution-class real
if ($LASTEXITCODE -ne 0) { throw 'Level 9 pilot verification failed' }
```

The pilot runner reported `PASSED`. Its verifier initially reported `NEEDS_APPROVAL` before Ramesh oLI approved attempt 1 through `Session.approve`. The pending and approved snapshots are both retained. The subsequent `full` and `verify-full` runs passed at attempt 1 with the approved policy and configuration.

The full run evaluated 318 candidates, selected LightGlue for 146, selected SIFT for zero, and rejected 172. Hybrid and learned baseline exports contain the same pairwise evidence for Karuwa, with different active keypoint index spaces. The Mid–Top bridge remains the single learned and hybrid bridge, and MID-008/TOP-008 retains the LightGlue `F_ESTIMATION_ERROR` as rejection evidence. Camera registration, reconstruction accuracy and surface completeness remain open.

## Tests

The frozen `scripts/test_level9_selector.py --self-test` runs the original synthetic policy and mapping cases. The generalized tests exercise strict boundaries, geometry errors, isolated nodes, layout identity, artifact digest and session rejection, recovery preservation, approval blocking, pilot/full provenance and an independent audit failure for a hash-registered but incorrect decision. The integration fixture uses temporary Phase 3 and Phase 4A outputs with synthetic learned evidence.
