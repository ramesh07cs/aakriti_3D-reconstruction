# Pipeline Phase 3 — Levels 4–8

The Phase 3 Python entry points operate on the verified Level 3 candidate graph and the approved Level 2 masks in the same object and session. Each function returns `(attempt, status)`. The original Buddha runners supply the extraction, matching, geometry, and pair-quality algorithms through hash-verified source reuse.

## Stage APIs and evidence

| Module under `aakriti_pipeline.stages` | Run and verification | Artifacts |
|---|---|---|
| `phase3_features` | `run_sift`, `run_superpoint`, `verify_features(source=...)` | Feature manifest, per-image NPZ, overlays, feature audit |
| `phase3_matching` | `run_matching(pilot=...)`, `verify_matching(pilot=...)` | Candidate subset and full recovery CSVs, both match branches, indices, coordinates, scores, original KNN/assignment arrays, pilot overlays, matching summary and audit |
| `phase3_geometry` | `run_geometry(diagnostic_manifest=...)` for pilot, `run_geometry()` for full, `verify_geometry(pilot=...)` | Diagnostic manifest, selection, F/H matrices, estimator and recomputed masks, unique indices, Sampson residuals, homography support, statuses, pilot overlays, geometry audit |
| `phase3_quality` | `run_pair_quality(pilot=...)`, `verify_pair_quality(pilot=...)` | 215-field branch and 410-field paired CSV/JSON, schema, pilot reasons, recovery CSV, quality audit |

Every attempt writes a research record with timestamps, output and input hashes, upstream IDs, settings, code and model provenance, runtime, available resource measurements, warnings, and review state. Phase 3 automatically exports each completed attempt through the session's immutable results API under `results/multi_object_v1/<object>/<session>/<execution_class>/`. Raw evidence stays inside attempt directories. After a human approval or rejection, use `results.export_attempt(session, stage, attempt)` to write the new decision snapshot. `results.export_session` also exports recovered attempts.

## Preserved settings

- SIFT uses the masked OpenCV extractor with `nfeatures=0`, three octave layers, contrast 0.04, edge threshold 10, and sigma 1.6. It checks the rounded foreground pixel and retains up to 4096 features by descending response with stable ties. Weak means fewer than 100 features. Boundary risk is distance at most `5.3 * size + 1` working pixels. Coverage uses the foreground-containing 8×8 grid cells.
- SuperPoint uses the original LightGlue revision `5a650c444718caffc2669dc0094cde908f42dd73` and checkpoint `52b67086…db12c40e`. It uses grayscale /255 without resizing, CUDA device 0, seed 42, deterministic cuDNN and disabled TF32, NMS 4, score threshold 0.0005, and border removal 4. The original foreground filtering retains up to 4096 features in stable score order. The weak threshold is 100 and the boundary cutoff is 32 working pixels. The pilot explicitly names one image per populated capture group.
- SIFT matching uses L2 BFMatcher, ratio strictly below 0.75, and target uniqueness resolved by lowest ratio, then distance, then query index. SuperPoint–LightGlue uses checkpoint `6ff7040d…e7cc551a`, descriptor dimensions 256, nine layers, four heads, flash enabled, mixed precision disabled, depth confidence 0.95, width confidence 0.99, and filter threshold 0.1. Weight checks precede model initialization and the model download function is blocked. Matching uses both similarity extremes per available Level 3 group-pair category, taking a singleton once.
- Geometry sweeps FM_RANSAC and USAC_MAGSAC at 1.0, 1.5, 2.0 and 3.0 working-image pixels over the matching pilot keys plus one explicit diagnostic candidate, with duplicate keys retained once. The full settings come from `runs/geometry-full-20261218-190218-811376/summary.json`: USAC_MAGSAC, 2.0 working-image pixels, 0.999 confidence, 10,000 iterations, seed 42 and one OpenCV thread. Geometry estimates from full matching evidence for both pilot and full and preserves all estimation outcomes.
- Pair-quality uses the original validated field definitions and frozen numerical functions. Selected pilot cases follow the original diagnostic ranking, with small pools limited to available candidates. A successful empty archive keeps the original zero-support and null-statistics semantics. The paired fields preserve shared context and the original deltas with null propagation.

## Matching and pilot acceptance

Matching writes one row per selected pair and branch. A successful zero-correspondence row has `PASS` status, a count of zero, and an auditable empty archive. The per-branch summary records successful executions, the empty subset of those successes, and execution failures. Failed rows retain error type, failing step, available counts, timing, and any recoverable NPZ or overlay as hash-registered partial evidence. A branch initialization failure is recorded across its selected pairs. Any execution failure makes the attempt `FAILED` after its records and summary are written. The matching verifier and geometry entry points require successful matching evidence. Geometry still reports valid insufficient-correspondence and no-model outcomes.

SuperPoint and LightGlue record their effective model configuration, verified checkpoint digest, source revision and implementation digest, inference mode, and runtime environment. Full execution checks the corresponding approved pilot record, and the independent verifier repeats the check against the pilot's source record. Repeatability diagnostics report archive, index, or score differences where applicable. A pilot without the provenance fields introduced by this correction needs a fresh pilot and approval before full execution.

Supplementary groups participate through their approved Level 3 labels. The workflow requires no angles or fabricated camera geometry. The geometry diagnostic manifest supplies the object-specific equivalent of the Buddha diagnostic pair. Its reason should describe the research diagnostic that prompted its inclusion.

## Karuwa execution

Use the existing Karuwa S01 configuration and add `l05_superpoint_pilot_verify`, `l06_matching_pilot_verify`, `l07_geometry_pilot_verify` and `l08_pair_quality_pilot_verify` to `approval_stages`, preserving the Level 2 entries. Copy the two CSV templates from `configs/pipeline/` into the Karuwa session's `operator_inputs` directory. Populate SuperPoint with one approved Level 3 image for each of Bottom, Mid, Top and Extra. Populate geometry with one candidate pair in canonical image-ID order and a written diagnostic reason. Use actual IDs, names and object/session values from the Level 3 manifest.

With the project venv and `PYTHONPATH=src`, use `with Session(".", cfg) as s:` and pass `execution_class="real"` on every call. Advance after checking the returned status.

1. Run and verify SIFT using `source=f.SIFT`.
2. Run SuperPoint with `pilot_manifest`, verify with `source=f.SUPERPOINT_PILOT`, and obtain approval. Run SuperPoint without the manifest and verify with `source=f.SUPERPOINT`.
3. Run and verify matching with `pilot=True`, obtain approval, then run and verify matching with `pilot=False`.
4. Run geometry with `diagnostic_manifest`, verify with `pilot=True`, obtain approval, then run geometry without the manifest and verify with `pilot=False`.
5. Run and verify pair-quality with `pilot=True`, obtain approval, then run and verify with `pilot=False`.

Here `f` refers to `phase3_features`. A human uses `s.approve(stage, attempt, approver, note)` or `s.reject(...)` on a pending verifier after reviewing its upstream evidence. Export the decision with `export_attempt`.

## Verification scope

Run the targeted tests with `.venv/Scripts/python.exe -B -m unittest test_phase3 -v` and the regression suite with `.venv/Scripts/python.exe -B -m unittest discover -s tests/aakriti_pipeline`. Set `PYTHONPATH=src;tests/aakriti_pipeline` in PowerShell. The temporary fixture uses labelled mock SuperPoint and LightGlue and exercises empty successes, individual and complete-branch failures, partial artifact retention, downstream blocking, provenance mismatch, and reported pilot/full differences. CUDA execution and Karuwa Levels 4–8 remain pending.
