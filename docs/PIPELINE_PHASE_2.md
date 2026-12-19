# Pipeline Phase 2 — Generalized Levels 1–3 (checkpoint)

Date: 2026-12-20. Scope: Levels 1–3 as reusable, object/session-aware stages on the Phase 1B infrastructure, validated on **synthetic** fixtures only. No real-object experiment, no Buddha re-run, no parameter tuning, no Level 17, no ML training, nothing committed or pushed. The frozen Buddha implementation, data, runs, defense evidence and the frozen manifest were not modified.

## Implementation and files changed
New (all under `src/aakriti_pipeline/` unless noted):
| File | Purpose |
|---|---|
| `methodology.py` | Locked Level 1–3 parameters, `verify_against_original()` (frozen code + executed Buddha artifacts) |
| `research.py` | `ResearchRecord` + `stage_run()` context: complete per-attempt research record, failure preservation |
| `capture.py` | Ring model, declared within-ring order, `UnsupportedCaptureStructure` checks |
| `pairing.py` | Candidate-pair algorithm (port of `aakriti.candidate_pairs`, equivalence-tested) |
| `rembg_worker.py` | Isolated Rembg worker (real U²-Net or labelled mock); never downloads weights |
| `results.py` | Immutable per-attempt result export |
| `stages/common.py`, `level1.py`, `level1_catalog.py`, `level2.py`, `level3.py` | Stage implementations |
| `configs/pipeline/levels_1_3.example.json` | Template (nothing declared that must be object-specific) |
| `tests/aakriti_pipeline/_synthetic.py`, `test_level1/2/3.py`, `test_methodology.py`, `test_results.py`, `test_phase2_infra.py`, `test_phase2_corrections.py` | Synthetic-fixture tests |

Minimal backward-compatible extensions to Phase 1B files: `config.py` (optional `experiment_id`, `within_ring_order`, `segmentation`), `errors.py` (+`UnsupportedCaptureStructure`, `UnsupportedPilotDesign`), `fileio.py` (CSV read tolerates a BOM), `paths.py` (`results_root`/`check_results_write`), `baseline.py` (results namespace is an authorized-addition area), `session.py` (per-attempt write-once data directory, package code as stage script, `operator_inputs/` external inputs, `check_lineage`, `write_text`/`write_rows`/`makedirs`). The 72 Phase 1B tests pass unchanged.

## Algorithms and parameters preserved
Reused unmodified from `src/aakriti`: `ingestion.copy_and_verify`, `image_integrity`, `image_metadata`, `preprocessing.preprocess_image`, `image_quality`, `similarity.difference_hash`, `segmentation_rembg`, `mask_dataset`, `segmentation_grabcut.describe_mask/overlay_background`, `segmentation_sam.mask_agreement`, `foreground_similarity`, `catalog.SCHEMA`. Their SHA-256 is recorded in every research record.

| Item | Value (locked in `methodology.py`) | Verified against |
|---|---|---|
| Preprocessing | long edge 2048, no upscaling, Lanczos, PNG level 6, EXIF orientation normalised | `config.json`, `preprocess_image`, executed `preprocessing_summary.json` |
| Segmentation | Rembg `u2net`, CPU provider, threshold 128, 4 threads (default), scores not probabilities | `binarize_score`/`predict` defaults, executed Buddha `worker_run.json`/`run.json` |
| U²-Net checkpoint | sha256 `8d10d2f3…a912b491` | executed Buddha `worker_run.json`; real runs refuse any other checkpoint |
| Foreground weights | HOG 0.40, dHash 0.30, HSV 0.20, aspect 0.10 | `foreground_similarity.WEIGHTS`, executed Buddha similarity summary |
| Pairing | window 3, adjacent top 6, non-adjacent top 3, directional union, loop closure when declared, no similarity threshold | `candidate_pairs.PARAMETERS`, executed Buddha candidate summary |
| Pilot design | 4 images per ring (12 for three rings) | executed Buddha pilot manifest |
`verify_against_original(".")` returned 13/13 checks passing on this project (run read-only). Candidate selection is asserted identical to the original on randomized inputs for the original bottom/mid/top structure (including a 35/33/28 = 96-image case).

## Configuration and stage execution
Per object/session JSON (see `levels_1_3.example.json`): `rings` with integer `order` (adjacency = order difference 1), `raw_inputs` (project-relative; recommended `data/objects/<object>/<session>/incoming/<ring>/<file>`), `within_ring_order` = `{"basis": "filename_sequence"|"exif_capture_time", "closed_loop": bool}` or `null`, `segmentation` = `{worker_python, cpu_threads, weights_dir, pilot_deviation_approval}`, `approval_stages` = `["l02_pilot", "l02_mask_verification"]`. Model, threshold, weights, window and top-k are **not** configurable. `within_ring_order: null` means image order is not assumed; Level 1 still runs (labels only) and Level 3 refuses with `UnsupportedCaptureStructure`.
```python
from aakriti_pipeline.config import load_config
from aakriti_pipeline.session import Session
from aakriti_pipeline.stages import level1 as L1, level1_catalog as C1, level2 as L2, level3 as L3
cfg = load_config("configs/pipeline/<object>_<session>.json")
with Session(".", cfg) as s:
    for fn in (L1.run_ingestion, L1.run_inspection, L1.run_previews, L1.run_preprocessing, L1.run_quality,
               L1.run_similarity, C1.run_catalog, C1.run_catalog_verification):
        print(fn.__name__, fn(s, execution_class="real"))          # (attempt, status)
    # operator writes data/objects/<o>/<s>/operator_inputs/pilot_manifest.csv (image_id,preview_id,ring)
    L2.run_pilot(s, execution_class="real")                        # -> NEEDS_APPROVAL
    # human: s.approve("l02_pilot", 1, approver="<name>", note="<what was reviewed>")
    L2.run_full_masks(s, execution_class="real"); L2.run_mask_verification(s, execution_class="real")
    # human: s.approve("l02_mask_verification", <attempt>, ...)
    for fn in (L3.run_pairing_inputs, L3.run_foreground_similarity, L3.run_candidates, L3.run_graph):
        fn(s, execution_class="real")
```
Each call returns `(attempt, status)`. Expected research failures (integrity, unsupported structure, pilot design, graph criteria, worker failure) end the attempt `FAILED` with outputs and a research record preserved; inputs that cannot be accepted (missing, modified, stale, superseded, unapproved) are rejected by `start_stage` and raise. `mock=True` (Level 2) uses the labelled deterministic mock worker and is only accepted with `execution_class="synthetic"`; real runs need `segmentation.worker_python` to point to the separate Rembg environment. A stage runner/CLI is Phase 6.

## Artifact contracts (role names)
| Stage | Upstream | Main outputs |
|---|---|---|
| `l01_ingestion` | — | `raw_original`×N (in `data/objects/<o>/<s>/<attempt>/raw/<ring>/`), `ingestion_manifest`, `ingestion_summary` |
| `l01_inspection` | ingestion | `image_integrity`, `image_metadata`, `inspection_summary` (corrupted images → FAILED, blocks progression) |
| `l01_previews` | ingestion, inspection | `preview_index` (preview_id, filename_order, sequence_order/basis), `contact_sheet`/ring |
| `l01_preprocessing` | above | `working_image`×N, `preprocessing_manifest`, `transformations` (jsonl, per-image coordinate transforms) |
| `l01_quality` | preprocessing | `image_quality`, `review_candidates`, `quality_summary` (no rejection) |
| `l01_similarity` | previews, preprocessing | `similarity_hashes`, `similarity_all_pairs` (N(N−1)/2), `similarity_review_pairs` |
| `l01_catalog` / `l01_catalog_verification` | L1 stages | `catalog_db` (SQLite), `catalog_summary` / independent `catalog_verification` |
| `l02_pilot` (approval) | catalog (+verification), operator pilot manifest | `pilot_manifest_used`, `pilot_results`, `score_map`, `mask`, `overlay`, `worker_*`, `pilot_summary` (coverage bounds) |
| `l02_full_masks` | catalog, verification, approved pilot | `mask_manifest`, `review_queue`, `foreground_quality`, `mask`/`score_map`/`overlay`, `mask_summary` |
| `l02_mask_verification` (approval) | + full masks | `mask_verification`, `mask_verification_summary` (degenerate/invalid masks → FAILED) |
| `l03_inputs` | previews, catalog, pilot, full masks, approved verification | `input_manifest`, `pairing_inputs_summary` |
| `l03_similarity` | inputs | `descriptors`, `foreground_similarity`, summary |
| `l03_candidates` | inputs, similarity | `candidate_pairs`, `recovery_pairs`, `candidate_summary` |
| `l03_graph` | inputs, candidates | `node_diagnostics`, `candidate_graph` (GraphML), `graph_summary` |
Every stage also writes `research_record`. Lineage: each stage's recorded upstream inputs must still come from the current PASSED attempt of their stage (`Session.check_lineage`, recursive, one attempt per ancestor); superseded, unapproved, modified or wrong-object/session inputs are rejected.

## Research results storage
`research_record.json` (per attempt, in the attempt directory) holds identity (experiment, object, session, stage, attempt), methodology version, `execution_class` (real|synthetic) and `inference` (actual|mock|not_applicable), parameters, environment (Python, platform, CPU, RAM, package versions), provenance (config/script/reused-module hashes, input hashes), measurements with units, runtime and resources (peak working set where the OS provides it; GPU explicitly "not measured"), artifact hashes, warnings, validation results, human-review status, failure details, observations, limitations and an explicit `unavailable` map. Raw per-image/per-mask/per-pair measurements stay in the CSV/JSONL artifacts; records never replace them.
`results.export_attempt/export_session` copy the record plus verified artifact references (not the artifacts) to `results/<experiment_id>/<object>/<session>/<execution_class>/<stage>-aNN-<status>.json`: exclusive-create, never rewritten; a later approval/supersession adds a new file; failed and superseded attempts are exported; a tampered artifact blocks export. Synthetic and real records live in separate folders. Tested only in temporary projects; nothing was exported for any real object.

## Tests
Command: `PYTHONPATH="src;tests/aakriti_pipeline" .venv/Scripts/python.exe -B -m unittest discover -s tests/aakriti_pipeline`.
Final regression after the review corrections: **Ran 177 tests — 176 passed, 0 failed, 1 skipped** (symlink creation not permitted for this Windows account; the junction test ran). Phase 1B: 72, Phase 2: 80, review-correction regressions: 25 (`test_phase2_corrections.py`). Before the corrections: 152 run, 151 passed, 1 skipped. Coverage: dynamic image/ring counts and other ring structures, configured count enforcement, unsupported/undeclared/ambiguous capture order and small-ring closed loops, corrupted images with original preservation, catalog consistency and a defective-catalog detection, invalid/degenerate/inconsistent masks and threshold consistency, pilot/full-mask approval gates and automated-approver refusal, pilot-design deviation, environment drift, pair uniqueness/exhaustive partition/graph diagnostics and graph failure, equivalence with the original pairing code, provenance, stale/cross-session lineage, failure recording, research-record completeness and safe export. Mock inference is labelled (`inference: mock`, synthetic only) and is never presented as U²-Net.

## Baseline verification
Frozen manifest `buddha-baseline-20261220-023303` (unchanged, 8,941 files). Starting check (inventory r4): PASS, 8,940 re-hashed, 1 authorized deletion (`project_audit.md`), 0 modified.
Pre-documentation check with `phase2-pre-doc.json` (report `baseline-verification-20261220-042654-744522.json`): FAIL — 0 modified, 0 size changes, 42 authorized additions, 0 unauthorized additions, 1 authorized deletion, and 1 unexpected missing protected file: `defense/evidence/research_charts/Linux - Shortcut.lnk` (347 bytes, sha256 `e16fd8dd55682a909ec00603a50d9402122c2303f76fe22d6e18e29705d18bf2`). It was not removed by any Phase 2 command: HEAD moved from `d0fe604` to `a8e72dc` ("Add Buddha defense documentation and research evidence", 04:06) during this phase, that commit omits the shortcut, and the `research_charts` directory was last modified at 04:10. The first final run (`phase2-final.json`, report `…042930-357931.json`) therefore still reported FAIL, and the deletion was deliberately not authorized without the owner.
**Owner authorization.** The project owner then stated in the session that they intentionally deleted this file during defense-folder cleanup and asked for it to be authorized by exact path, SHA-256 and size from the frozen manifest. The revised inventory `phase2-final-r2.json` records two `authorized_deletions` entries: `project_audit.md` (carried forward; sha256 `a28c26c4dc237087d0c9ae5e836118ec820d4f63d6f61b30e4f2c7950e612b4e`, 20,277 bytes) and the shortcut above (reason: defense-folder cleanup, authorized by the project owner's statement). Neither file was recreated, the frozen manifest was not changed, and all earlier inventories and reports are kept. `.gitattributes` differs from the r4 inventory because commit `a8e72dc` added `defense/** -text`; its current hash is recorded in the Phase 2 inventories. The final verification with `phase2-final-r2.json` is stored in `baseline_protection/reports/` (latest file) and reported in the Phase 2 checkpoint.

After the correction patch the baseline was verified again with `phase2-correction-final.json`, which carries forward both authorized deletions (`project_audit.md`, `defense/evidence/research_charts/Linux - Shortcut.lnk`) and lists every added or modified Phase 2/Phase 1B file with its current hash; its report is the latest file in `baseline_protection/reports/`.

## Correction patch after independent review
Targeted fixes; no redesign, no parameter change (weights 0.40/0.30/0.20/0.10, window 3, top 6/3, threshold 128, U²-Net all unchanged).

**1. Capture groups.** `within_ring_order` keeps `basis` and the global `closed_loop` and gains optional `groups` (`{ring: {closed_loop?, supplementary?}}`) and `methodology_approval`. A group inherits the global value unless it overrides it; a `supplementary` group can never be closed (config error), is never treated as a circular ring, and no angles are inferred. Sequential pairing inside it is open (window 3, no loop closure); it joins cross-ring retrieval by its configured `order`, so none of its images is excluded. Configurations without `groups` behave exactly as before (same `to_dict`, same selections, asserted against the original module). **Required methodological approval:** the Karuwa-style *Extra* group (three overhead images) is not part of the preserved three-ring design, so both pilot sampling (`l02_pilot`) and pairing (`l03_inputs`/`l03_candidates`) refuse to run until `within_ring_order.methodology_approval` names the approval reference; the pilot keeps the "4 per ring or all images if fewer" rule (so all 3 Extra images are included). Research records and summaries now store the **executed** `loop_closure_by_ring` per group; the contradictory single `loop_closure` default is no longer written.
**2. Identity and lineage.** Each attempt records `execution_class`, `inference` and `experiment_id`; the session state binds the experiment id and the execution class on first use. A different experiment id in the configuration is rejected when the session opens or an export is attempted; a `real` attempt in a session bound to `synthetic`, or any stage whose upstream attempt carries a different class/experiment, is rejected (`CrossObjectError`/`UpstreamError`), so synthetic/mock-derived results cannot enter real comparisons. `results.export_attempt` uses the recorded identity only and embeds `currency_at_export`. `Session.attempt_currency` and `results.current_status/current_results` classify an attempt as `current`, `stale` (PASSED but built from an upstream attempt that is no longer the current PASSED one), `superseded`, `failed`, `pending_approval` or `running` without changing any record; stale lineage is detected before a result is treated as current. No automatic downstream invalidation or results database was added.
**3. Failure preservation.** Recovering an interrupted attempt now hashes every file left in its run and data directories, registers them as `partial_artifact` (`incomplete: true`) and writes a `failure_summary.json` (status `INCOMPLETE`, measurements and research record explicitly marked unavailable). `export_session` exports such attempts as `record_kind: failure_summary` and collects, rather than aborts on, attempts that cannot be exported (`ExportResult.errors`). When the Rembg worker fails, its logs, worker state, partial results and every mask/score map that exists, matches its recorded hash and has the right grid are registered (`partial_mask`, `partial_score_map`); anything else is left unregistered and listed in the record's warnings.
**4. Rembg safeguards.** The worker hashes the existing checkpoint against the pinned `8d10d2f3…` value *before* importing or initialising the model (`verify_checkpoint`), never downloads, snapshots the weights folder and fails if it changed (`weights_unchanged`). The orchestrator gates every run on `check_worker_provenance` (model/threshold, inference kind, worker script hash equal to the installed worker, providers, checkpoint, pre-init verification, unchanged weights, frozen module hash), and the full run again requires the worker script hash and all other settings to equal the approved pilot's. Real inference remains unexecuted here.

## Known limitations
- Added by the correction patch: interrupted-attempt recovery proves which partial files existed and their hashes, not that they are complete or correct; currency is evaluated when asked (export time or `current_status`), not pushed to old records; attempts recorded before the patch carry no experiment/class labels and cannot be exported; supplementary-group pairing semantics (open sequence, retrieval by configured order) are a methodological choice that needs the owner's approval reference before use.
- Real U²-Net inference was **not** run: `rembg`/`onnxruntime` are not installed in this interpreter (by design, a separate environment) and no real-object experiment was authorized. The worker's real branch is unexercised here; only the mock path, the subprocess protocol, working-directory/output-path validation, and the checkpoint/provider/threshold gates are tested.
- Stage granularity differs from the original scripts: metadata + integrity are one stage; contact sheets are simplified PIL grids (no HTML/zip bundles); pilot review sheets, comparison boards and graph plots are not reproduced (per-image overlays, GraphML and CSV diagnostics are kept).
- Closed-loop sequential pairing requires more than 3 images per ring (the original would raise a self-pair error); smaller rings are reported as unsupported rather than altered. With `closed_loop: false` the loop-closure rule is skipped, which is a documented methodology choice per object.
- `exif_capture_time` ordering is unit-tested but untested on real EXIF; synthetic JPEGs carry no EXIF.
- Preview ids are filename-sorted labels; they equal physical order only when the configuration declares it and the capture protocol supports it. Rotation steps/angles are never inferred.
- Pilot selection is an operator-supplied manifest; there is no automatic sampler. A manifest not matching "4 per ring" blocks unless `pilot_deviation_approval` names an approval.
- Coverage bounds, review flags and similarity scores are diagnostics from one object's data; they are not validated thresholds or calibrated probabilities. Candidate-graph connectivity is not geometric connectivity.
- Lineage checks cover what Levels 1–3 need; downstream invalidation, resume and orchestration are Phase 6. Lock stale-breaking and the Windows symlink test limitation from Phase 1B still apply.
- Catalog image ids hash `[session_id, source path, raw sha256]`; they equal Buddha ids only if the same session id string is used (not needed).

## Proposed Karuwa pilot procedure (needs approval before execution)
1. Confirm, before touching data: ring names/order, per-ring image counts, within-ring order basis (`filename_sequence` vs `exif_capture_time`), whether each ring is a closed 360° loop, and that each ring has more than 3 images. Create `configs/pipeline/karuwa_s01.json` accordingly (`within_ring_order` must be declared, not defaulted).
2. Place photographs under `data/objects/karuwa/s01/incoming/<ring>/` (new files are authorized additions in the `data/objects/` namespace); verify the Phase 2 baseline before and after.
3. Run Level 1 (`execution_class="real"`), inspect `ingestion`/`inspection` records, resolve any corrupted image with the owner (no automatic rejection), review contact sheets and the quality review candidates.
4. Create `operator_inputs/pilot_manifest.csv` (4 images per ring chosen by the operator from the catalog; document the selection reason).
5. Run `l02_pilot` with the separate Rembg environment; a human reviews overlays and approves or rejects with a note; only then `l02_full_masks`, `l02_mask_verification`, and a second human approval.
6. Run Level 3 only after the capture structure is confirmed supported; review the candidate summary and graph diagnostics; treat any failure as a research observation, not a trigger for parameter changes.
7. Export attempt records (`results.export_session`) after review; keep failed and superseded attempts.

## Final approval snapshot correction

Historical approval snapshots are excluded from current results using the recorded state digest. Targeted regression: PASS. The earlier 177-test full regression result remains unchanged.
