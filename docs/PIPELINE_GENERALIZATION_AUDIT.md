# Pipeline Generalization Audit — Buddha-S01 to Karuwa, Pot, Cup, Shivlinga

Date: 2026-12-20. Scope: Levels 0–16. Mode: **read-only static audit** (no files modified, no reconstruction executed, no thresholds/weights/algorithms changed, Level 17 and ML selector training excluded).
Method: `git grep -n` literal scans over 81 tracked scripts and 17 `src/aakriti` modules, plus `config.json`, `configs/*.json`, `STATUS.md`, `docs/`, and targeted code reads. Line numbers below are from the working tree at audit time. Literal scans over-match (e.g. the count `96` may occasionally be unrelated); each listed line is a candidate hardcode, not individually classified. "Clean" means *no* Buddha literal, run ID, 64-hex hash or fixed count matched; it does not prove object neutrality (e.g. `src/aakriti/candidate_pairs.py` is "clean" yet hard-codes the three-ring model).

## 1. Executive summary
- **Coupling.** Of 98 tracked Python files, 68 contain at least one Buddha-specific hardcode: 42 object/session literals, 64 timestamped run-directory references, 39 hard-coded SHA-256 values, 53 fixed counts. All 27 `verify_*` scripts are pinned to the Buddha run chain. 30 files are clean by pattern.
- **Reusable core.** The algorithm modules in `src/aakriti` (except `catalog.py`) and most Level 1 and segmentation scripts are object-agnostic. Level 15's thresholds are already derived at runtime from each cloud's own statistics (only multipliers are constants).
- **What blocks reuse.** (i) Every stage reads upstream outputs by hard-coded run directory and hash, (ii) verifiers compare against Buddha expected values, (iii) three-ring capture model (L3, L12, L13), (iv) Buddha-measured absolute constants (L16 reference spacing, L15 verifier NN median, L2 coverage bounds), (v) the L11 mapper and L14 COLMAP commands are not scripted, (vi) only Buddha raw data exist under `data/raw/`.
- **Existing safety properties to preserve.** Write-once timestamped run directories, hash pins, fail-fast assertions, pilot-to-full gates, independent audit stages, read-only upstream handling.
- **Recommendation.** Introduce a per-object `pipeline_state` and a stage-driven runner that replaces literal pins by state-derived pins **without weakening any check**; keep Buddha's frozen scripts and runs as a read-only legacy baseline (new, versioned scripts rather than in-place edits, because audits pin script hashes).
- **Blockers needing user decisions:** namespace/versioning policy, derivation rule for per-object absolute constants, availability and capture structure of the four new objects' photographs.

## 2. Existing pipeline architecture
### 2.1 Structure
| Layer | Location | Notes |
|---|---|---|
| Algorithm/library modules | `src/aakriti/*.py` (17 files) | catalog, ingestion, preprocessing, quality, similarity, segmentation (GrabCut/SAM/Rembg), foreground similarity, candidate pairs, pair quality, selector, mesh optimization |
| Stage scripts | `scripts/run_*.py`, `ingest_dataset.py`, `preprocess_dataset.py`, … | executed manually; no orchestrator |
| Verifiers | `scripts/verify_level{2..16}_{inputs,checkpoint}.py` (27) | pre-run gates and independent post-run audits |
| Config | `config.json` (L1), `configs/level{9,13,14,16}_*.json` | L3–L8, L10–L12, L15 parameters live in code and per-run `parameters.json`/`summary.json` |
| Data | `data/{raw,processed,reports,metadata}` | Git-ignored; only `data/raw/Buddha` exists |
| Experiments | `runs/<stage>-<timestamp>/` (≈78 directories) | Git-ignored, write-once, flat (no object namespace) |
| External tools | `Tools\COLMAP\COLMAP.bat`, `Tools\rembg-venv`, `weights/` | outside the repository |

### 2.2 Execution model
Each level is a script pair (verifier gate + runner), often with pilot then full mode; outputs are new directories named `<stage>-YYYYMMDD-HHMMSS-ffffff` created with `exist_ok=False`; later stages locate upstream outputs through **hard-coded paths and SHA-256 constants** rather than through a registry. COLMAP mapper (L11) and dense steps (L14) are launched manually from PowerShell; their commands are recorded in run directories but not in tracked scripts.

## 3. Level-wise input and output dependencies
| L | Main inputs (artifact → producer) | Main outputs |
|---|---|---|
| 1 | raw JPEGs (outside repo), `config.json` | verified raw copies, working PNGs + transforms, quality/similarity/visual reports, SQLite catalog |
| 2 | working PNGs, catalog (L1) | 96 masks, score maps, overlays, `mask_manifest.csv`, `review_queue.csv` (+ pilot runs) |
| 3 | PNGs, masks (L1, L2) | `pairing-inputs`, all-pairs similarity, `candidate_pairs.csv`, `recovery_pairs.csv`, graph reports |
| 4 | PNGs, masks, pinned input manifest (L3) | SIFT NPZ archives, `feature_manifest.csv` |
| 5 | same | SuperPoint NPZ archives, manifest |
| 6 | candidate pairs (L3), features (L4, L5) | per-pair match archives per branch, manifests |
| 7 | match archives/manifests (L6) | geometry archives (F, H, inlier masks, residuals), `geometry_manifest.csv` |
| 8 | L3 pairs, L4–L7 archives, masks, catalog quality table | `branch_features.csv`, `paired_features.csv`, schema |
| 9 | L8 tables, L4–L7 archives | decisions, exports (`hybrid`, `learned_baseline`, `sift_baseline`), unified layouts |
| 10 | L9 exports/layouts, features, PNGs | three COLMAP SQLite databases |
| 11 | L10 databases, `data/processed` | three sparse models (`sparse/0`), logs |
| 12 | L11 models | sparse-quality tables/plots, readiness |
| 13 | L11 models, L12 audit | normalised models, aligned comparison models |
| 14 | L13 normalised hybrid model, PNGs, masks (review) | undistorted workspace, depth/normal maps, `fused.ply` |
| 15 | L14 `fused.ply` | cleaned clouds (`full_resolution.ply` primary), diagnostics |
| 16 | L15 `full_resolution.ply` | M0–M6B meshes, comparison, selection, audit |
Chain: L1→L2→L3→{L4,L5}→L6→L7→L8→L9→L10→L11→L12→L13→L14→L15→L16 (Level 8 also needs L1–L7 archives; Level 14 images from L1).

## 4. Hardcoded dependencies (file:line)
Format: `path: lines`. Complete for the scan categories below.

### 4.1 Object and session identifiers
`config.json: 3, 25`; `configs/level13_normalization_v1.json: 4`; `configs/level14_dense_v1.json: 4`; `configs/level16_mesh_optimization_v1.json: 3`; `configs/level9_selector_v1.json: 3`;
`src/aakriti/catalog.py: 75, 76, 77, 85`; `scripts/build_catalog.py: 1`; `compute_foreground_similarity.py: 1, 72`; `generate_candidate_pairs.py: 1, 108`; `run_sift_features.py: 351`; `verify_candidate_graph.py: 188, 373`; `verify_level2_checkpoint.py: 47, 80`; `verify_level3_inputs.py: 1, 100, 197, 258, 353, 354`; `verify_level6_inputs.py: 226`; `verify_level7_inputs.py: 279`; `verify_level9_checkpoint.py: 467`; `verify_level10_inputs.py: 316, 326`; `verify_level11_inputs.py: 292`; `verify_level12_inputs.py: 357`; `verify_level12_checkpoint.py: 547`; `verify_level13_inputs.py: 34, 170`; `verify_level13_checkpoint.py: 751`; `verify_level14_inputs.py: 219, 391, 531`; `verify_level14_workspace.py: 658`; `verify_level15_inputs.py: 225`; `verify_level15_checkpoint.py: 758`; `verify_level16_inputs.py: 328, 419`; `verify_level16_checkpoint.py: 337`;
output-JSON/labels: `run_level12_camera_quality.py: 595`; `run_level12_comparison.py: 417`; `run_level12_extraction.py: 605`; `run_level12_reprojection.py: 580`; `run_level12_sparse_geometry.py: 626`; `run_level13_alignment.py: 718`; `run_level13_normalization.py: 68, 745`; `run_level14_dense_cloud_quality.py: 151`; `run_level15_clustering.py: 503`; `run_level15_diagnostics.py: 150, 410`; `run_level15_normal_preparation.py: 610`; `run_level15_outlier_removal.py: 501`; `run_level16_density_trimming.py: 462`; `run_level16_depth9_diagnostics.py: 271`; `…_fast.py: 308`; `run_level16_mesh_diagnostics.py: 271`; `run_level16_poisson_depth9.py: 168`; `run_level16_poisson_pilot.py: 168`; `select_level16_mesh.py: 105`.

### 4.2 Fixed image, ring and pair counts (candidate lines)
`build_catalog.py: 38`; `src/aakriti/catalog.py: 36, 113`; `src/aakriti/mask_dataset.py: 82`; `compute_foreground_similarity.py: 66, 67, 69, 129, 179`; `generate_candidate_pairs.py: 102, 180`; `run_sift_features.py: 337, 338, 339, 562, 597, 599, 603`; `run_superpoint_features.py: 112, 113, 117`; `run_level6_matching.py: 31, 66`; `run_level7_geometry.py: 62`; `run_level8_pair_quality.py: 111, 180`; `run_level9_selector_pilot.py: 105, 141, 158, 399, 422`; `run_level9_selector_full.py: 1, 5, 30, 42, 112, 114, 306, 308, 317, 318, 350`; `test_level9_selector.py: 55, 56, 57, 234`; `run_level10_database_pilot.py: 64, 68`; `run_level10_database_full.py: 23, 24, 25, 107, 111, 132, 261, 265, 267, 268`; `run_level12_extraction.py: 399`; `prepare_level14_pilot.py: 125, 175`; `run_level14_full_quality.py: 146, 148, 309`; `verify_candidate_graph.py: 188, 361, 390, 395`; `verify_level2…16_*`: `level2: 48, 63, 66, 86`; `level3: 169, 222`; `level4: 110, 133, 169, 175, 193`; `level5: 230, 552, 555, 556, 565, 597`; `level6_inputs: 70, 71, 76, 232, 270, 271, 275`; `level6_checkpoint: 206, 211, 225`; `level7_inputs: 207, 274, 281, 316`; `level7_checkpoint: 197, 198, 255, 256, 259, 277, 278, 282`; `level8_inputs: 180, 229, 230, 256, 261, 273, 291, 347, 348, 358, 359`; `level8_checkpoint: 231, 237, 269, 303, 311, 312`; `level9_inputs: 232, 234, 235, 236, 251, 260, 294, 326, 419, 420, 483, 500`; `level9_checkpoint: 45, 46, 215–218, 220, 283, 378, 389, 434, 454, 470–474, 484–486, 491`; `level10_inputs: 27, 145, 183, 184, 186, 208, 243, 245, 250, 296, 297`; `level10_checkpoint: 33–35, 135, 139, 142, 154, 173, 292, 298`; `level11_inputs: 38–40, 158, 162, 163, 179, 204, 247, 255`; `level12_inputs: 42–44, 48–50, 99, 106, 109`; `level12_checkpoint: 46, 47, 240`; `level13_inputs: 157`; `level14_inputs: 397, 453, 454, 457`; `level14_workspace: 222, 245, 285, 602, 603`; `level15_inputs: 31`; `level15_checkpoint: 255, 258, 322, 335, 396, 412, 495, 676, 677`; `level16_inputs: 332, 333, 364, 370, 463, 464`.
Ring-split literals (35/33/28, BOTTOM-/MID-/TOP- IDs, ring maps): `generate_candidate_pairs.py: 118–120`; `ingest_dataset.py: 116` (`centered`→`mid`); `inventory.py: 45`; `run_level7_geometry.py: 67, 88` (BOTTOM-030/MID-019); `run_level9_selector_full.py: 78`; `run_sift_features.py: 345`; `run_superpoint_features.py: 49–51, 123`; `verify_candidate_graph.py: 367`; `verify_level2_checkpoint.py: 17`; `verify_level3_inputs.py: 36–38`; `verify_level4_checkpoint.py: 19`; `verify_level5_checkpoint.py: 241, 602`; `verify_level6_inputs.py: 38`; `verify_level7_inputs.py: 278, 309, 310`; `verify_level9_inputs.py: 341`; `verify_level9_checkpoint.py: 381`; `verify_level10_inputs.py: 213`; `verify_level11_inputs.py: 159`; `verify_level12_inputs.py: 116`; `verify_level13_inputs.py: 23–25` (SIFT ring registration {0,12,8}); `src/aakriti/candidate_pairs.py: 6–9, 89, 90` (`RING_LEVEL`); `src/aakriti/catalog.py: 112`.

### 4.3 Expected-result tables and derived counts inside runners
`run_level10_database_full.py: 22–25` (`EXPECTED`: pairs/inliers/keypoints per group), `114, 154`; `run_level13_alignment.py: 32–34, 106, 136, 295, 297, 474, 669–671` (expected registered images/points/observations; 96 vs 20 common cameras); `run_level15_clustering.py: 45` and `run_level15_normal_preparation.py: 39` (`SOURCE_COUNT` 633604 / 633059); `verify_level15_inputs.py: 31` (NN median constant, raw cloud count); L16: `run_level16_poisson_*.py: 70`, `run_level16_depth9_diagnostics*.py: 85`, `run_level16_mesh_diagnostics.py: 85`, `run_level16_density_trimming.py: 130`, `run_level16_topology_repair.py: 121`, `run_level16_component_repair.py: 230`.

### 4.4 Hard-coded run directories (`runs/<stage>-<timestamp>…`)
`build_catalog.py: 17–19`; `compute_foreground_similarity.py: 31`; `generate_candidate_pairs.py: 28, 33`; `run_sift_features.py: 19`; `run_superpoint_features.py: 26`; `run_level6_matching.py: 12, 14–17`; `run_level7_geometry.py: 8–11`; `run_level8_pair_quality.py: 22`; `run_level9_selector_pilot.py: 28`; `run_level9_selector_full.py: 27`; `test_level9_selector.py: 24, 26`; `run_level10_database_pilot.py: 14, 15`; `run_level10_database_full.py: 14, 15, 18`; `run_level12_{camera_quality 36, comparison 42, extraction 29, reprojection 28, sparse_geometry 40}.py`; `run_level13_alignment.py: 18`; `run_level13_normalization.py: 20`; `run_level13_plots.py: 20, 25, 30`; `prepare_level14_pilot.py: 23, 24`; `run_level14_dense_cloud_quality.py: 16, 17`; `run_level15_{clustering 37, diagnostics 30, normal_preparation 31, outlier_removal 28}.py`; `run_level16_{component_repair 22, 30, 38; density_trimming 25, 29; depth9_diagnostics 13; depth9_diagnostics_fast 13; mesh_diagnostics 13; poisson_depth9 14; poisson_pilot 14; topology_repair 23, 31}.py`; `select_level16_mesh.py: 22`; `view_level16_{depth9_mesh 12, optimized_candidates 10, raw_mesh 12}.py`;
verifiers: `verify_candidate_graph.py: 26, 31`; `verify_level3_inputs.py: 19, 22`; `verify_level4_checkpoint.py: 15`; `verify_level5_checkpoint.py: 16, 18, 21, 25`; `verify_level6_inputs.py: 23–26`; `verify_level6_checkpoint.py: 15–21`; `verify_level7_inputs.py: 20–27`; `verify_level7_checkpoint.py: 17–20, 185, 187`; `verify_level8_inputs.py: 20–28, 232–234, 237`; `verify_level8_checkpoint.py: 21–23`; `verify_level9_inputs.py: 25–28`; `verify_level9_checkpoint.py: 22–27`; `verify_level10_inputs.py: 25`; `verify_level10_checkpoint.py: 15–20`; `verify_level11_inputs.py: 22–24`; `verify_level12_inputs.py: 16, 20, 35, 41, 47`; `verify_level12_checkpoint.py: 19, 23, 27, 31, 35, 39`; `verify_level13_inputs.py: 18, 20`; `verify_level13_checkpoint.py: 18, 23`; `verify_level14_inputs.py: 34, 43, 46`; `verify_level14_workspace.py: 20`; `verify_level15_inputs.py: 21, 22`; `verify_level15_checkpoint.py: 20, 21, 32, 37, 42, 47, 52`; `verify_level16_inputs.py: 23, 30`; `verify_level16_checkpoint.py: 33, 37, 41, 45, 49, 53, 57, 61, 65, 71, 73, 75`.

### 4.5 Hard-coded SHA-256 values
Runners: `run_level7_geometry.py: 12`; `run_level8_pair_quality.py: 23–25`; `run_level9_selector_pilot.py: 29`; `run_level9_selector_full.py: 28, 29`; `test_level9_selector.py: 25, 27, 28`; `run_level10_database_pilot.py: 16, 17`; `run_level10_database_full.py: 16, 17, 19`; `run_level13_plots.py: 22, 27, 32`; `run_level16_density_trimming.py: 33, 37`; `run_level16_topology_repair.py: 27, 35`; `run_level16_component_repair.py: 26, 34, 42`; `run_level16_poisson_{pilot,depth9}.py: 16`; `run_level16_{mesh_diagnostics,depth9_diagnostics,depth9_diagnostics_fast}.py: 15`; `select_level16_mesh.py: 26, 32, 40`; `compute_foreground_similarity.py: 34` (`EXPECTED_HASH`).
Verifiers: `verify_level2_checkpoint.py: 16`; `verify_level3_inputs.py: 26, 29–32`; `verify_level4_checkpoint.py: 16–18`; `verify_level5_checkpoint.py: 173`; `verify_level6_inputs.py: 28, 30–36`; `verify_level7_inputs.py: 29–37, 39–41`; `verify_level7_checkpoint.py: 22, 23, 25`; `verify_level8_inputs.py: 30–42, 44, 45`; `verify_level8_checkpoint.py: 25–30`; `verify_level9_inputs.py: 31–34, 37–39`; `verify_level9_checkpoint.py: 32–41`; `verify_level10_inputs.py: 26`; `verify_level10_checkpoint.py: 22–25, 28, 29, 38–40`; `verify_level11_inputs.py: 27–29, 32–34, 43, 44`; `verify_level12_inputs.py: 26, 28, 30`; `verify_level12_checkpoint.py: 20, 24, 28, 32, 36, 40`; `verify_level13_inputs.py: 19, 21`; `verify_level13_checkpoint.py: 29, 31`; `verify_level16_checkpoint.py: 34, 38, 42, 46, 50, 54, 58, 62, 66, 72, 74, 76, 141, 149`; `view_level16_*: 14–15`.

### 4.6 Absolute paths, tools, and measured constants
`scripts/run_level14_dense_cloud_quality.py:11` (absolute project root); COLMAP and Rembg locations only in docs and run records (`docs/ENVIRONMENT.md`, `docs/LEVEL_2_*.md`); `configs/level14_dense_v1.json` (`colmap_path`, `primary_model`, `fallback_model`, `comparison_model` = Buddha run paths); `configs/level13_normalization_v1.json` (`source_inputs_run`, hash); `configs/level16_mesh_optimization_v1.json` (`reference_point_spacing 0.000611412884`); `configs/level9_selector_v1.json` (`analysis_run`, `source_full_run`, hashes); `scripts/verify_level15_inputs.py: 41` (NN median 0.0006119945); L2 coverage bounds are derived from the 12 Buddha pilot masks in `run_rembg_dataset.py` (pilot results) and recorded in the run.
**Already derived at runtime (object-agnostic multipliers):** L15 cluster voxel (`run_level15_clustering.py: 135`), protected box (149–150), voxel = 2 × NN median and normal radius = 2 × P95 (`run_level15_normal_preparation.py: 446–447`), L15 radius percentile (P99).

### 4.7 Documentation coupling
`STATUS.md` (single global Buddha status, stale header); `docs/LEVEL_*` mix method text and Buddha results/pins; `docs/ENVIRONMENT.md` paths; `README.md` Buddha instructions.

## 5. Reusable and non-reusable scripts
| Class | Files | Condition |
|---|---|---|
| **A. Reusable as-is** | `src/aakriti/{image_integrity, image_metadata, image_quality, ingestion, preprocessing, similarity, foreground_similarity, pair_quality, selector, mesh_optimization, segmentation_grabcut, segmentation_sam, segmentation_prompts, segmentation_rembg, mask_dataset}.py` | `selector.py` requires its config; `mask_dataset.py` takes pilot bounds as an argument (line 82 has a count) |
| **B. Largely reusable, verify object parameter** | `ingest_dataset.py`, `inspect_metadata.py`, `generate_contact_sheets.py` (all take `--object`), `preprocess_dataset.py`, `assess_quality.py`, `review_pairs.py`, `verify_dataset.py`, `run_rembg_{pilot,dataset,worker}.py`, `run_grabcut_pilot.py`, `run_sam_{pilot,refinement}.py`, `run_level14_pilot_quality.py` | read `config.json` or upstream run; `ingest_dataset.py:116` aliases `centered`→`mid`; segmentation pilots are interactive/hand-prompted |
| **C. Require parameterization** | `catalog.py` + `build_catalog.py` (rewrite); `compute_foreground_similarity.py`, `generate_candidate_pairs.py`, `candidate_pairs.py` (ring model); `run_sift_features.py`, `run_superpoint_features.py`; `run_level6_matching.py`, `run_level7_geometry.py`, `run_level8_pair_quality.py`; `run_level9_selector_{pilot,full}.py`, `test_level9_selector.py`; `run_level10_database_{pilot,full}.py`; `run_level12_*` (5); `run_level13_{normalization,alignment,plots}.py`; `prepare_level14_pilot.py`, `run_level14_{full_quality,dense_cloud_quality}.py`; `run_level15_*` (4); `run_level16_*` (8 incl. selection) | replace literals by state/manifest-derived values; keep algorithms and constants |
| **D. Verifiers: rebuild as state-driven** | all 27 `verify_level*` scripts | keep every check; source expected values from the object's own upstream summaries |
| **E. Missing wrappers** | L11 `mapper`; L11 audit; L14 `image_undistorter`, `patch_match_stereo`, `stereo_fusion`; Level 0 verification scripts (deleted in commit `2389023`) | new tracked scripts reproducing the recorded invocations |
| **F. Leave as Buddha legacy** | `view_level16_*`, `run_level16_depth9_diagnostics.py` (superseded), `.bak`/`.pilot`/`.before_fix` leftovers, `reference/` | not part of generalization |

## 6. Required parameterization changes (no change to algorithms or research parameters)
1. **Identity:** replace object/session literals with `--object`/`--session` read from a per-object config; derive output labels from them.
2. **Counts:** derive image, ring, pair, record counts from the object's manifests; assert *consistency with upstream summaries* (e.g. `len(pairs) == candidate_summary.candidate_pairs`), never against Buddha constants.
3. **Pins:** replace hash/run constants by values read from `pipeline_state.json`; verifiers must still re-hash every upstream file.
4. **Expected-result tables** (L10 `EXPECTED`, L13 `EXPECTED`, L9 pilot tables): compute from the upstream stage output of the *same object*.
5. **Ring model:** make ring names, ordering levels and per-ring minimums configurable; define behaviour for fewer than three rings (L3 retrieval, L12 ring statistics, L13 up-axis policy). Defaults must reproduce Buddha behaviour exactly.
6. **Per-object derived constants:** L16 `reference_point_spacing` and the L15 verifier's NN median must be derived from the object's cleaned cloud with the same rule as Buddha; L2 coverage bounds from that object's own pilot. **Needs user approval of the derivation rule.**
7. **Config extraction:** move parameters currently in code (L3, L4–L8, L10, L12, L15) to a `configs/pipeline_defaults.json` that reproduces current values exactly.
8. **Paths and tools:** resolve `ROOT` from the file location (fix `run_level14_dense_cloud_quality.py:11`); read COLMAP and Rembg locations from config/environment.
9. **Output namespace:** `runs/<object>/<session>/<stage>-<timestamp>/` for new objects; Buddha stays legacy.
10. **Remove "latest compatible run" selection** (e.g. `build_catalog.py:22` globs `similarity-*/summary.json`); inputs must come from the state.
11. **Naming/labels** (plot titles, JSON `"object"` fields) from the object ID.

## 7. Proposed unified pipeline runner
### 7.1 Components
- **State store:** `<namespace>/pipeline_state.json` per (object, session): for each stage — status (`PENDING/RUNNING/PASSED/FAILED/NEEDS_APPROVAL/SUPERSEDED`), attempt id, run directory, summary hash, script hash, parameter hash, upstream references with hashes, timestamps, versions.
- **Stage registry:** per stage: inputs (artifact refs), outputs, command, pre-gate (`verify_levelN_inputs`), post-gate (`verify_levelN_checkpoint`), approval requirement, resource preflight (RAM, GPU, disk, tool versions), timeout.
- **CLI:** `aakriti run --object <name> --session <id> [--from L3 --to L8] [--stage L7] [--dry-run] [--resume] [--status]`; a `--check-pins` mode that reports remaining literals without executing.
- **Gates:** pre-gate → run → post-gate; failure of any gate stops the run; no bypass flag. Human steps (mask approval, visual review, pilot approval) are explicit `NEEDS_APPROVAL` states that never auto-pass.
- **Logging:** JSONL event log + per-stage stdout/stderr, command line, parameters, library versions (extending the existing `parameters.json` practice).
- **Failure detection:** non-zero exit, missing/empty outputs, empty run directories (the two empty L16 diagnostic runs were never flagged), verifier FAIL, timeout, resource preflight failure, object-ID mismatch in any consumed artifact.
- **Resume:** a stage is skipped only if state, upstream hashes and script hash all match; otherwise a new attempt directory is created, the previous attempt marked `SUPERSEDED`, nothing overwritten.
- **Safety:** per-object lock; writes restricted to the object namespace (never Buddha legacy runs, `defense/`, `project_audit.md`); reads of Buddha artifacts refused unless explicitly cross-referenced.
- **COLMAP stages:** wrapper scripts for the L11 mapper and L14 undistort/PatchMatch/fusion that emit the same invocation records as the existing manual runs.

### 7.2 Stage graph
L1 → L2 (approval gate) → L3 → L4 ∥ L5 → L6 → L7 → L8 → L9 → L10 → L11 → L12 → L13 → L14 (pilot → approval → full → fusion) → L15 → L16, with the existing pilot/full splits preserved.

## 8. Implementation sequence
1. **Freeze the Buddha baseline:** hash manifest of `runs/`, `data/`, `scripts/`, `src/`, `configs/`; git tag; back up the untracked `defense/`, `project_audit.md`, `docs/PIPELINE_GENERALIZATION_AUDIT.md` and Git-ignored data.
2. **Foundation package:** shared helpers (SHA-256, `require`, CSV/JSON, state store, path resolver), object/session config, `--check-pins` audit (acceptance metric: literal count per script).
3. **L1–L3** (object-aware catalog and manifests; manifest-derived counts; configurable ring model with Buddha-identical defaults).
4. **L4–L8.**
5. **L9–L10.**
6. **L11 wrapper, then L12–L13.**
7. **L14 wrapper, then L15–L16.**
8. **Runner** (state, gates, resume, logging) over the parameterized stages.
9. **Regression:** re-run Buddha in a new namespace and compare to the frozen manifest (requires user approval; COLMAP/GPU stages may not be bit-reproducible, so define tolerances beforehand).
10. **Pilot a second object** level by level with approval checkpoints.
Work in new, versioned files (or defaults that reproduce legacy behaviour); do not edit frozen Buddha scripts in place.

## 9. Risks, blockers and validation requirements
### 9.1 Risks
| Risk | Why it matters | Mitigation |
|---|---|---|
| Reusing Buddha artifacts | hard-coded run IDs/hashes; `build_catalog.py:22` "latest" glob | object-ID check on every consumed artifact; namespace isolation; no glob-based discovery |
| Vacuous verification after removing literals | checking against whatever was produced hides errors | compare to the same object's upstream summary; keep independent audits and re-hashing |
| Script edits break Buddha audit chain | audits pin runner/verifier SHA-256 (L8, L9, L10, L11) | version new scripts; keep originals frozen and tagged |
| Ring assumptions | L3 `RING_LEVEL`, L12 per-ring stats, L13 up-axis need top and bottom rings; handoff shows only top-ring samples for the other objects | configurable ring model; explicit failure modes; confirm capture structure |
| Algorithmic failure on new objects | handoff expects symmetry/low texture (pot, cup, Shivlinga) and reflectivity (Karuwa); SIFT, appearance-based pairing and U²-Net masks may fail | treat as research findings; no parameter changes without approval |
| Buddha-measured constants | L16 reference spacing, L15 NN median, L2 bounds | derive per object by the same rule (user approval) |
| Unscripted COLMAP steps | block automation and reproducibility | wrappers recording invocations |
| Hardware limits | ≈3.4 GiB free RAM at L14/L16 preflight, 6 GB VRAM | sequential execution, preflight checks |
| Evidence in Git-ignored dirs | new results not on GitHub | backup policy |
| Carried-over inconsistencies | L14 config vs executed (8 vs 12 views, cache options), `component_removal` vs M6B, stale `STATUS.md` header, SAM-points docs | resolve before generalizing |
| Provisional intrinsics and mask approval | affect all objects | keep approval gates; no auto-approval |

### 9.2 Blockers (need user decisions)
1. Namespace and versioning policy (§6.9, §8).
2. Derivation rule for per-object absolute constants (§6.6).
3. Availability and capture structure (rings, counts, order) of the Karuwa, Pot, Cup and Shivlinga photographs; `data/raw/` currently holds only Buddha.
4. Approval to execute the Buddha regression re-run (§8.9) and tolerances for non-deterministic stages.

### 9.3 Validation requirements
- **Static:** `--check-pins` reports zero Buddha literals in generalized stage code; every consumed artifact carries the expected object/session ID.
- **Behavioural equivalence:** generalized stages with Buddha inputs reproduce recorded Buddha summaries (counts exactly; hashes where deterministic; defined tolerances elsewhere); all existing verifiers' checks preserved.
- **Integrity:** upstream hash re-verification at every stage; independent audit stages untouched in scope; no weakening of quality gates.
- **Safety:** Buddha runs unchanged (hash manifest), runner refuses writes outside its namespace; failure injection tests (missing output, wrong-object artifact, corrupted hash, empty run directory) must stop the run.
- **Scope:** no change to algorithms, thresholds, weights or research parameters; Level 17 and ML selector training remain out of scope.
