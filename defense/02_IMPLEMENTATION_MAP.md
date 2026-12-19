# 02 — Implementation Map (Levels 0–16)

Scope: where each pipeline stage lives in the codebase, what is custom versus third-party, and what is not implemented. Pipeline behaviour and numeric results are in `defense/01_PIPELINE_AND_DATA_FLOW.md` and later documents and are not repeated.
Evidence: `defense/PROJECT_AUDIT.md`, `project_audit.md`, `git ls-files`, module docstrings/function lists and import lists of every tracked script (read this session), `configs/*.json`, `config.json`. Script bodies were not read end to end; responsibilities were confirmed from docstrings, function names, imports, constants and run-output names. Nothing was executed.
Note: `defense/00_PROJECT_OVERVIEW.md` is referenced by the brief but does not exist in the repo.

Status tags: **IMPLEMENTED** (executed, checkpoint recorded) · **CONDITIONAL** (executed, open condition) · **EXPERIMENTAL** (pilot/diagnostic only) · **MANUAL** (executed outside tracked scripts) · **PENDING**.

## 1. Project directory structure

| Path | Purpose | Tracked in Git? |
|---|---|---|
| `src/aakriti/` | 17 importable modules (3,141 lines) for Levels 1–3, 8, 9, 16 | Yes |
| `scripts/` | 81 tracked Python scripts: `run_*` (executors), `verify_*` (gates/audits), `view_*` (interactive viewers), `test_level9_selector.py`, helpers | Yes (plus untracked `.bak`/`.pilot`/`.before_fix` leftovers) |
| `configs/` | 4 JSON configs: `level9_selector_v1.json`, `level13_normalization_v1.json`, `level14_dense_v1.json`, `level16_mesh_optimization_v1.json` | Yes |
| `config.json` | Level 1 dataset config (objects, rings, preprocessing, folder names) | Yes |
| `docs/` | Per-level method/run/handoff docs (`LEVEL_N.md`, `_RUN.md`, `_HANDOFF.md`), `ENVIRONMENT.md`, `Aakriti-Handoff.md` | Yes |
| `STATUS.md`, `README.md` | Global status log; Level-0 start note | Yes |
| `requirements-{core,gpu,matching,reconstruction,lock}.txt` | Layered dependency lists and exact lock | Yes |
| `tests/` | Empty | — |
| `defense/` | Defense documentation (audits, this map) | Created for defense |
| `data/` | `raw/` JPEGs, `processed/` PNGs, `reports/` Level 1 outputs, `metadata/` SQLite catalog, `masks/` (empty) | **No** (`/data/` ignored) |
| `runs/` | ~78 timestamped experiment directories (Levels 2–16) plus `verification-backups/` | **No** (`/runs/` ignored) |
| `weights/` | `sam_vit_b_01ec64.pth`, `rembg/u2net.onnx` | **No** |
| `reference/` | Earlier Level-0 diagnostic template and sample results | **No** |
| `.venv/` | Python 3.11.7 environment | **No** |
| Outside repo | `C:\FINAL_YEAR_PROJECT\Tools\COLMAP`, `Tools\rembg-venv`, `verification_scripts\`, `Module_reports\`, source dataset | n/a |

Separation of concerns: implementation (`src/`, `scripts/`) · configuration (`configs/`, `config.json`, per-run `parameters.json`) · datasets (`data/`) · documentation (`docs/`, `STATUS.md`, `defense/`) · experimental outputs (`runs/`, `data/reports/`). Outputs are never written into `src/`, `scripts/` or `docs/`; each run creates a new directory (`mkdir(exist_ok=False)` pattern, timestamp `YYYYMMDD-HHMMSS-ffffff`) named by stage prefix.

Script naming convention: `run_levelN_*` = executor; `verify_levelN_inputs.py` = pre-run gate (often also writes an `*-inputs-*` run); `verify_levelN_checkpoint.py` = post-run independent audit (writes `*-audit-*` for L6–L10, L12, L13, L15, L16). Levels 1–5 predate this convention and use descriptive names (`ingest_dataset.py`, `run_sift_features.py`, …).

## 2. Technology stack

| Technology | Version (recorded) | Role in Aakriti | Device |
|---|---|---|---|
| Python | 3.11.7 | Orchestration of all stages | CPU |
| NumPy / SciPy / Pandas | 1.26.4 / 1.15.3 / 2.3.3 | Arrays, KD-trees (`cKDTree`, L15/L16), statistics, tables (L12) | CPU |
| Pillow | 12.2.0 | Image decode, resize, PNG writing, overlays, contact sheets | CPU |
| OpenCV | 4.11.0 | SIFT (L4), BFMatcher (L6), `findFundamentalMat` USAC_MAGSAC (L7), GrabCut (L2), HOG/HSV/Laplacian (L1/L3) | CPU |
| PyTorch + CUDA | 2.9.1+cu126 / 12.6 | SuperPoint, LightGlue, SAM inference | GPU (RTX 4050) |
| `lightglue` package | rev `5a650c44…` | SuperPoint extractor and LightGlue matcher (pretrained, `superpoint_lightglue`) | GPU |
| Kornia | 0.9.2 | Installed dependency; no direct import found in tracked scripts | — |
| Segment Anything ViT-B | `sam_vit_b_01ec64.pth` | Pilot-only box/point-prompted segmentation (EXPERIMENTAL) | GPU |
| Rembg + U²-Net | 2.0.77, ONNX Runtime 1.32.0, `u2net.onnx` | Selected segmentation model; **CPU provider enforced**, separate venv | CPU |
| NetworkX / Matplotlib | 3.6.1 / 3.10.8 | Graph metrics and plots (L3, L9, L12–L15) | CPU |
| SQLite (`sqlite3`) | stdlib | Catalog (L1), COLMAP databases (L10) read/verify | CPU |
| PyCOLMAP | 4.2.1 (CPU build) | Create/read databases (L10), read/transform models (L11–L13), workspace checks (L14) | CPU |
| **COLMAP CLI** | 4.2.1 (CUDA), `Tools\COLMAP\COLMAP.bat` | `mapper` (L11), `image_undistorter`, `patch_match_stereo`, `stereo_fusion` (L14) | Mapper CPU (`ba_use_gpu 0`); PatchMatch GPU |
| Open3D | 0.19.0 | PLY I/O, SOR/radius/normals/voxel (L15), Poisson meshing (L16), viewers | CPU |
| Trimesh | 4.7.4 | Level 0 synthetic mesh checks only (scripts removed) | CPU |
| psutil | — | RAM/peak-memory guards (L16) | CPU |
| `.venv` + requirement files | — | Reproducible environment | — |

Execution split: GPU is used for SuperPoint (L5), LightGlue (L6), SAM pilots (L2) and COLMAP PatchMatch (L14). Everything else — SIFT, RANSAC (1 thread), mapper, Open3D, SciPy (L15 workers = 4) — runs on CPU. `torch.backends.cuda.matmul.allow_tf32 = False`, `cudnn` deterministic, seed 42 in `run_superpoint_features.py`.

## 3. Level-wise implementation map

Common conventions: runners import shared helpers from sibling verifier scripts (e.g. L12–L16 import `verify_level12_inputs`, `verify_level15_inputs`) instead of a shared package; `ROOT = Path(__file__).resolve().parents[1]`.

| L | Main implementation files | Supporting `src/aakriti` modules | Config | Verification scripts | Status |
|---|---|---|---|---|---|
| 0 | none retained (`verify_core.py`, `verify_lightglue.py`, `verify_mesh.py`, `diagnose_mesh.py`, `inspect_colmap_db.py` deleted in commit `2389023`; copies outside repo); `scripts/inventory.py` (hash inventory) | — | `requirements-*.txt`, `docs/ENVIRONMENT.md` | none in repo | IMPLEMENTED (evidence text-only) |
| 1 | `inspect_metadata.py`, `ingest_dataset.py`, `verify_dataset.py`, `generate_contact_sheets.py`, `preprocess_dataset.py`, `assess_quality.py`, `review_pairs.py`, `build_catalog.py` | `image_metadata`, `ingestion`, `image_integrity`, `preprocessing`, `image_quality`, `similarity`, `catalog` | `config.json` | `verify_dataset.py`; catalog self-checks in `catalog.py` (`PRAGMA integrity_check`, FK, hash cross-check) | IMPLEMENTED |
| 2 | Pilots: `run_grabcut_pilot.py`, `run_sam_pilot.py`, `run_sam_refinement.py`, `run_rembg_pilot.py`; full: `run_rembg_dataset.py` + `run_rembg_worker.py` (isolated env) | `segmentation_grabcut`, `segmentation_sam`, `segmentation_prompts`, `segmentation_rembg`, `mask_dataset` | none (constants; pilot coverage bounds in `mask_dataset.py` args) | `verify_level2_checkpoint.py` | CONDITIONAL (approval pending); GrabCut/SAM/SAM-points EXPERIMENTAL |
| 3 | `compute_foreground_similarity.py`, `generate_candidate_pairs.py` | `foreground_similarity`, `candidate_pairs` | none (constants in `candidate_pairs.py` `PARAMETERS`) | `verify_level3_inputs.py` (3.1), `verify_candidate_graph.py` | IMPLEMENTED |
| 4 | `run_sift_features.py` | — | none (`parameters.json` written per run) | `verify_level4_checkpoint.py` (+ obsolete `.bak`) | IMPLEMENTED |
| 5 | `run_superpoint_features.py` (`--mode pilot|full`) | — | none | `verify_level5_checkpoint.py` | IMPLEMENTED |
| 6 | `run_level6_matching.py` (`--mode`) | — | none | `verify_level6_inputs.py`, `verify_level6_checkpoint.py` | IMPLEMENTED |
| 7 | `run_level7_geometry.py` (`--mode --method --threshold`) | — | none (CLI + constants) | `verify_level7_inputs.py`, `verify_level7_checkpoint.py` | IMPLEMENTED |
| 8 | `run_level8_pair_quality.py` (`--mode --pilot-run --self-test`) | `pair_quality` | `feature_schema.json` (generated by 8.1) | `verify_level8_inputs.py`, `verify_level8_checkpoint.py` | IMPLEMENTED |
| 9 | `verify_level9_inputs.py` (9.1 analysis), `test_level9_selector.py` (9.2 design checks), `run_level9_selector_pilot.py` (9.3), `run_level9_selector_full.py` (9.4) | `selector` | `configs/level9_selector_v1.json` | `verify_level9_checkpoint.py` (9.5) | IMPLEMENTED (provisional rules) |
| 10 | `run_level10_database_pilot.py`, `run_level10_database_full.py` | — | none (`import_plan.json` generated) | `verify_level10_inputs.py`, `verify_level10_checkpoint.py` | IMPLEMENTED |
| 11 | **no runner**; mapper launched manually via COLMAP CLI | — | none (`invocation.json`, `mapper.ini` recorded per run) | `verify_level11_inputs.py` (help/cache gate only); no checkpoint script (audit run `sfm-audit-…` has no tracked script) | MANUAL |
| 12 | `run_level12_extraction.py`, `_reprojection.py`, `_camera_quality.py`, `_sparse_geometry.py`, `_comparison.py` | — | none | `verify_level12_inputs.py`, `verify_level12_checkpoint.py` | IMPLEMENTED (read-only) |
| 13 | `run_level13_normalization.py`, `run_level13_alignment.py`, `run_level13_plots.py` | — | `configs/level13_normalization_v1.json` | `verify_level13_inputs.py`, `verify_level13_checkpoint.py` | IMPLEMENTED |
| 14 | `prepare_level14_pilot.py`, `run_level14_pilot_quality.py`, `run_level14_full_quality.py`, `run_level14_dense_cloud_quality.py` (quality/visual measurement only); **COLMAP undistort/PatchMatch/fusion not scripted** | — | `configs/level14_dense_v1.json` | `verify_level14_inputs.py`, `verify_level14_workspace.py` | CONDITIONAL / MANUAL (COLMAP steps) |
| 15 | `run_level15_diagnostics.py`, `_outlier_removal.py`, `_clustering.py`, `_normal_preparation.py` | — (none) | none (constants; parameters in `summary.json`) | `verify_level15_inputs.py`, `verify_level15_checkpoint.py` | CONDITIONAL |
| 16 | `run_level16_poisson_pilot.py`, `_poisson_depth9.py`, `_mesh_diagnostics.py`, `_depth9_diagnostics.py` (superseded), `_depth9_diagnostics_fast.py`, `_density_trimming.py`, `_topology_repair.py`, `_component_repair.py`, `select_level16_mesh.py`; viewers `view_level16_{raw_mesh,depth9_mesh,optimized_candidates}.py` | `mesh_optimization` | `configs/level16_mesh_optimization_v1.json` | `verify_level16_inputs.py`, `verify_level16_checkpoint.py` | CONDITIONAL |
| 17 | none | — | — | — | PENDING (`docs/LEVEL_17_HANDOFF.md` only) |

Orphan/duplicate scripts: `run_level16_depth9_diagnostics.py` (two empty run dirs produced by it are inferred, not recorded), `scripts/verify_level4_checkpoint.py.bak`, `run_level7_geometry.pilot.py`, `verify_level5_checkpoint.before_fix.py` (untracked leftovers).

## 4. Core algorithm implementation map

“Custom” = implemented in project code (orchestration, rule design, data handling). “3rd-party” = algorithm provided by a library/pretrained model.

| Stage | Where implemented | Custom part | 3rd-party part |
|---|---|---|---|
| **Segmentation / masking** | `src/aakriti/segmentation_{grabcut,sam,prompts,rembg}.py`, `mask_dataset.py`; `scripts/run_{grabcut,sam,sam_refinement,rembg}_*.py`, `run_rembg_worker.py` | Box prompts and preview-to-full coordinate mapping; adaptive Lab colour-novelty point prompts for SAM (`segmentation_prompts.py`); binarization at 128; QA flags (border contact, multiple components, coverage range) and review queue; isolated-env worker protocol (`worker_request/run.json`) | GrabCut (OpenCV), SAM ViT-B, U²-Net via Rembg |
| **Candidate pair generation** | `src/aakriti/foreground_similarity.py`, `candidate_pairs.py`; `scripts/compute_foreground_similarity.py`, `generate_candidate_pairs.py`, `verify_candidate_graph.py` | Foreground-cropped descriptor (HOG + 256-bit dHash + HSV histogram + aspect), weighted score; four-source pair policy (sequential window, loop closure, adjacent- and non-adjacent-ring retrieval); recovery-pair set; graph diagnostics | OpenCV HOG/histograms; NetworkX |
| **SIFT extraction** | `scripts/run_sift_features.py` | Foreground-centre filter, top-4096 cap, 8×8 coverage, boundary-risk diagnostic, NPZ layout and manifests | `cv2.SIFT_create` |
| **SuperPoint extraction** | `scripts/run_superpoint_features.py` | Same filter/cap/coverage, deterministic GPU setup, pilot/full agreement check | SuperPoint (`lightglue` package, pretrained) |
| **Classical matching** | `scripts/run_level6_matching.py` | Duplicate-target resolution, score = 1 − ratio, archive format | `cv2.BFMatcher` kNN |
| **LightGlue matching** | `scripts/run_level6_matching.py` | Pair batching, filter threshold 0.1, archive/manifest writing | LightGlue (pretrained) |
| **RANSAC verification** | `scripts/run_level7_geometry.py` (math check in `verify_level7_inputs.py`) | Dedup by score; independent “common” Sampson residual; SVD rank test; homography-dominance diagnostic; failure/insufficient records | `cv2.findFundamentalMat` (USAC_MAGSAC) |
| **Pair-quality features** | `src/aakriti/pair_quality.py`, `scripts/run_level8_pair_quality.py` | Entire 215-field schema: grid occupancy/entropy, hull/bbox coverage, mask boundary distance (EDT), residual stats, matcher confidence; schema validation | NumPy/SciPy |
| **Hybrid selector** | `src/aakriti/selector.py`; runners L9; `configs/level9_selector_v1.json`; tests in `scripts/test_level9_selector.py` | Entire policy: gates, score Q, tie-breaks, per-image unified keypoint layout (`ImageFeatureLayout`, `build_layout`, `map_native_indices`), geometry re-indexing and exports | none |
| **Custom COLMAP integration** | `scripts/run_level10_database_{pilot,full}.py`, `verify_level10_*.py` | Writing cameras/images/keypoints/two-view geometries through PyCOLMAP database API with +0.5 px shift and F transform; hybrid stacking; component/isolated-image checks; DB hash pinning | PyCOLMAP database API; SQLite |
| **Sparse reconstruction** | **COLMAP CLI `mapper`** (manual); evaluation in `scripts/run_level12_*.py` | Mapper option set and equivalence check (recorded files); independent reprojection, camera, track and geometry diagnostics; hybrid-vs-learned deltas | COLMAP incremental SfM, bundle adjustment (Ceres) |
| **Normalization / alignment** | `scripts/run_level13_normalization.py`, `run_level13_alignment.py` | Frame definition (ring-centroid up axis, mid-ring yaw, centroid, diagonal scale); Umeyama-based camera alignment; invariance audits | PyCOLMAP `Sim3d` transforms |
| **Dense reconstruction** | **COLMAP CLI** (manual): `image_undistorter`, `patch_match_stereo`, `stereo_fusion`; `prepare_level14_pilot.py`, `run_level14_*_quality.py` | Pilot reference/source-view selection; workspace audit; per-map valid-depth statistics; cloud quality summary; resource logging | COLMAP PatchMatch MVS and fusion |
| **Point cloud processing** | `scripts/run_level15_*.py` | Diagnostics; SOR/radius threshold derivation; voxel connected-component clustering with protected box; conservative normal-sign voting; voxel downsampling with membership mapping | Open3D (`remove_statistical_outlier` family, normals, voxel grid), SciPy `cKDTree` |
| **Mesh generation / repair / optimization** | `src/aakriti/mesh_optimization.py`; `scripts/run_level16_*.py`, `select_level16_mesh.py` | Density/distance removal masks, trimming with vertex-colour retention, topology metrics, surface-sample distance statistics, M0–M6B candidate chain (edge repair keeping two largest faces; dominant-component isolation), constraint evaluation, selection record | Open3D screened Poisson reconstruction, triangle-mesh utilities |

## 5. Configuration and parameter management

### 5.1 External configuration files

| File | Governs | Notes |
|---|---|---|
| `config.json` | Objects, rings, nominal 15° step, folder names, preprocessing (2048 px long edge, Lanczos, PNG level 6) | Used by L1/L3 scripts; `mask_folder data/masks` unused |
| `configs/level9_selector_v1.json` | Gates, score weights, saturation 200, tie epsilon, warnings, `enabled_strategies` | Byte-identical copies stored in design runs |
| `configs/level13_normalization_v1.json` | Up-axis/yaw/centering/scale methods, `target_diagonal` 1.0, no point removal, hybrid as reference | Hash recorded in `docs/LEVEL_13_RUN.md` |
| `configs/level14_dense_v1.json` | PatchMatch/fusion/pilot settings | **Does not match the executed run** (8 vs 12 source views; some executed parameters absent) |
| `configs/level16_mesh_optimization_v1.json` | Depth, percentiles, joint rule, spacing, constraint limits, disabled operations | Contains an absolute `reference_point_spacing` from this cloud |
| `requirements-*.txt` | Layered dependencies; lock file SHA recorded in `STATUS.md` | — |

### 5.2 Parameters embedded in scripts/modules

| Stage | Where | Examples |
|---|---|---|
| L3 | `src/aakriti/candidate_pairs.py` (`PARAMETERS`, `RING_LEVEL`), `foreground_similarity.py` | window 3, top-k 6/3, similarity weights |
| L4/L5 | `run_sift_features.py`, `run_superpoint_features.py` | `MAX_FEATURES 4096`, weak 100, boundary 5.3·size / 32 px, grid 8×8, SuperPoint threshold 0.0005 |
| L6/L7 | `run_level6_matching.py`, `run_level7_geometry.py` | ratio 0.75, LightGlue filter 0.1; MAGSAC 2.0 px, 0.999, 10000 it., seed 42 |
| L8 | `pair_quality.py` | grid, near-duplicate 1 px, boundary 8 px (schema-driven) |
| L10 | `run_level10_database_*.py` | `1.2·max(w,h)` focal, `SIMPLE_RADIAL`, +0.5 px shift |
| L12 | `run_level12_*.py` | P95/Tukey flag rules |
| L15 | `run_level15_*.py` | SOR k=20, σ=2.0; radius 8 neighbours at P99; component ≤100 pts, 2-voxel separation; normal k=12; voxel = 2× median NN |
| L11/L14 COLMAP options | not in code | recorded only in `invocation.json`, `mapper.ini`, `patchmatch_arguments.txt`, `fusion_arguments.txt` |

### 5.3 Dataset-specific assumptions (summary of `project_audit.md`)

`Buddha`/`Buddha-S01` literals (~47 files); 96 images, ring split 35/33/28, 934/3626/4560 pair counts and 1868/1726 record counts asserted in ~25 scripts; expected-result tables inside `run_level10_database_full.py` and `run_level13_alignment.py`; BOTTOM-030/MID-019 special case (`run_level7_geometry.py`, `verify_level7_inputs.py`); three-ring capture model in `candidate_pairs.py` and `run_level13_normalization.py`; Buddha-measured constants (`reference_point_spacing`, NN median in `verify_level15_inputs.py`); one absolute project path (`run_level14_dense_cloud_quality.py:11`).

### 5.4 Reproducibility mechanisms

| Mechanism | Detail |
|---|---|
| Write-once, timestamped run directories | `runs/<stage>-YYYYMMDD-HHMMSS-ffffff/`, created with `exist_ok=False` |
| Parameter capture | `parameters.json` / `summary.json` per run (library versions, seeds, thresholds) |
| Provenance hashes | Script SHA-256 (`script_sha256`, `runner_sha256`, `verifier_sha256`), input and output SHA-256 embedded in summaries |
| Determinism settings | seed 42 (features, RANSAC, mesh sampling), mapper seed 0, cuDNN deterministic, TF32 off, 1 CPU thread for RANSAC |
| Pilot→full gating | Full modes require an approved pilot with matching hashes (L8, L9, L10) |
| Environment | `requirements-lock.txt` + `docs/ENVIRONMENT.md`; verified on the same laptop only |

## 6. Verification and validation architecture

```
verify_levelN_inputs.py  --pins/hashes upstream-->  run_levelN_*.py  --writes run dir-->  verify_levelN_checkpoint.py  --writes audit-->  STATUS.md / docs/LEVEL_N_RUN.md
```

| Layer | Implementation | Examples |
|---|---|---|
| Input verification | `verify_levelN_inputs.py` re-hash upstream summaries/files, check counts, library versions and (L7, L10, L11) numerical/API smoke tests; several write an `*-inputs-*` run | `pairing-inputs`, `matching-inputs`, `geometry-inputs`, `pair-quality-inputs`, `colmap-inputs`, `sfm-inputs`, `sparse-quality-inputs`, `alignment-inputs`, `dense-inputs`, `point-cloud-inputs`, `mesh-inputs` |
| Pilot gates | `--mode pilot` then `--mode full`; deterministic subset selection | L5, L6, L7, L8, L9, L10, L14 |
| Output verification | Runners self-check (`require`/`check` assertions, readback of written arrays/databases, pilot–full agreement) | L9 readback, L10 SQL/cache readback, L13 projection invariance |
| Checkpoint audits | Independent verifier that does not import the runner (e.g. `verify_level8_checkpoint.py`), recomputes metrics, decodes images/plots, checks immutability | audit runs for L6–L10, L12, L13, L15, L16; L2/L4/L5 audits recorded in docs/`checkpoint.json` only |
| Hash/provenance | Pinned SHA-256 of manifests, archives, databases, binaries, PLYs, meshes; pinned run IDs embedded as constants (~63 occurrences in ~45 scripts) | selection record `mesh-selection-…`, audit summaries listed in `STATUS.md` |
| Synthetic tests | `scripts/test_level9_selector.py` (50 checks, run as 9.2); `--self-test` in `run_level8_pair_quality.py`; math check `verify_level7_inputs.py --math-only` | — |
| Unit tests | `tests/` is empty | — |

Gaps in this architecture: no verifier for L11 mapper execution besides the manual `sfm-audit-…`; L2/L4/L5 have no audit run directory; audits do not reproduce L16 distance measurements; verifiers are tied to the Buddha pins.

## 7. Implementation ownership

| Category | Components |
|---|---|
| **Project-specific (custom code)** | Level 1 ingestion/quality/catalog; foreground-aware similarity and candidate-pair policy; mask QA and review queue; SIFT/SuperPoint foreground filtering, caps and diagnostics; match archive formats; independent Sampson/rank/homography verification layer; pair-quality schema (215/410 fields); rule-based selector, scoring, unified keypoint layout and index mapping; COLMAP database writer with coordinate conventions and hybrid stacking; sparse-quality metrics (L12); normalization frame and alignment audits (L13); dense-quality statistics (L14); point-cloud cleaning chain and normal-sign voting (L15); mesh trimming/repair candidates, constraint evaluation and selection (L16); the verification framework |
| **Third-party algorithms/models integrated** | SIFT, BFMatcher, GrabCut, `findFundamentalMat`/USAC_MAGSAC (OpenCV); SuperPoint and LightGlue (pretrained, `lightglue` package); SAM ViT-B; U²-Net (Rembg/ONNX Runtime); Umeyama-style similarity via PyCOLMAP `Sim3d` |
| **Delegated to COLMAP** | Incremental SfM and bundle adjustment (mapper); image undistortion; PatchMatch stereo; stereo fusion (point cloud, normals, colours); SQLite schema |
| **Delegated to PyCOLMAP** | Database API, model readers/writers, projection, similarity transforms |
| **Delegated to Open3D** | PLY I/O, statistical/radius outlier primitives, normals, voxel downsampling, screened Poisson reconstruction, mesh primitives and viewers |
| **Not trained or modified** | No model was trained or fine-tuned; selector learning explicitly postponed; pretrained weights used as downloaded |

## 8. Implementation gaps

### 8.1 Manually executed operations (not scripted in the repo)

| Operation | Evidence of execution | Where recorded |
|---|---|---|
| COLMAP `mapper` for the 3 branches (L11) | `runs/sfm-*-primary-*` | `invocation.json`, `execution.json`, `mapper.ini`, logs |
| `image_undistorter`, `patch_match_stereo`, `stereo_fusion` (L14) | `runs/dense-*-hybrid-*` | `patchmatch_arguments.txt`, `fusion_arguments.txt`, `run-colmap-*.sh` generated in workspace |
| L11 stage 11.5 audit | `runs/sfm-audit-…` | no tracked script |
| Level 0 verification experiments | `STATUS.md` §9 | scripts deleted from the repo |
| Rembg full run in separate venv | `docs/LEVEL_2_FULL_MASKING.md` PowerShell | `run_rembg_worker.py` is tracked; launcher commands are in docs |
| Visual review ("CONDITIONAL PASS" at L14–L16) | text in `docs/LEVEL_*_RUN.md` | interactive `view_level16_*.py` scripts save nothing |

### 8.2 Unimplemented or deferred functionality

| Item | Status |
|---|---|
| Level 17 formal mesh quality assessment | PENDING (handoff only) |
| Self-intersection testing for depth-9 meshes | Deferred to L17 |
| Texture (UV) mapping | NOT_IMPLEMENTED (vertex colours only) |
| Union/intersection selector policies, selector sensitivity analysis, ML selector | Deferred/postponed |
| Cross-detector track association in hybrid | Not implemented |
| Foreground-mask application during dense fusion | Deferred |
| Dense/mesh for SIFT and learned branches; baseline mesh | Not implemented |
| Hole filling, smoothing, decimation | Disabled in config |
| Individual mask approval ledger | Not implemented |
| Calibration/EXIF-based intrinsics | Not implemented (provisional prior) |
| Automated end-to-end orchestration | Not implemented |
| Unit/regression tests | `tests/` empty |
| Installable package (`pyproject.toml`) | Not present; scripts use `sys.path`/relative imports |

### 8.3 Hardcoded assumptions limiting reuse

Detailed in `project_audit.md` §2 and §4; main blockers: object/session literals; fixed counts (96, 934, 3626, 4560, 1868, ring split); pinned run IDs and hashes (~63 and ~100+ constants); expected-result tables inside runners; three-ring capture model (`candidate_pairs.py`, `run_level13_normalization.py`); Buddha-measured scale constants (L15/L16); parameters hidden in code for L3, L4/L5, L10, L12, L15; one absolute path; duplicated helper functions across scripts rather than a shared utility module.

## 9. Unresolved inconsistencies

| # | Inconsistency | Handling |
|---|---|---|
| 1 | `defense/00_PROJECT_OVERVIEW.md` referenced but absent | Noted; not created |
| 2 | `configs/level14_dense_v1.json` disagrees with executed COLMAP arguments | Reported both |
| 3 | `STATUS.md` header/limitations stale | Not relied on |
| 4 | Level 4–5 and several Level 3 docs still read "pending" | Status taken from run evidence |
| 5 | `docs/LEVEL_2*.md` list SAM point refinement as unrun while its run directory exists | Marked EXPERIMENTAL |
| 6 | `segmentation_grabcut.py` is labelled “object-independent” but pilot scripts and coverage bounds are Buddha-calibrated | Described as module-level generic, pipeline-level specific |
| 7 | Kornia is a pinned dependency but no tracked script imports it | Listed as installed-only (grep of imports; not exhaustive for `.venv` use) |
| 8 | Which scripts produced `sfm-audit-…` and the Level 3 candidate-run `graph_connectivity_verified: false` flag cannot be determined from tracked files | Marked as untracked/manual |
| 9 | Script count: `git ls-files scripts` = 81 `.py` files; untracked leftovers (`.bak`, `.pilot`, `.before_fix`) are additional | Counted from tracked files |
