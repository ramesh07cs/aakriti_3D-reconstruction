# Aakriti — Project Documentation Audit

Audit date: 2026-12-19. Scope: Levels 0–16, Buddha-S01 (96 images: 35 bottom / 33 mid / 28 top).
Mode: read-only. No pipeline script was executed, no file other than this one was created or modified.

## 0. Method and trust conventions

- **Recorded** = number appears in a file under `runs/`, `data/`, `docs/` or `STATUS.md`. Cited with path.
- **Computed (audit)** = derived here from recorded numbers; marked `[computed]`.
- **Executed** = a run directory with outputs exists. **Prepared/proposed** = script or doc exists without a run directory.
- Hashes were quoted from summaries. They were **not recomputed** by this audit (the sandbox blocked `sha256sum` for most calls; one sub-audit re-hashed Level 12–14 summaries and reported all matched). Treat hash agreement as "recorded consistently", not "re-verified today".
- Figures/PNG/PLY/NPZ/SQLite/COLMAP `.bin` contents were not opened. Visual claims are therefore unverified by this audit.
- Level 0–16 findings were gathered by five parallel read-only sub-audits (Levels 0–3, 4–8, 9–11, 12–14, 15–16) and consolidated here. Items I did not personally open are second-hand; the highest-impact ones are listed in §4 for spot-checking.
- All paths are relative to the project root. `data/`, `runs/`, `reference/`, `weights/`, `*.sqlite`, `*.bak` are Git-ignored (`.gitignore`), so they are **not in the GitHub repository**.

## 1. Global project facts

| Item | Value | Source |
|---|---|---|
| Object / session | Buddha-S01, 96 JPEGs → 96 working PNGs (max long edge 2048) | `STATUS.md` §10, `docs/LEVEL_1.md`, `config.json` |
| Hardware | Ryzen 7 8845HS, 16 GB RAM, RTX 4050 Laptop 6141 MiB | `STATUS.md` §2 |
| Software | Python 3.11.7, PyTorch 2.9.1+cu126, COLMAP 4.2.1 (CUDA CLI), PyCOLMAP 4.2.1 (CPU), Open3D 0.19.0, OpenCV 4.11.0 | `STATUS.md` §3–6, `docs/ENVIRONMENT.md` |
| Three branches | SIFT / learned (SuperPoint+LightGlue) / hybrid (rule-selector) | Levels 6–12 |
| Dense + mesh | **Hybrid branch only** (Levels 14–16) | `docs/LEVEL_14_RUN.md`, `STATUS.md` |
| Tests | `tests/` is **empty**. Only `scripts/test_level9_selector.py` (50 synthetic checks) and `verify_*` scripts | `ls tests/` |
| Level 17 | Not implemented; only `docs/LEVEL_17_HANDOFF.md` exists | no `level17` script/run |
| Ground truth | None anywhere (no GT poses, scale, scan, or labels) | all level docs |
| Dataset scope | Single object. Five objects collected, only Buddha processed | `STATUS.md` §10 |
| Defense date | 21 Dec 2026 (Nepal time), hour unconfirmed | `STATUS.md` header |

## 2. Per-level inventory

Legend for tables: **Status** = what the repo records. Run IDs are directory names under `runs/` unless stated.

### Level 0 — Environment and synthetic verification

| # | Field | Finding |
|---|---|---|
| 1 | Objective / status | Restore Windows env; verify SIFT, COLMAP GPU SIFT, PyCOLMAP DB, Poisson, SuperPoint/LightGlue on synthetic data. Same-laptop restoration PASS; other computer **untested** (`STATUS.md` §8). |
| 2 | Docs | `docs/ENVIRONMENT.md`, `docs/Aakriti-Handoff.md`, `STATUS.md` §1–9 |
| 3 | Scripts / src | **Level 0 scripts are not in the working tree.** `verify_core.py`, `verify_lightglue.py`, `verify_mesh.py`, `diagnose_mesh.py`, `inspect_colmap_db.py` were committed in `98ba3c9`/`98c1bbc` and deleted in `2389023`. Copies reported at `C:\FINAL_YEAR_PROJECT\verification_scripts\` (outside repo; not inspected by this audit). `scripts/inventory.py` + `reference/Aakriti-Level-0/` are a separate earlier template. |
| 4 | Methods | OpenCV SIFT; COLMAP GPU SIFT; PyCOLMAP DB read; Open3D Poisson on synthetic sphere (r=1, 5000 pts, seed 42); SuperPoint+LightGlue on synthetic similarity-warped pair |
| 5 | Config | `requirements-core/gpu/matching/reconstruction/lock.txt`; LightGlue rev `5a650c44…`; lock SHA-256 `5566C09E…E4B7` (recorded, not re-hashed) |
| 6 | Run IDs | `20261217_081608_113195` (SIFT), `20261217_144010_770` (COLMAP SIFT), `20261217_092438_781689` (Poisson d6), `20261217_093617_496003` (Poisson d5), `20261217_094534_101149` (SG+LG). **None found under `runs/`.** |
| 7 | Recorded numbers (`STATUS.md` §9 only) | SIFT 427 kp; COLMAP SIFT 912 kp (0.036 min); Poisson d6 15470 V / 30936 T, area err 0.0336 %, 2 self-intersecting pairs; d5 4004 V / 8004 T, self-intersecting True; SG+LG 660/534 kp, 390 matches, 61.03 % within 3 px, peak GPU 319.35 MiB |
| 8 | Visuals | None for synthetic runs. `reference/Aakriti-Level-0/sample-results/` has an earlier 6-image masked SfM sample (270 pts, 0.765 px) — **not** the Level 0 runs. |
| 9 | Verification | `docs/ENVIRONMENT.md`: fresh-venv restore, pip-freeze match. No logs found. |
| 10 | Limitations | Both Poisson spheres self-intersect (unresolved). SG+LG precision only 31.79 % @1 px. Synthetic results are environment checks, not reconstruction evidence (`STATUS.md` §12). |
| 11 | In → out | Out: environment for all levels |
| 12 | Missing | Raw outputs/logs for all six synthetic experiments; the verification scripts in repo |

### Level 1 — Ingestion, preprocessing, quality, similarity, catalog

| # | Field | Finding |
|---|---|---|
| 1 | Objective / status | Ingest, hash-verify, decode-check, resize, quality-score, similarity, SQLite catalog. Checks passed. |
| 2 | Docs | `docs/LEVEL_1.md`, `STATUS.md` §10. No `LEVEL_1_RUN.md` / handoff. External PDFs `C:\FINAL_YEAR_PROJECT\Module_reports\Aakriti-Level-1*.pdf/zip` (not opened). |
| 3 | Scripts / src | `inspect_metadata.py`, `ingest_dataset.py`, `verify_dataset.py`, `generate_contact_sheets.py`, `preprocess_dataset.py`, `assess_quality.py`, `review_pairs.py`, `build_catalog.py`; `src/aakriti/{image_metadata,ingestion,image_integrity,preprocessing,image_quality,similarity,catalog}.py` |
| 4 | Methods | SHA-256 copy verification; Pillow decode; Lanczos resize with recorded transform; Laplacian variance/contrast/saturation; 256-bit dHash, Hamming over 4560 pairs; SQLite (tables objects, sessions, runs, sources, images, processed, quality, pairs; view working_images) |
| 5 | Config | `config.json`: `max_long_edge` 2048, no upscale, LANCZOS, PNG level 6, EXIF normalized, `rotation_step_deg` 15 (the 15° step is **not** a true capture spacing — handheld, uneven) |
| 6 | Runs (all under `data/reports/`) | `metadata-20261217-205012-964416`, `ingestion-20261218-084900-194214`, `integrity-20261218-090319-118708`, `visual-20261218-090851-093212`, `preprocessing-pilot-20261218-093001-649995` (1 image), `preprocessing-20261218-100156-108340`, `quality-20261218-103946-358191`, `similarity-20261218-105757-771932`; catalog `data/metadata/catalog-20261218-111125-674518/aakriti.sqlite` (SHA `bbe8447b…a8955`) |
| 7 | Recorded numbers | 96 verified (35/33/28), 611,850,421 B; 68 large-image warnings, 68 images 9000×12000; 89 resized / 7 native; Laplacian var min/median/max 40.89 / 98.26 / 291.30; 4560 pairs (1501 within-ring); catalog 192 hashes, integrity ok, 0 FK errors; EXIF camera/focal/time missing on all 96 |
| 8 | Visuals | `data/reports/visual-…/buddha_{bottom,mid,top}.jpg`; `similarity-…/review.jpg`; `quality_reports.zip`, `similarity_reports.zip`, `sharpness-review-20261218-104540-303.zip` (zip contents not listed) |
| 9 | Verification | `scripts/verify_dataset.py`; catalog internal cross-checks. No Level 1 checkpoint script. |
| 10 | Limitations | No EXIF → no calibrated intrinsics; possible crops on top images; sharpness zip undocumented in `LEVEL_1.md`. Numbers agree across STATUS, doc, summaries. |
| 11 | In → out | In: raw JPEGs from `C:\FINAL_YEAR_PROJECT\dataset\data_set\Statue(Buddha)` (outside repo). Out: catalog + 96 working PNGs → Level 2/3 |
| 12 | Missing | Per-image quality table contents not re-read; no sharpness review log; `data/masks/` is empty (masks live under `runs/`) |

### Level 2 — Background segmentation and masking

| # | Field | Finding |
|---|---|---|
| 1 | Objective / status | 96 foreground masks. Generated, technically checked; **individual approval PENDING**, used provisionally. |
| 2 | Docs | `docs/LEVEL_2.md`, `LEVEL_2_PILOT_GRABCUT.md`, `LEVEL_2_PILOT_SAM.md`, `LEVEL_2_SAM_POINT_REFINEMENT.md`, `LEVEL_2_REMBG_PILOT.md`, `LEVEL_2_FULL_MASKING.md`, `LEVEL_2_RUN.md`, `LEVEL_2_HANDOFF.md`, `STATUS.md` §11 |
| 3 | Scripts / src | `run_grabcut_pilot.py`, `run_sam_pilot.py`, `run_sam_refinement.py`, `run_rembg_pilot.py`, `run_rembg_worker.py`, `run_rembg_dataset.py`, `verify_level2_checkpoint.py`; `src/aakriti/segmentation_{grabcut,sam,prompts,rembg}.py`, `mask_dataset.py` |
| 4 | Methods | GrabCut (box, 3 it., seed 42); SAM ViT-B box-only; SAM box+auto points; Rembg U²-Net CPU ONNX (threshold 128, no matting/erosion). QA flags: multiple components, border contact, coverage outside pilot range |
| 5 | Config | Rembg 2.0.77, ORT 1.32.0 CPU, 4 threads; weights `weights/rembg/u2net.onnx`, `weights/sam_vit_b_01ec64.pth`; pilot coverage bounds 22.85–49.14 % |
| 6 | Run IDs | Pilot manifest `segmentation-pilot-20261218-125543-311255` (12 views). GrabCut: `segmentation-grabcut-20261218-130919-589317` (first boxes), `segmentation-prompt-revision-20261218-133833-2031257` (prompts only), `segmentation-grabcut-20261218-133834-010358` (corrected boxes, used downstream). SAM `segmentation-sam-20261218-141035-179166`; SAM+points `segmentation-sam-points-20261218-142248-854950` (**executed**); Rembg pilot `segmentation-rembg-u2net-20261218-144255-359788`; **Full** `masking-full-u2net-20261218-145549-645721` |
| 7 | Recorded numbers | Full: 96 masks (35/33/28), 0 degenerate, 46 flagged (38 border, 12 multi-component, 3 coverage), 0 auto-rejected; coverage min/median/max 22.85 / 37.29 / 52.63 %; 0.93746 s/img; 12/12 pilot repeats identical (IoU 1.0). Pilot Rembg vs GrabCut IoU 0.520 (MID-022) – 0.994 (TOP-028); vs box-SAM ≈0.99 on 7 views, ≈0 on 5 (`segmentation-rembg-…/`) |
| 8 | Visuals | Pilot sheets (`review_*`, `comparison_*`, `refinement_*`, `rembg_comparison_*` .jpg); full run `review/overview_{bottom,mid,top}.jpg`, `{ring}_01..03.jpg`, 96 overlays, `review_queue.csv` (46 rows) |
| 9 | Verification | `verify_level2_checkpoint.py` → `docs/LEVEL_2_RUN.md` (hashes of run.json/summary/manifest) |
| 10 | Limitations / conflicts | **Doc conflict:** `docs/LEVEL_2.md`, `LEVEL_2_FULL_MASKING.md`, `STATUS.md` §11 say SAM point refinement has "no verified run result", but run dir `segmentation-sam-points-20261218-142248-854950` exists (`run.json` status `generated_pending_review`, 12/12; 1 prompt disagreement; e.g. BOTTOM-015 395 components). Two GrabCut runs differ in boxes; supersession undocumented. U²-Net chosen by **qualitative** review; no GT IoU. `LEVEL_2.md` §4 "no full-run manifest transferred" is now outdated. |
| 11 | In → out | In: catalog + 96 PNGs. Out: `mask_manifest.csv`, `run.json`, `summary.json` (hash-pinned in `verify_level3_inputs.py`) |
| 12 | Missing | Individual mask approval record; GT masks; whether SAM-points results influenced the U²-Net choice; Level 2 external PDFs not opened |

### Level 3 — Candidate pairs and graph

| # | Field | Finding |
|---|---|---|
| 1 | Objective / status | Reduce 4560 pairs → candidates; verify connectivity. Technical PASS. |
| 2 | Docs | `docs/LEVEL_3.md`, `LEVEL_3_HANDOFF.md`, `LEVEL_4_HANDOFF.md`, `STATUS.md` "Level 3 Checkpoint" |
| 3 | Scripts / src | `verify_level3_inputs.py`, `compute_foreground_similarity.py`, `generate_candidate_pairs.py`, `verify_candidate_graph.py`; `src/aakriti/{foreground_similarity,candidate_pairs}.py` |
| 4 | Methods | Foreground-aware score 0.40 HOG + 0.30 fg-dHash + 0.20 HSV hist + 0.10 aspect; pairs = sequential window 3 + loop-closure wrap + top-6 (adjacent ring) / top-3 (non-adjacent); rest = 3626 "recovery" pairs |
| 5 | Config | Constants in `src/aakriti/candidate_pairs.py` / `foreground_similarity.py`; **no config file** |
| 6 | Run IDs | `pairing-inputs-20261218-161151-801359`, `foreground-similarity-20261218-162021-272932`, `candidate-pairs-20261218-162353-574359`, `candidate-graph-20261218-162638-872551` |
| 7 | Recorded numbers | 934 candidates (270 seq / 504 adj-ring / 142 non-adj / 18 loop); 3626 recovery; reduction 79.5175 %; similarity min/median/max 0.5172/0.6457/0.9467; graph 96 nodes, 1 component, 0 isolated, 0 bridges, degree 15/18/19.4583/29, diameter 4, 646 cross-ring edges |
| 8 | Visuals | `candidate-graph-…/candidate_graph.png`, `adjacency_matrix.png`, `degree_distribution.png` |
| 9 | Verification | Run summaries with input/output SHA-256; `verify_candidate_graph.py` |
| 10 | Limitations | Loop-closure and order assumed from filenames; weights/top-k provisional (no tuning record); 46 flagged masks not excluded; candidate-pairs `summary.json` still says `graph_connectivity_verified: false` (graph run says connected); "79.5 % reduction" is pair count, not measured speed-up |
| 11 | In → out | In: Level 1 catalog, Level 2 masks. Out: `candidate_pairs.csv` (SHA `fd540e10…`), recovery CSV (`589044c5…`), input manifest (`d14ed105…`) → Levels 4–8 |
| 12 | Missing | No `LEVEL_3_RUN.md`; no record justifying weights |

### Level 4 — Masked SIFT features

| # | Field | Finding |
|---|---|---|
| 1 | Objective / status | OpenCV SIFT on pinned PNGs + masks. Technical PASS; overlay approval NOT VERIFIED. |
| 2 | Docs | `docs/LEVEL_4.md`, `LEVEL_4_RUN.md`, `LEVEL_4_HANDOFF.md`, `STATUS.md` |
| 3 | Scripts | `scripts/run_sift_features.py`, `verify_level4_checkpoint.py` (+ untracked `verify_level4_checkpoint.py.bak`, obsolete keys) |
| 4 | Methods | SIFT on real pixels, foreground-centre filter, top-4096 by response, boundary risk ≤ 5.3·size+1, 8×8 grid coverage |
| 5 | Config | `runs/sift-features-…/parameters.json`: nfeatures 0, octaveLayers 3, contrast 0.04, edge 10, sigma 1.6, max_features 4096, weak 100. **5.3 radius and 8×8 grid are hard-coded, not in `parameters.json`.** |
| 6 | Run ID | `sift-features-20261218-170559-065929` (single run, no pilot, no audit dir) |
| 7 | Recorded | 96/96; 371,946 kp; min/median/max 2034/4096/4096; median grid coverage 94.80 %; boundary risk 8.18 %; extraction 66.869 s |
| 8 | Visuals | 96 overlays `…/overlays/*.jpg` |
| 9 | Verification | Local checkpoint recorded in `docs/LEVEL_4_RUN.md`; extractor hash `495d9ac5…` cross-checked in Level 6 input audit |
| 10 | Limitations | `docs/LEVEL_4.md` still says "checkpoint pending / run dir to be resolved" (stale); no pilot, no reproducibility test; Level 4 vs 5 boundary-risk definitions differ |
| 11 | In → out | In: Level 3 manifest. Out: 96 NPZ → Levels 6, 8, 10 |
| 12 | Missing | Independent audit run dir; overlay review |

### Level 5 — SuperPoint features

| # | Field | Finding |
|---|---|---|
| 1 | Objective / status | Learned features, same inputs. Technical PASS. |
| 2 | Docs | `docs/LEVEL_5.md`, `LEVEL_5_RUN.md`, `LEVEL_5_HANDOFF.md` |
| 3 | Scripts | `run_superpoint_features.py` (`--mode pilot|full`), `verify_level5_checkpoint.py` (hard-coded paths) |
| 4 | Methods | SuperPoint via `lightglue` pkg; foreground filter; top-4096 by score; boundary 32 px; 8×8 grid |
| 5 | Config | `parameters.json`: det. threshold 0.0005, NMS 4, remove_borders 4, dim 256, max 4096, seed 42, cudnn deterministic, TF32 off; weights SHA `52b67086…` |
| 6 | Run IDs | pilot `superpoint-pilot-20261218-173521-788846` (3 imgs); full `superpoint-features-20261218-173738-896445` |
| 7 | Recorded | detected 417,710 → fg 376,396 → retained 339,043; min/median/max 2338/3567.5/4096; coverage 1.0; boundary risk 16.3348 %; 15.19 s extraction; peak GPU 1553 MiB. Derived in docs: 8.85 % fewer than SIFT, 4.40× faster (internally consistent) |
| 8 | Visuals | 96 overlays (full), 3 (pilot); `sift_comparison.csv` (96 rows) |
| 9 | Verification | `checkpoint.json` in run; pilot/full exact agreement 3/3 |
| 10 | Limitations | Boundary-risk not comparable to SIFT's; repeatability on 3 images only; timing not a controlled benchmark; first audit had to be fixed (schema assumption) |
| 11 | In → out | Out: NPZ + manifest → Levels 6, 8, 10 |
| 12 | Missing | Separate audit run dir; overlay review |

### Level 6 — Matching (SIFT BF+ratio vs SuperPoint-LightGlue)

| # | Field | Finding |
|---|---|---|
| 1 | Objective / status | Match same 934 pairs per branch. Technical PASS. |
| 2 | Docs | `docs/LEVEL_6.md`, `LEVEL_6_RUN.md`, `LEVEL_6_HANDOFF.md` |
| 3 | Scripts | `verify_level6_inputs.py`, `run_level6_matching.py` (`--mode`), `verify_level6_checkpoint.py` |
| 4 | Methods | BFMatcher L2 kNN k=2, Lowe 0.75, duplicate-target resolution; LightGlue (9 layers, filter 0.1, flash) on CUDA |
| 5 | Config | `matching-full-…/parameters.json`: ratio 0.75; LG depth_conf 0.95, width_conf 0.99, filter 0.1; weights SHA `6ff7040d…` |
| 6 | Run IDs | `matching-inputs-20261218-181030-166443`, `matching-pilot-20261218-181425-267561` (12 pairs, min/max similarity per ring-pair group — stress test, not random), `matching-full-20261218-181657-630627`, `matching-audit-20261218-182853-742808` |
| 7 | Recorded (audit summary) | SIFT 934 ok, 34,608 raw, min/med/max 4/21/1431, 73.81 s. LG 934 ok, 717,917 raw, 0/619/2654, 1 zero-match (BOTTOM-030/MID-019), 78.72 s, peak GPU 531.6 MiB. Pilot/full exact agreement 12/12 both branches. LG/SIFT = 20.74× `[computed, matches LEVEL_6.md]` |
| 8 | Visuals | 24 pilot overlays only (12/branch); none for full run |
| 9 | Verification | Audit: 192 feature, 1868 full, 24 pilot archives |
| 10 | Limitations | Raw counts ≠ accuracy; full `summary.json` lacks totals (only audit has them); thresholds provisional |
| 11 | In → out | In: L4/L5 manifests. Out: match manifests/NPZ → L7, L8 |
| 12 | Missing | Full-run overlays; any ground-truth match accuracy |

### Level 7 — RANSAC geometric verification

| # | Field | Finding |
|---|---|---|
| 1 | Objective / status | Fundamental-matrix verification of raw matches. Execution + archive audit PASS; pair acceptance NOT_ASSESSED. |
| 2 | Docs | `docs/LEVEL_7.md`, `LEVEL_7_RUN.md`, `LEVEL_7_HANDOFF.md` |
| 3 | Scripts | `verify_level7_inputs.py`, `run_level7_geometry.py` (`--mode --method --threshold`), `verify_level7_checkpoint.py` (+ untracked `run_level7_geometry.pilot.py`) |
| 4 | Methods | Dedup by score; `cv2.findFundamentalMat` USAC_MAGSAC; Sampson residual recomputed; SVD rank check; homography-dominance diagnostic |
| 5 | Config | USAC_MAGSAC, 2.0 px, conf 0.999, 10000 it., seed 42, 1 thread, OpenCV 4.11.0 |
| 6 | Run IDs | `geometry-inputs-20261218-185154-987453`, `geometry-pilot-20261218-185645-073572` (13 pairs × 8 configs × 2 branches = 208 rows; sweep FM_RANSAC vs USAC_MAGSAC @1/1.5/2/3 px), `geometry-full-20261218-190218-811376`, `geometry-audit-20261218-192446-122909` |
| 7 | Recorded | SIFT: 666 est / 257 no-model / 11 insufficient; 19,030 unique inliers; pooled median residual 0.2214 px; 170 models ≥15 inliers. LG: 867 / 16 / 51; 499,644 inliers; 0.7654 px; 782 ≥15. Overlap both 631 / SIFT-only 35 / LG-only 236 / neither 32. 15-inlier graph: SIFT 170 edges, 6 comps, largest 91, 5 isolated; LG 782 edges, 1 comp |
| 8 | Visuals | 208 pilot overlays (16 config folders × 13); none for full run |
| 9 | Verification | Audit recomputes residuals, rank, immutability; runner SHA `cc602a57…` |
| 10 | Limitations | **Runner SHA differs pilot (`e1fffb20…`) vs full (`cc602a57…`)**; no pilot-vs-full geometry comparison; 15-inlier cutoff exploratory; pilot SIFT FM_RANSAC residual ≈7e-13 px looks degenerate; two different "median residual" statistics (pooled 0.2214 vs median-of-medians 0.00145 in `geometry-full-…/summary.json`) |
| 11 | In → out | Out: `geometry_manifest.csv` (1868 rows) + NPZ → L8, L9 |
| 12 | Missing | Pose ground truth; full-run overlays; reproducibility test |

### Level 8 — Pair-quality features

| # | Field | Finding |
|---|---|---|
| 1 | Objective / status | Extract numeric confidence/geometry features; no selection or labels. PASS. |
| 2 | Docs | `docs/LEVEL_8.md`, `LEVEL_8_RUN.md`, `LEVEL_8_HANDOFF.md` |
| 3 | Scripts / src | `verify_level8_inputs.py`, `run_level8_pair_quality.py`, `verify_level8_checkpoint.py`; `src/aakriti/pair_quality.py` |
| 4 | Methods | Grid occupancy/entropy, hull/bbox coverage, near-duplicate fraction, mask boundary distance, Sampson stats, F-SVD, homography, matcher confidence, catalog image quality |
| 5 | Config | `feature_schema.json` SHA `3b85525f…` (in `pair-quality-inputs-…`) |
| 6 | Run IDs | `pair-quality-inputs-20261218-194148-051903`, `-pilot-20261218-195535-736736` (16 pairs), `-full-20261218-195809-989940`, `-audit-20261218-200827-198321` |
| 7 | Recorded | 1868 branch records × 215 fields; 934 paired × 410 fields; 784,560 field checks (= 401,620 + 382,940 `[computed, consistent]`); non-finite residuals 4783 SIFT / 689 LG |
| 8 | Visuals | None (tables only) |
| 9 | Verification | Audit PASS; full mode requires approved pilot with matching hashes |
| 10 | Limitations | Pilot not random; fields include provenance as well as predictors; no labels exist |
| 11 | In → out | Out: `branch_features.csv`, `paired_features.csv` → L9 |
| 12 | Missing | Feature-distribution figures (analysis tables exist only in `selector-analysis-…`) |

### Level 9 — Rule-based confidence-guided hybrid selector

| # | Field | Finding |
|---|---|---|
| 1 | Objective / status | Per-pair strategy SIFT / LEARNED / REJECT. 9.1–9.5 technical PASS. |
| 2 | Docs | `docs/LEVEL_9.md`, `LEVEL_9_RULES.md`, `LEVEL_9_3_PILOT.md`, `LEVEL_9_4_FULL.md`, `LEVEL_9_5_CHECKPOINT.md`, `LEVEL_9_RUN.md`, `LEVEL_9_HANDOFF.md`, `LEVEL_9_STATUS_APPEND.md` |
| 3 | Scripts / src | `src/aakriti/selector.py`; `verify_level9_inputs.py`, `run_level9_selector_pilot.py`, `run_level9_selector_full.py`, `verify_level9_checkpoint.py`, `test_level9_selector.py` |
| 4 | Methods | Common gates (unique inliers ≥15, ratio ≥0.25, fg grid occupancy ≥0.10, hull>0, p90 Sampson ≤2 px, F-rank checks); score Q = 0.35·S + 0.25·C + 0.40·E (S=log support/saturation 200, C=min fg occupancy, E=1−p90/2); higher-Q branch wins, tie-break rules; unified keypoint layout (SIFT first, SuperPoint offset), no cross-detector association |
| 5 | Config | `configs/level9_selector_v1.json` (SHA `0faa902d…`), byte-identical to both design runs' copies |
| 6 | Run IDs | `selector-analysis-20261218-202854-281052`; `selector-design-20261218-204149-419008` and `…204219-076432` (**byte-identical twins**; pinned = `204219`); `selector-pilot-20261218-205231-140668`; `selector-full-20261218-210013-306417`; `selector-audit-20261218-211247-319450` |
| 7 | Recorded | Strategies SIFT 29 / LEARNED 750 / REJECT 155. Accepted pairs SIFT/learned/hybrid 168/779/779; unique inliers 14,493/498,659/454,013; components 7/1/1; largest 80/96/96; isolated 5/0/0; cross-ring 92/502/502; bridges+articulation 11+11 / 0 / 0. Eligibility: both 168, learned-only 611, SIFT-only 0, neither 155. Hybrid keeps 91.05 % of learned inliers `[computed 454013/498659]` |
| 8 | Visuals | **None.** Tables only: `graph_sensitivity.csv` (48 rows), `decisions.csv` (934), `graph_metrics.csv`, `spearman_correlations.csv` etc. |
| 9 | Verification | Audit re-implements gates/scores independently; 3950 source hashes, 1726 exports; pilot 16 decisions agree |
| 10 | Limitations | **No selector weight/gate sensitivity or ablation was run** (`LEVEL_9_RULES.md` proposes it; `LEVEL_9_4_FULL.md` says "no tuning"; STATUS: "final policy sensitivity pending"). Only evidence is the Level 9.1 support/ratio/coverage sweep on the raw graphs. **Hybrid graph == learned graph** (0 SIFT-only-eligible pairs) — the selector gives no edge gain over learned; it only changes which branch supplies 29 pairs (SIFT-chosen). Union/intersection deferred. Weights provisional, one object. `LEVEL_9_3_PILOT.md` / `LEVEL_9_4_FULL.md` still say "execution pending" (stale). |
| 11 | In → out | In: L8 features, L7/L6/L4/L5 archives. Out: `selector-full-…/{hybrid,learned_baseline,sift_baseline,layouts}` → L10 |
| 12 | Missing | Ablation/sensitivity runs; any visual figure; ML labels (postponed) |

### Level 10 — Custom COLMAP database integration

| # | Field | Finding |
|---|---|---|
| 1 | Objective / status | Three databases (SIFT, learned, hybrid) with verified correspondences. PASS (stages 10.1, 10.2, 10.3, 10.5; **no 10.4**). |
| 2 | Docs | `docs/LEVEL_10.md`, `LEVEL_10_RUN.md`, `LEVEL_10_HANDOFF.md` (mostly a Level 9 re-paste) |
| 3 | Scripts | `verify_level10_inputs.py`, `run_level10_database_pilot.py`, `run_level10_database_full.py`, `verify_level10_checkpoint.py`; no `src` module |
| 4 | Methods | One SIMPLE_RADIAL camera per image, f = 1.2·max(w,h) (**provisional**); +0.5 px shift with F transformed; verified inliers → `two_view_geometries` (UNCALIBRATED, config 3); raw `matches` and `descriptors` empty by design; hybrid uses stacked keypoint layout |
| 5 | Config | `colmap-db-full-…/import_plan.json` |
| 6 | Run IDs | `colmap-inputs-20261218-215119-108922`, `colmap-db-pilot-20261218-220406-263859` (4 imgs, 2 pairs), `colmap-db-full-20261218-220816-896611`, `colmap-db-audit-20261218-221637-654399` |
| 7 | Recorded | Keypoints 371,946 / 339,043 / 710,989 (hybrid = sum `[computed OK]`); pairs 168/779/779; inliers 14,493/498,659/454,013; aggregates 288 images, 1,421,978 kp, 1,726 pairs, 967,165 inliers (all `[computed OK]`); components 7/1/1; max Sampson ≈2.0 px |
| 8 | Visuals | None |
| 9 | Verification | Audit SHA `a883538e…`; DB hashes pinned (SIFT `0b79fdab…`, learned `823cda2e…`, hybrid `c032b941…`); WAL empty |
| 10 | Limitations | Provisional intrinsics, 11 distinct image sizes (possible crops); cross-detector track fragmentation in hybrid; 10.1 compatibility test used an empty DB; `LEVEL_10_RUN.md` lacks full-run summary SHA (it appears in audit as `c5173fd4…`) |
| 11 | In → out | In: L9 exports. Out: 3 `.sqlite` → L11 |
| 12 | Missing | Console transcripts for 10.1/10.2; any plot |

### Level 11 — Structure from Motion (3 branches)

| # | Field | Finding |
|---|---|---|
| 1 | Objective / status | COLMAP incremental mapper per branch. Technical PASS; accuracy NOT_ESTABLISHED. |
| 2 | Docs | `docs/LEVEL_11.md`, `LEVEL_11_RUN.md`, `LEVEL_11_HANDOFF.md` |
| 3 | Scripts | Only `scripts/verify_level11_inputs.py` (help-only gate). **No mapper runner and no checkpoint/audit script in repo.** Mapper was run ad hoc via `Tools\COLMAP\COLMAP.bat`; `invocation.json` records args. |
| 4 | Methods | `mapper` with `min_num_matches 15`, `multiple_models 1`, `num_threads 8`, `random_seed 0`, `ba_refine_focal_length 1`, principal point fixed, `ba_refine_extra_params 1`, `ba_use_gpu 0`; other options COLMAP 4.2.1 defaults; identical settings across branches (checked via `mapper.ini` diffs) |
| 5 | Config | `…/invocation.json`, `mapper.ini` (learned, SIFT) |
| 6 | Run IDs | `sfm-inputs-20261218-223444-8175657`, `sfm-hybrid-primary-20261218-223734-7506173`, `sfm-learned-primary-20261218-224855-2115332`, `sfm-sift-primary-20261218-225820-3839775`, `sfm-audit-20261218-232439-7556065` |
| 7 | Recorded (SIFT / learned / hybrid) | Registered 20 / 96 / 96; points 1,410 / 42,866 / 43,459; observations 5,040 / 220,093 / 216,420; mean track length 3.574 / 5.134 / 4.980; mean reproj err 0.634 / 1.340 / 1.318 px; runtime 6.58 / 297.7 / 280.2 s. Hybrid vs learned `[computed]`: points +1.38 %, error −1.60 %, runtime −5.89 %, observations ≈−1.7 %. |
| 8 | Visuals | **None.** "Hybrid recognizable Buddha" and "learned visually similar" are user/manual statements (`LEVEL_11_RUN.md`) |
| 9 | Verification | `sfm-audit-…/audit_summary.json` + `model_manifest.csv` (15 binaries, SHA-256) |
| 10 | Limitations | SIFT lowest error only because it registers 20/96 (not comparable); 7 "insufficient size" discards in SIFT log; one execution per branch; no recovery SIFT run; no audit-summary self-hash or auditor SHA unlike L9/L10 |
| 11 | In → out | In: L10 DBs. Out: `sparse/0` ×3 → L12 |
| 12 | Missing | **Mapper wrapper script and audit script**; renders; repeat runs |

### Level 12 — Sparse reconstruction quality assessment

| # | Field | Finding |
|---|---|---|
| 1 | Objective / status | Quantitative comparison of the 3 sparse models. Technical PASS; 0 points removed. |
| 2 | Docs | `docs/LEVEL_12.md`, `LEVEL_12_RUN.md`, `LEVEL_12_HANDOFF.md` |
| 3 | Scripts | `verify_level12_inputs.py`, `run_level12_{extraction,reprojection,camera_quality,sparse_geometry,comparison}.py`, `verify_level12_checkpoint.py` |
| 4 | Methods | Independent reprojection; P95 and Tukey 1.5×IQR flags; triangulation angle, distinct-view/ring support, covariance/PCA; radial-distortion monotonicity; hybrid vs learned deltas, no composite score |
| 5 | Config | **No config file**; thresholds only in docs/scripts |
| 6 | Run IDs | `sparse-quality-{inputs-20261219-101219-364760, extraction-…101520-931107, reprojection-…101758-875929, camera-…102144-840472, geometry-…102426-574539, comparison-…102717-472990, audit-…102922-654474}` |
| 7 | Recorded (S/L/H) | Points 1,410/42,866/43,459; obs. 5,040/220,093/216,420; mean obs. error 0.675/1.559/1.536 px; distinct views 3.57/5.05/4.91; median best triangulation angle 16.8/42.3/41.7°; cross-ring pts 1,277/27,805/29,113; geometry flags 165/2,010/2,023; radial flags 0/17/17 (16 shared); SIFT rings registered 0/35 bottom, 12/33 mid, 8/28 top. Audit: 400 projection samples, max discrepancy 6.845e-13 px. `hybrid_vs_learned.csv` (13 metrics) |
| 8 | Visuals | 10 PNGs: `camera_parameter_comparison.png`, `camera_geometry.png`×3, `geometry_comparison.png`, `sparse_geometry_flags.png`×3, `error_histograms.png`, `per_image_errors.png` (under `sparse-quality-{camera,geometry,reprojection}-…/`) |
| 9 | Verification | Audit SHA `ccec1052…d523a`; 15/15 binaries, 75 artifacts, 10 plots decoded; all 7 summary hashes re-matched by sub-audit |
| 10 | Limitations | Provisional calibration/crops; repeated-image tracks (3/2692/2413); hybrid superiority NOT_ESTABLISHED (hybrid marginally better error, learned better distinct views); one object, one run; STATUS lists "Radius-outlier flags" differently from the doc (STATUS omits them) — not a conflict |
| 11 | In → out | In: L11 models. Out: decision "hybrid = dense candidate, learned = baseline, SIFT incomplete" → L13 |
| 12 | Missing | Config file; interpretation of the 17 radial flags; plots were decoded, not reviewed |

### Level 13 — Coordinate normalization and alignment

| # | Field | Finding |
|---|---|---|
| 1 | Objective / status | Non-metric canonical frame; align learned/SIFT to hybrid for comparison. Technical PASS. |
| 2 | Docs | `docs/LEVEL_13.md`, `LEVEL_13_RUN.md`, `LEVEL_13_HANDOFF.md` |
| 3 | Scripts | `verify_level13_inputs.py`, `run_level13_normalization.py`, `run_level13_alignment.py`, `run_level13_plots.py`, `verify_level13_checkpoint.py` |
| 4 | Methods | PyCOLMAP similarity transform; z-up from top−bottom ring camera centroids; yaw by mid-ring reference camera; centre on sparse centroid; scale so rotated bbox diagonal = 1; Umeyama similarity on camera centres for cross-branch alignment |
| 5 | Config | `configs/level13_normalization_v1.json` (SHA `6c5467a4…3655a`): `target_diagonal` 1.0, `remove_points` false, `metric_scale` false, reference = hybrid |
| 6 | Run IDs | `alignment-inputs-20261219-105115-243083`, `coordinate-normalization-20261219-110102-313471`, `cross-branch-alignment-20261219-110424-132205`, `coordinate-alignment-audit-20261219-110828-680270`, `coordinate-alignment-plots-20261219-111157-731117` and `…111358-051300` (**identical PNG hashes; duplicate, undocumented**) |
| 7 | Recorded | Scale S/L/H 0.1153/0.2713/0.2389; learned→hybrid 96 cams, RMSE 0.12656 → 0.00779 (−93.85 %), rot. 0.134°; SIFT→hybrid 20 cams, RMSE 1.0923 → 0.0649, rot. 98.1° → 4.00°; audit 132,011 point checks, 666,686 obs. checks, 656 projection samples, max 2.05e-12 px |
| 8 | Visuals | `camera_alignment_comparison.png`, `normalization_invariance.png` (×2 runs) |
| 9 | Verification | Audit SHA `75888aa8…185bf`; 15 binaries, 37 artifacts |
| 10 | Limitations | Physical vertical axis, scale, accuracy NOT_ESTABLISHED; SIFT orientation unresolved (no bottom cameras); alignment is comparison-only. "Relative RMSE" 0.0089 / 0.1598 are in `STATUS.md` but not re-derived here |
| 11 | In → out | In: L11/L12. Out: `coordinate-normalization-…/hybrid/sparse/0` → L14 |
| 12 | Missing | Which plots run is canonical; `transform.json` contents not opened |

### Level 14 — Dense multi-view stereo (hybrid only)

| # | Field | Finding |
|---|---|---|
| 1 | Objective / status | COLMAP PatchMatch + geometric fusion on normalized hybrid model. Technical PASS; visual CONDITIONAL PASS. |
| 2 | Docs | `docs/LEVEL_14.md`, `LEVEL_14_RUN.md`, `LEVEL_14_HANDOFF.md` |
| 3 | Scripts | `verify_level14_inputs.py`, `verify_level14_workspace.py`, `prepare_level14_pilot.py`, `run_level14_{pilot_quality,full_quality,dense_cloud_quality}.py`. **COLMAP undistort/PatchMatch/fusion commands were run from PowerShell, not stored as scripts** (recorded in `patchmatch_arguments.txt`, `fusion_arguments.txt`) |
| 4 | Methods | `image_undistorter` max 1024 px; 12-view pilot then full 96; PatchMatch geom-consistency + filter; geometric fusion |
| 5 | Config | `configs/level14_dense_v1.json` (SHA `526c7dba…`). **Config vs executed mismatch:** config says 8 source views; executed full run used 12 (`patch-match.cfg` `__auto__, 12`); `num_iterations 5`, `filter_min_num_consistent 2`, `max_reproj_error 2`, `max_depth_error 0.01`, `max_normal_error 10` only in executed arg files/docs |
| 6 | Run IDs | `dense-inputs-20261219-115503-496463`, `dense-workspace-hybrid-20261219-122318-415928`, `dense-pilot-hybrid-20261219-123046-081548`, **pinned full** `dense-full-hybrid-20261219-131121-033119`, **orphan** `dense-full-hybrid-20261219-130744-880161` (workspace only: no depth maps/logs/PLY; undocumented; cause NOT FOUND) |
| 7 | Recorded | Pilot 12 refs, 159.5 s, mean geometric valid 30.55 %. Full 96 refs, 384 maps, PatchMatch 1342.606 s, mean geometric valid 36.233 % (range 22.34–52.41), fusion 39.365 s, 636,440 pts (≈14.6× the 43,459 sparse `[computed]`), 0 duplicates, NN median 0.000612 (normalized units); ring means bottom 35.95 / mid 30.88 / top 42.89 % (sub-audit, not independently checked); pilot-vs-full not a controlled comparison |
| 8 | Visuals | `dense-pilot-hybrid-…/pilot_contact_sheet.png`, 12 pilot `previews/NN_comparison.png`, 96 full previews. **No render/screenshot of the fused cloud.** |
| 9 | Verification | `fused.ply` SHA `6a98b2f6…` consistent across STATUS/docs/audit JSON; **three identical `dense-cloud-quality` dirs** (`…135135`, `…135916`, `…140059`; doc cites `…135135-400019`) |
| 10 | Limitations | Background contamination; foreground mask not applied in fusion (mask approval pending); coverage is whole-image; SIFT/learned branches **never densified**; 3.23 GiB free RAM at preflight |
| 11 | In → out | In: `coordinate-normalization-…/hybrid/sparse/0`. Out: `…/fusion-geometric-20261219-134800-676818/fused.ply` → L15 |
| 12 | Missing | Dense baseline comparison; fused-cloud screenshots; stored COLMAP command scripts; explanation of orphan run |

### Level 15 — Point cloud processing

| # | Field | Finding |
|---|---|---|
| 1 | Objective / status | Clean dense cloud, prepare normals and mesh input. Technical PASS; audit PASS; visual CONDITIONAL PASS. |
| 2 | Docs | `docs/LEVEL_15.md`, `LEVEL_15_RUN.md`, `LEVEL_15_HANDOFF.md`, `LEVEL_16_HANDOFF.md` |
| 3 | Scripts | `verify_level15_inputs.py`, `run_level15_{diagnostics,outlier_removal,clustering,normal_preparation}.py`, `verify_level15_checkpoint.py`. **No `src` module, no config file.** |
| 4 | Methods | SOR (k=20, σ 2.0, thr 0.005668 → −2,836); radius (8 nbrs @ P99 radius 0.004008 → −6,365; not combined with SOR); **voxel connected-component clustering (26-conn., voxel 0.002545), not DBSCAN** (≤100 pts, ≥2 voxels from dominant, outside protected box: 68 comps, 21 removed, 545 pts); conservative normal flips (13 applied; no global re-orientation); voxel downsample 0.001223 |
| 5 | Config | Hard-coded in scripts; recorded in each `summary.json`. Seed 42, 4 workers, NN sample 50,000 |
| 6 | Run IDs | `point-cloud-inputs-20261219-141605-363851`, `-diagnostics-…141840-843831`, `-outliers-…142217-111185`, `-clustering-…142538-239731`, `-normals-…143948-701968`, `-audit-…153605-290294` |
| 7 | Recorded | 636,440 → SOR 633,604 / radius 630,075 → cleaned 633,059 (retention 99.4688 %) → voxel 381,259 (60.22 %); filter overlap both 2,630 / SOR-only 206 / radius-only 3,735 / union 6,571; max NN dist 0.442 → 0.0263 → 0.00525; normals neg-dot 1.4714 → 1.4679 %; cleaned extent [0.392, 0.336, 0.690] vs raw [1.106, 0.526, 0.905] |
| 8 | Visuals | 6 PNGs: `spatial_diagnostics.png`, `distance_distributions.png` (diagnostics); `outlier_comparison_full.png`, `outlier_comparison_detail.png` (outliers); `cluster_comparison.png`; `normal_comparison.png` |
| 9 | Verification | Audit SHA `7be429be…fffe`; raw cloud SHA unchanged; 633,059 voxel memberships verified; primary output `full_resolution.ply` SHA `27948d08…` |
| 10 | Limitations | Heuristic thresholds, no numeric selection score for SOR vs radius; background removal and outward normals NOT_ESTABLISHED; visual review "PENDING" in every JSON. Cleaned PLYs (32 MB) vs raw (17.2 MB) — format difference not verified |
| 11 | In → out | In: L14 `fused.ply`. Out: `full_resolution.ply` (primary), `voxel_downsampled.ply` (never meshed) → L16 |
| 12 | Missing | Config; 3D renders of cleaned cloud; ablation of thresholds |

### Level 16 — Mesh generation and quality-guided optimization

| # | Field | Finding |
|---|---|---|
| 1 | Objective / status | Poisson mesh + trimming/repair. Technical PASS; audit PASS; visual CONDITIONAL PASS; **original area-retention constraint FAIL, exception documented.** |
| 2 | Docs | `docs/LEVEL_16.md`, `LEVEL_16_RUN.md`, `LEVEL_16_HANDOFF.md`, `LEVEL_17_HANDOFF.md` (future work) |
| 3 | Scripts / src | `src/aakriti/mesh_optimization.py`; `verify_level16_inputs.py`, `run_level16_{poisson_pilot,mesh_diagnostics,poisson_depth9,depth9_diagnostics,depth9_diagnostics_fast,density_trimming,topology_repair,component_repair}.py`, `select_level16_mesh.py`, `verify_level16_checkpoint.py`; viewers `view_level16_{raw_mesh,depth9_mesh,optimized_candidates}.py` (interactive only, save nothing) |
| 4 | Methods | Open3D screened Poisson depth 8 (pilot) / 9, scale 1.1; density-quantile trimming P1/P2/P5; joint rule density<P5 AND cloud-distance>8×0.000611; exact cleanup (dup verts/faces); edge repair (keep 2 largest faces per over-shared edge); dominant-component isolation |
| 5 | Config | `configs/level16_mesh_optimization_v1.json` (SHA `fe359c03…`): depth 9, percentiles [1,2,5], 100,000 samples, seed 42, thresholds RMSE/P95 ≤ +5 %, **min area retention 90 %**, self-intersection "deferred"; `component_removal: false` yet M6B removes components (undocumented in config) |
| 6 | Run IDs | `mesh-inputs-20261219-155104-084769`, `mesh-poisson-pilot-…155905-799081` (d8), `mesh-diagnostics-…160141-199541`, `mesh-poisson-depth9-…161137-938825`, `mesh-depth9-diagnostics-…161430-897416` and `…163045-761753` (**both EMPTY**), `mesh-depth9-diagnostics-fast-…163400-837843`, `mesh-optimization-…164231-398766`, `mesh-topology-repair-…165345-601015`, `mesh-component-repair-…165606-393971`, `mesh-selection-…170653-030185`, `mesh-audit-…170839-336986` |
| 7 | Recorded | See candidate table below. Depth 8 vs 9: 85,604 vs 351,691 V; cloud→mesh RMSE 0.001060 vs 0.000857; non-manifold edges 5 vs 31; components 11 vs 69; Poisson 2.26 vs 7.66 s. Primary M6A: 347,979 V / 694,402 T, boundary 1,474, components 77, NM edges 0, NM vertices 21, coverage 98.32 %, supported-area retention 99.4695 % |
| 8 | Visuals | **None** — no PNG/JPG in any `runs/mesh-*`. "Visual CONDITIONAL PASS" rests on text in `docs/LEVEL_16_RUN.md` only |
| 9 | Verification | Audit SHA `4d54dbb3…`; selection SHA `e871f31b…`; M6A `f4512aa1…`; M6B `3a3bc69b…`; 9 summaries, 14 pinned files; audit does not reproduce distances |
| 10 | Limitations | Not watertight/orientable/vertex-manifold; self-intersection never evaluated at depth 9; depth-9 diagnostics originally ran with `is_self_intersecting` (empty runs, cause **inferred**, not recorded); mesh-to-cloud RMSE and "unsupported %" use the same cloud as Poisson input (internal agreement, **not accuracy**); M6A boundary edges 1,474 vs 78 raw and components 77 vs 69 raw; M6B misses P95 limit (+5.0107 % vs 5 %); texture mapping NOT_IMPLEMENTED; no mesh-level baseline comparison |
| 11 | In → out | In: `point-cloud-normals-…/full_resolution.ply` (633,059 pts). Out: M6A (primary), M6B (demo) → L17 (not implemented) |
| 12 | Missing | Any mesh render; recorded raw total-area retention for M5/M6A/M6B; depth-8 optimization; logs for empty runs |

**Level 16 candidate comparison** (source: `runs/mesh-optimization-20261219-164231-398766/comparison.csv`, `…/mesh-component-repair-…/summary.json`; area-vs-M0 for M5/M6A/M6B is `[computed]` from surface areas, M0 area 0.5935867):

| Cand. | Vertices | Triangles | Boundary edges | NM edges | Comps | Area vs M0 | Cloud RMSE | Mesh RMSE | Unsupported % | Orig. constraints |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| M0 raw d9 | 351,691 | 703,162 | 78 | 31 | 69 | 100 % | 0.000857 | 0.013818 | 11.892 | reference |
| M1 P1 | 348,172 | 695,282 | 930 | 31 | 72 | 87.87 % | 0.000858 | 0.000877 | 0.201 | FAIL (area) |
| M2 P2 | 344,656 | 687,523 | 1,707 | 31 | 66 | 86.57 % | 0.001038 | 0.000777 | 0.020 | FAIL (RMSE +21.0 %, area) |
| M3 P5 | 334,099 | 664,228 | 3,996 | 31 | 61 | 83.59 % | 0.001350 | 0.000706 | 0.003 | FAIL (RMSE +57.5 %, area) |
| M4 joint | 347,981 | 694,456 | 1,400 | 31 | 74 | 87.66 % | 0.000857 | 0.000824 | 0.011 | FAIL (area) |
| M5 exact | 347,979 | 694,440 | 1,412 | 25 | 74 | ≈87.66 % `[c]` | 0.000857 | 0.000823 | 0.012 | not evaluated |
| **M6A** | 347,979 | 694,402 | 1,474 | 0 | 77 | ≈87.66 % `[c]` | 0.000857 | 0.000821 | 0.018 | no block; FAIL inferred |
| M6B | 344,687 | 688,402 | 1,140 | 0 | 1 | ≈86.84 % `[c]` | 0.001359 | 0.000808 | 0.017 | no block; P95 +5.01 % |

Note: the "99.47 % supported-area retention" in STATUS is a different quantity from the ≈87.7 % raw total-area retention. The raw figure is why the 90 % constraint fails; the exception argues the removed area was poorly supported.

## 3. Cross-level artifact and dependency map

```
RAW JPEG (outside repo) ─L1→ data/processed PNG + catalog.sqlite ─L2→ masking-full-u2net (96 masks)
  ─L3→ candidate-pairs (934 + 3626 recovery) ─┬─L4→ sift-features (371,946 kp)
                                              └─L5→ superpoint-features (339,043 kp)
  L4+L5 ─L6→ matching-full (SIFT 34,608 / LG 717,917) ─L7→ geometry-full (USAC_MAGSAC 2 px)
  L6+L7+L4/5 ─L8→ pair-quality-full (1868×215, 934×410) ─L9→ selector-full (hybrid/learned/sift exports)
  ─L10→ colmap-db-full (3 .sqlite) ─L11→ sfm-{sift,learned,hybrid}-primary (sparse/0)
  ─L12→ sparse-quality-* (read-only metrics) ─L13→ coordinate-normalization/hybrid/sparse/0
  ─L14→ dense-full-hybrid-…131121/fusion-geometric-…/fused.ply (636,440)
  ─L15→ point-cloud-normals-…/full_resolution.ply (633,059)
  ─L16→ mesh-component-repair-…/M6A_edge_repair.ply (primary), M6B (demo) ─L17 (not implemented)
```

| Artifact | Produced by | Consumed by | Pinned in |
|---|---|---|---|
| `data/metadata/catalog-…/aakriti.sqlite` | L1 | L2, L3, L8 | STATUS §10 |
| `masking-full-u2net-…/mask_manifest.csv` | L2 | L3–L8, L14 | `docs/LEVEL_2_RUN.md` |
| `candidate-pairs-…/candidate_pairs.csv` | L3 | L6, L7, L8 | `docs/LEVEL_3.md` |
| `sift-features-…`, `superpoint-features-…` | L4, L5 | L6, L8, L10 | L4/L5 `_RUN.md` |
| `matching-full-…` | L6 | L7, L8 | `matching-audit-…` |
| `geometry-full-…` | L7 | L8, L9 | `geometry-audit-…` |
| `pair-quality-full-…` | L8 | L9 | `LEVEL_8_RUN.md` |
| `selector-full-…` | L9 | L10 | `selector-audit-…` |
| `colmap-db-full-…/*.sqlite` | L10 | L11 | `colmap-db-audit-…` |
| `sfm-*-primary-…/sparse/0` | L11 | L12, L13 | `sfm-audit-…` |
| `coordinate-normalization-…/hybrid/sparse/0` | L13 | L14 | STATUS L13 |
| `…/fused.ply` | L14 | L15 | STATUS L14 |
| `…/full_resolution.ply` | L15 | L16 | STATUS L15 |
| `M6A_edge_repair.ply` | L16 | L17 (planned) | STATUS L16 |

**Dependency risks:** (a) every level depends on the 96 provisionally-approved masks (46 flagged, 0 individually approved); (b) L10→L16 depend on provisional intrinsics (f = 1.2·max(w,h)); (c) dense/mesh stages exist for hybrid only; (d) the L11 mapper and L14 COLMAP commands are not reproducible from repo scripts alone; (e) all evidence lives in Git-ignored `runs/`/`data/` — a fresh clone cannot reproduce or verify any of it.

## 4. Conflicts and inconsistencies (ranked)

| # | Conflict | Evidence | Impact |
|---|---|---|---|
| C1 | `STATUS.md` top block stale: "Last updated 18 December", "Next: Level 7"; §12 limitations still list real matching, sparse, dense, mesh as "pending"; §13 next steps outdated; but file contains L3–L16 checkpoints | `STATUS.md` lines 3–21, 267–321 | High — first file a reviewer reads contradicts itself |
| C2 | SAM point refinement documented as "prepared, no run result" but run dir exists | `docs/LEVEL_2.md`, `LEVEL_2_FULL_MASKING.md`, `STATUS.md` §11 vs `runs/segmentation-sam-points-20261218-142248-854950` | Medium — defense claim about model-selection evidence |
| C3 | L14 config says 8 source views; executed run used 12; key PatchMatch/fusion params absent from config | `configs/level14_dense_v1.json` vs `dense-full-hybrid-…131121…/patchmatch_arguments.txt` | Medium |
| C4 | L16 "area retention constraint FAIL" — raw total-area retention (≈87.7 %) is never recorded for M5/M6A/M6B; STATUS quotes only 99.47 % supported-area | `mesh-optimization-…/comparison.csv`, `STATUS.md` L16 | High — easy to misstate at defense |
| C5 | L16 config `component_removal: false` vs M6B removing components | `configs/level16_…json` | Low |
| C6 | L9 hybrid graph identical to learned graph; STATUS/doc language "hybrid selector" could be read as improvement | `selector-full-…/graph_metrics.csv` | High — headline research claim |
| C7 | L7 runner hash differs pilot vs full; no pilot/full comparison | `geometry-pilot-…` vs `geometry-full-…` summaries | Low–Medium |
| C8 | Stale "pending" text in `LEVEL_4.md`, `LEVEL_9_3_PILOT.md`, `LEVEL_9_4_FULL.md`, `LEVEL_2.md` §4 | respective docs | Low |
| C9 | Duplicate/empty/orphan run dirs, undocumented: `selector-design-…204149`/`…204219` (identical), `coordinate-alignment-plots-…111157`/`…111358` (identical), `dense-full-hybrid-…130744` (orphan), `dense-cloud-quality` ×3, `mesh-depth9-diagnostics-…161430` & `…163045` (empty), `segmentation-grabcut-…130919` (superseded) | `runs/` | Low–Medium — reviewers will ask |
| C10 | L0 run IDs and scripts absent from repo/`runs/` (scripts deleted in `2389023`) | `git show --stat 2389023` | Medium |
| C11 | `data/masks/` empty while `config.json` names it as mask folder | `config.json` | Low |
| C12 | `STATUS.md` §2/§6 (hardware/COLMAP) fine; `docs/LEVEL_10_HANDOFF.md` is largely a L9 re-paste | doc | Low |
| C13 | Untracked leftovers in `scripts/`: `verify_level4_checkpoint.py.bak`, `run_level7_geometry.pilot.py`, `verify_level5_checkpoint.before_fix.py` | `ls scripts/` (git-ignored `.bak`) | Low |

**Verified consistent (no mismatch found between STATUS / docs / run JSON):** L3 numbers; L4–L8 headline counts; L9 strategy/graph counts; L10 aggregates; L11 SfM metrics; L12–L16 checkpoint numbers; mesh candidate values; all pinned summary hashes where re-checked (L12–L14).

## 5. Evidence gaps (what prevents reliable documentation)

| Gap | Levels | Consequence |
|---|---|---|
| No saved renders of fused cloud, cleaned cloud, or **any mesh** | 14, 15, 16 | No defense figure for the final product; "visual CONDITIONAL PASS" is unevidenced. Viewer scripts are interactive-only. |
| No renders of sparse models | 11–13 | Only metric plots exist |
| No ground truth (poses, scale, scan, masks, correspondences) | all | Only internal-consistency metrics can be claimed |
| No selector sensitivity/ablation; no SIFT/learned dense or mesh baseline | 9, 14, 16 | Core "hybrid is better" claim rests on sparse comparison only, which Level 12 itself says is NOT_ESTABLISHED |
| Mapper (L11) and COLMAP dense (L14) commands not in repo scripts; L11 audit script absent | 11, 14 | Reproducibility relies on logs inside ignored `runs/` |
| L0 raw outputs/scripts missing | 0 | Synthetic numbers rest on STATUS text alone |
| No config files for L3–L8, L10–L12, L15 | — | Parameters live in code and `parameters.json`/`summary.json` |
| No unit tests (`tests/` empty) | all | Only verification scripts and one selector test |
| Individual mask approval, overlay approval never done | 2–16 | Every downstream result is conditional |
| Self-intersection never measured for the depth-9 meshes | 16 | Topology claims incomplete (deferred to unimplemented L17) |
| Hashes not recomputed in this audit | all | Integrity is recorded, not re-verified |
| Single object, single capture session | all | No generalization claim possible |

## 6. Inspection limits

Could **not** or did **not** inspect:
- All binary/large content: JPEG/PNG photographs, `.ply`, `.npz`, `.sqlite`, COLMAP `.bin`, depth/normal maps, ONNX/PTH weights, `.zip` archives (names/sizes only).
- Figure *content* (PNG/JPG were never viewed; counts and names only).
- Outside the repo: `C:\FINAL_YEAR_PROJECT\verification_scripts\`, `Module_reports\*.pdf/zip` (Level 1–3 reports), `Tools\COLMAP`, `Tools\rembg-venv`, `dataset\`, `Aakriti_venv_backup`. Their existence is reported second-hand from the docs/sub-audits.
- `.venv/` (not relevant), `reference/` (read as sample material only).
- Script bodies were skimmed (headers/args/constants), not fully read; `docs/LEVEL_15_HANDOFF.md`, `LEVEL_16_HANDOFF.md` and most of `LEVEL_17_HANDOFF.md` were not read.
- SHA-256 recomputation was blocked for most files.
- Row-level CSV contents (e.g. `image_quality.csv`) were not re-read.

## 7. Prioritized documentation plan

Ordered by defense value and risk (nothing here has been done; no files other than this audit were created).

| P | Task | Why / evidence to use |
|---|---|---|
| P0 | **Capture figures for the final product** (read-only viewing of existing PLYs → saved screenshots: sparse hybrid, dense raw vs cleaned, M6A/M6B from 4 viewpoints incl. underside) | Biggest evidence gap (§5). Needs a viewing step, not a reconstruction rerun; confirm with advisor that rendering is allowed under the freeze |
| P0 | Write a **single results chapter table**: L6→L16 headline metrics per branch, each with source path/run ID (reuse §2) | Defense Q&A lookup |
| P0 | Prepare honest-claims sheet: what is established (internal consistency, reprojection, projection invariance) vs NOT_ESTABLISHED (accuracy, scale, completeness, hybrid superiority, mask approval) | Avoid over-claiming; C4, C6 |
| P1 | Level-wise method descriptions with exact parameters (use §2 rows 4–5; add L3/L12/L15 parameters from code) | Methods chapter |
| P1 | Explain the hybrid selector result truthfully: 750 LEARNED / 29 SIFT / 155 REJECT; hybrid graph = learned graph; hybrid vs learned differences in L11–L12 | C6 |
| P1 | Explain Level 16 selection exception with both area figures (≈87.7 % raw `[computed]`, 99.47 % supported) | C4 |
| P1 | Pipeline/dependency diagram (§3) and data-flow figure with counts at each stage | Architecture slide |
| P2 | Limitations & future-work section (Level 17, texture, scale, GT, baseline densification, selector ablation, mask approval) from §4–5 | Honest scoping |
| P2 | Run-ID appendix with duplicate/orphan/empty dirs annotated (C9) | Answers reviewer questions |
| P2 | Reproducibility appendix: environment, hashes, which commands are not scripted (L11, L14), Git-ignored data note | C10, §5 |
| P3 | Correct stale docs (C1, C2, C3, C8) — **requires an explicit decision to edit existing docs; not done here** | Consistency |
| P3 | Defense Q&A list (why 2 px, why U²-Net, why 4096 cap, why depth 9, why SOR vs radius, why MAGSAC) tied to recorded evidence; flag questions with no recorded answer (SOR/radius choice, similarity weights) | Rehearsal |

Decisions that need the user (not resolvable from the repo): whether to make screenshots under the freeze; whether individual masks should be approved before the defense; whether edits to stale docs are permitted.
