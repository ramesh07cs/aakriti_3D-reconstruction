# 01 — Pipeline and Data Flow (Buddha-S01, Levels 0–16)

Scope: the pipeline **as implemented and executed** for one object/session, Buddha-S01 (96 images: 35 bottom, 33 mid, 28 top). Project motivation and background are not repeated here.
Sources: `defense/PROJECT_AUDIT.md` (§2–§5), `STATUS.md` checkpoints, `docs/LEVEL_*.md`, `configs/*.json`, run `summary.json`/`parameters.json` files and run-directory listings (names only; no binaries opened). Source code is not explained here, nor are derivations or branch comparisons.
Note: `defense/00_PROJECT_OVERVIEW.md` was named as a reference but **does not exist** in the repo at the time of writing; this file is therefore self-contained.

Status vocabulary used throughout:

| Tag | Meaning |
|---|---|
| **IMPLEMENTED** | Executed; output directory exists; checkpoint recorded |
| **CONDITIONAL** | Executed, but a recorded condition (visual review, mask approval, failed constraint) is open |
| **EXPERIMENTAL** | Executed as a pilot/diagnostic or comparison only; not the pinned production path |
| **PENDING** | Not implemented / not executed |

## 1. System architecture

The system is a chain of 16 numbered levels. Each level is a *script + verifier* pair that reads hash-pinned outputs of the previous level and writes a new timestamped, write-once directory under `runs/` (Level 1 writes under `data/reports/`). There is no orchestrator; levels are launched manually and linked by pinned paths and SHA-256 values.

```mermaid
flowchart LR
  subgraph DATA["Data layer - Git-ignored"]
    RAW["data/raw - JPEG"]
    PROC["data/processed - PNG"]
    CAT["data/metadata - SQLite catalog"]
  end
  subgraph FEAT["Feature and matching layer"]
    F["Per-image features"]
    M["Matching and geometric verification"]
    Q["Pair-quality features and selector"]
  end
  subgraph SFM["Reconstruction layer - COLMAP 4.2.1"]
    DB["Custom COLMAP databases"]
    SP["Sparse SfM"]
    DN["Dense MVS - hybrid only"]
  end
  subgraph GEO["Geometry processing layer - Open3D"]
    PC["Point cloud cleaning"]
    MS["Poisson mesh and repair"]
  end
  subgraph QA["Verification layer"]
    V["verify_levelN scripts and audit runs"]
  end
  RAW --> PROC --> CAT --> F --> M --> Q --> DB --> SP --> DN --> PC --> MS
  V -. "hash-checks every level" .-> F
  V -.-> M
  V -.-> SP
  V -.-> MS
```

| Component | Implementation | Where |
|---|---|---|
| Per-level runners | Python scripts, `scripts/run_*.py`, `prepare_level14_pilot.py` | `scripts/` |
| Reusable modules | catalog, ingestion, segmentation, candidate pairs, pair quality, selector, mesh trimming | `src/aakriti/` (levels 1–3, 8, 9, 16 only; levels 4–7, 10–15 are script-only) |
| Parameters | `config.json` (L1), `configs/level{9,13,14,16}_*.json`; the rest are constants in code or recorded in each run's `parameters.json`/`summary.json` | root, `configs/` |
| Verification | `verify_levelN_inputs.py` (pre-run gate) and `verify_levelN_checkpoint.py` or `*-audit-*` run (post-run) | `scripts/`, `runs/*-audit-*` |
| External tools | COLMAP 4.2.1 CUDA CLI (`Tools\COLMAP\COLMAP.bat`, outside repo), PyCOLMAP 4.2.1 (CPU), Open3D 0.19.0, OpenCV 4.11.0, PyTorch 2.9.1+cu126, Rembg in a separate venv | outside repo / `.venv` |
| Hardware | RTX 4050 Laptop 6141 MiB, 16 GB RAM | `STATUS.md` §2 |

## 2. End-to-end pipeline diagram

Counts are recorded values from run summaries. `(h)` = hybrid branch only.

```mermaid
flowchart TD
  L0["L0 Environment - synthetic checks"]
  L1["L1 Ingest, preprocess, quality, catalog<br/>96 JPEG to 96 PNG, 4560 pairs"]
  L2["L2 Masking - U2-Net via Rembg<br/>96 masks, 46 review-flagged"]
  L3["L3 Candidate pairs and graph<br/>934 candidate, 3626 recovery"]
  L4["L4 SIFT features<br/>371946 kp, cap 4096"]
  L5["L5 SuperPoint features<br/>339043 kp, cap 4096"]
  L6S["L6 BF + Lowe 0.75<br/>34608 matches"]
  L6L["L6 LightGlue<br/>717917 matches"]
  L7S["L7 USAC_MAGSAC 2 px - SIFT<br/>666 models"]
  L7L["L7 USAC_MAGSAC 2 px - learned<br/>867 models"]
  L8["L8 Pair-quality features<br/>1868 x 215, 934 x 410"]
  L9["L9 Rule-based selector<br/>SIFT 29 / LEARNED 750 / REJECT 155"]
  L10["L10 Three COLMAP databases"]
  L11S["L11 SfM SIFT<br/>20 of 96 registered"]
  L11L["L11 SfM learned<br/>96 of 96"]
  L11H["L11 SfM hybrid<br/>96 of 96"]
  L12["L12 Sparse quality assessment<br/>read-only, 0 points removed"]
  L13["L13 Normalization and alignment"]
  L14["L14 Dense MVS (h)<br/>636440 points"]
  L15["L15 Point cloud processing (h)<br/>633059 points"]
  L16["L16 Poisson mesh and repair (h)<br/>M6A primary, M6B demo"]
  L17["L17 Formal mesh quality - PENDING"]

  L0 --> L1 --> L2 --> L3
  L3 --> L4
  L3 --> L5
  L4 --> L6S --> L7S
  L5 --> L6L --> L7L
  L7S --> L8
  L7L --> L8
  L6S --> L8
  L6L --> L8
  L8 --> L9
  L4 --> L10
  L5 --> L10
  L9 --> L10
  L10 --> L11S
  L10 --> L11L
  L10 --> L11H
  L11S --> L12
  L11L --> L12
  L11H --> L12
  L12 --> L13
  L13 --> L14 --> L15 --> L16 -.-> L17
  style L17 stroke-dasharray: 5 5
```

Shared inputs by every feature level: the 96 PNGs in `data/processed/preprocessing-20261218-100156-108340/Buddha/` and the Level 2 masks. Branch separation from L4 to L7 is strict: SIFT and SuperPoint-LightGlue archives are never mixed until L9/L10.

## 3. Level-wise processing workflow

Status column reflects `STATUS.md` and the audit. “Dest.” = where artifacts are written. All `runs/` names are directory prefixes with the timestamp suffix listed in §11.

| L | Input | Processing | Output (format) | Depends on | Dest. | Status |
|---|---|---|---|---|---|---|
| 0 | Python env, requirements files | Env restoration; synthetic SIFT, COLMAP GPU SIFT, PyCOLMAP DB, Poisson, SuperPoint/LightGlue tests | Recorded numbers in `STATUS.md` §9 only (no run dirs or scripts retained in repo) | — | `STATUS.md`, `requirements-*.txt` | IMPLEMENTED (evidence is text only) |
| 1 | Raw JPEGs (outside repo) | SHA-256 copy/verify, Pillow decode, Lanczos resize to ≤2048 px with recorded transform, Laplacian/contrast quality, 256-bit dHash similarity, SQLite catalog | 96 PNGs; CSV/JSON reports; `aakriti.sqlite` | L0 | `data/raw`, `data/processed/preprocessing-…`, `data/reports/*`, `data/metadata/catalog-…` | IMPLEMENTED |
| 2 | 96 PNGs, catalog | Pilot comparison (GrabCut, SAM box, SAM+points, U²-Net) on 12 views; U²-Net (Rembg, CPU ONNX, threshold 128) selected by qualitative review; full run; QA flags | 96 binary masks, score maps, overlays, `mask_manifest.csv`, `review_queue.csv` | L1 | `runs/masking-full-u2net-…` (pilots in `runs/segmentation-*`) | CONDITIONAL (no individual mask approval) |
| 3 | Masks, PNGs | Foreground-crop similarity (0.40 HOG, 0.30 dHash, 0.20 HSV, 0.10 aspect); sequential window 3 + loop closure + top-6/top-3 ring retrieval; graph check | `candidate_pairs.csv` (934), recovery CSV (3626), graph PNG/GraphML | L1, L2 | `runs/pairing-inputs-…`, `foreground-similarity-…`, `candidate-pairs-…`, `candidate-graph-…` | IMPLEMENTED (loop closure from filename order) |
| 4 | PNGs, masks, pairs manifest | OpenCV SIFT, foreground filter, top 4096 by response | `features/*.npz` (96), `feature_manifest.csv`, overlays | L3 | `runs/sift-features-…` | IMPLEMENTED |
| 5 | same | SuperPoint (via `lightglue` package), foreground filter, top 4096 by score, CUDA | `features/*.npz` (96), manifest, overlays | L3 | `runs/superpoint-features-…` (pilot: `superpoint-pilot-…`) | IMPLEMENTED |
| 6 | L4/L5 features, 934 pairs | SIFT: BFMatcher L2, k=2, ratio 0.75. Learned: LightGlue (filter 0.1) | per-pair `.npz` match archives + `match_manifest.csv` per branch | L4, L5 | `runs/matching-{inputs,pilot,full,audit}-…` | IMPLEMENTED |
| 7 | match archives | Deduplicate by score; `cv2.findFundamentalMat` USAC_MAGSAC, 2.0 px, conf 0.999, seed 42; Sampson residual, SVD rank, homography diagnostic | per-pair geometry `.npz`, `geometry_manifest.csv` (1868 rows) | L6 | `runs/geometry-{inputs,pilot,full,audit}-…` | IMPLEMENTED |
| 8 | L4–L7 archives, masks, catalog | Spatial, mask-boundary, geometric and matcher-confidence feature extraction | `branch_features.csv` (1868×215), `paired_features.csv` (934×410), `feature_schema.json` | L4–L7 | `runs/pair-quality-{inputs,pilot,full,audit}-…` | IMPLEMENTED (no labels) |
| 9 | L8 tables, L6/L7 archives | Gates + quality score; per-pair SIFT/LEARNED/REJECT; unified keypoint layouts and exports | `decisions.csv`, `correspondence_manifest.csv`, `hybrid/`, `learned_baseline/`, `sift_baseline/`, `layouts/` (`.npz`) | L8 | `runs/selector-{analysis,design,pilot,full,audit}-…` | IMPLEMENTED (provisional thresholds) |
| 10 | L9 exports, L4/L5 keypoints, PNGs | One SIMPLE_RADIAL camera/image (f = 1.2·max(w,h)); +0.5 px shift; verified inliers into `two_view_geometries`; raw `matches`/`descriptors` left empty | `sift_baseline.sqlite`, `learned_baseline.sqlite`, `hybrid.sqlite`, `import_plan.json` | L9 | `runs/colmap-{inputs,db-pilot,db-full,db-audit}-…` | IMPLEMENTED (provisional intrinsics) |
| 11 | 3 databases, `data/processed` | COLMAP `mapper` (min_num_matches 15, multiple_models 1, focal refined, seed 0) on working DB copies; same options per branch | `sparse/0/{cameras,images,points3D,rigs,frames}.bin`, logs, `invocation.json` | L10 | `runs/sfm-{inputs,hybrid-primary,learned-primary,sift-primary,audit}-…` | IMPLEMENTED (mapper run not scripted in repo) |
| 12 | 3 sparse models | Independent reprojection, camera, track and geometry metrics; flags only | CSV/JSON/PNG; `readiness.json`; models unchanged | L11 | `runs/sparse-quality-*` (7 runs) | IMPLEMENTED (read-only) |
| 13 | 3 sparse models | Similarity transform to canonical frame (z-up from top−bottom camera centroids; yaw from mid-ring camera; centroid origin; bbox diagonal = 1); Umeyama camera alignment of learned and SIFT onto hybrid | `sparse/0/*.bin`, `sparse_normalized.ply`, `transform.json`; aligned copies; plots | L11, L12 | `runs/alignment-inputs-…`, `coordinate-normalization-…`, `cross-branch-alignment-…`, `coordinate-alignment-{audit,plots}-…` | IMPLEMENTED (non-metric) |
| 14 | Normalized **hybrid** model, PNGs | COLMAP `image_undistorter` (1024 px), PatchMatch stereo (geometric consistency, filter), geometric stereo fusion | `workspace/`, depth/normal maps, `fused.ply` (636,440 pts; colors + normals) | L13 | `runs/dense-{inputs,workspace,pilot,full}-hybrid-…` | CONDITIONAL (visual; background points) |
| 15 | `fused.ply` | Diagnostics; SOR; radius filter; voxel connected-component clustering; conservative normal-sign flips; voxel downsample | `full_resolution.ply` (633,059), `voxel_downsampled.ply` (381,259), index/mapping `.npz`, 6 PNGs | L14 | `runs/point-cloud-{inputs,diagnostics,outliers,clustering,normals,audit}-…` | CONDITIONAL |
| 16 | `full_resolution.ply` | Open3D Poisson depth 8 (pilot) and 9; density/distance trimming M1–M4; exact cleanup M5; edge repair M6A; dominant component M6B; selection record | mesh `.ply` + `_mapping.npz` + JSON per candidate; `comparison.csv` | L15 | `runs/mesh-*` (12 runs) | CONDITIONAL (open topology; area constraint failed, exception documented) |
| 17 | M6A, M6B | Formal mesh quality assessment | — | L16 | — | **PENDING** (only `docs/LEVEL_17_HANDOFF.md` exists) |

## 4. Parallel SIFT and SuperPoint–LightGlue branches (L4–L7)

Both branches consume the same 96 working images, masks and the same 934 candidate pairs, and are kept in separate archives. Recovery pairs (3,626) are preserved but never matched.

```mermaid
flowchart LR
  IMG["96 PNG + 96 masks<br/>934 candidate pairs"]
  IMG --> SIFT["L4 SIFT<br/>128-d float32, up to 4096"]
  IMG --> SPT["L5 SuperPoint<br/>256-d, up to 4096"]
  SIFT --> BF["L6 BFMatcher L2, kNN 2, ratio 0.75<br/>score = 1 - ratio"]
  SPT --> LG["L6 LightGlue on CUDA<br/>filter threshold 0.10"]
  BF --> GS["L7 USAC_MAGSAC 2 px"]
  LG --> GL["L7 USAC_MAGSAC 2 px"]
  GS --> OUT["geometry archives per pair"]
  GL --> OUT
```

| Item | SIFT | SuperPoint + LightGlue |
|---|---|---|
| Keypoints retained (L4/L5) | 371,946 | 339,043 (detected 417,710; in-foreground 376,396) |
| Raw matches (L6) | 34,608 (min/med/max 4/21/1431) | 717,917 (0/619/2654; 1 zero-match pair BOTTOM-030/MID-019) |
| Models: estimated / no model / insufficient (L7) | 666 / 257 / 11 | 867 / 16 / 51 |
| Pairs with ≥15 unique inliers (exploratory cutoff) | 170 | 782 |
| Unique inliers | 19,030 | 499,644 |

Branch state is **not** compared or ranked here. Note: SIFT and LightGlue scores are not interchangeable (`score = 1 − ratio` vs learned confidence).

## 5. RANSAC verification and pair-quality extraction (L7–L8)

```mermaid
flowchart TD
  A["Raw correspondences per pair and branch"] --> B["Deduplicate by score<br/>unique source/target coordinates"]
  B --> C{">= 8 unique and non-degenerate?"}
  C -- no --> D["INSUFFICIENT or NO_MODEL<br/>record kept"]
  C -- yes --> E["Fundamental matrix, USAC_MAGSAC<br/>2.0 px, 0.999, 10000 it, seed 42"]
  E --> F["Recompute common Sampson residual<br/>inlier if <= 2 px"]
  F --> G["SVD rank check, homography diagnostic"]
  G --> H["geometry NPZ + manifest row"]
  D --> H
  H --> I["L8: 215 fields per branch record<br/>spatial, mask, geometry, confidence, provenance"]
  I --> J["paired_features.csv<br/>410 fields + 8 cross-branch deltas"]
```

- Pilot at L7 (13 pairs × 8 configs × 2 branches) compared FM_RANSAC and USAC_MAGSAC at 1/1.5/2/3 px; the full run used USAC_MAGSAC at 2.0 px only (**EXPERIMENTAL** sweep; the runner hash differs between pilot and full — see §13).
- L7 outcome is **geometric support**, not pair acceptance or pose truth (`Pair acceptance: NOT_ASSESSED`).
- L8 produces numerical features only; **no labels** and no learning. Pilot (16 deliberately selected pairs) gates the full run; field-check total 784,560 recorded by the audit.

## 6. Confidence-guided hybrid selector (L9)

Policy `9.2-branch-selection-v1`, config `configs/level9_selector_v1.json`. It is a **rule-based** selector; ML training is postponed.

```mermaid
flowchart TD
  P["Pair p - 934 candidates<br/>SIFT and LightGlue records from L8"] --> GS{"SIFT gates pass?<br/>estimated model, F valid, rank OK,<br/>unique inliers >= 15, ratio >= 0.25,<br/>fg occupancy >= 0.10, hull > 0,<br/>p90 Sampson <= 2 px"}
  P --> GL{"LightGlue gates pass?<br/>same gates"}
  GS -- no --> X1["SIFT ineligible"]
  GL -- no --> X2["LEARNED ineligible"]
  GS -- yes --> Q1["Q = 0.35 S + 0.25 C + 0.40 E"]
  GL -- yes --> Q2["Q = 0.35 S + 0.25 C + 0.40 E"]
  X1 --> D
  X2 --> D
  Q1 --> D{"Decision"}
  Q2 --> D
  D -- "neither eligible" --> R["REJECT - 155"]
  D -- "one eligible" --> O["that branch - ONLY_ELIGIBLE_BRANCH"]
  D -- "both eligible" --> H["higher Q, ties: support, coverage, p90, name"]
  O --> W["write exports"]
  H --> W
  W --> HY["hybrid/ - 779 pairs"]
  W --> LB["learned_baseline/ - 779 pairs"]
  W --> SB["sift_baseline/ - 168 pairs"]
```

| Quantity | Recorded value (`selector-full-20261218-210013-306417`) |
|---|---|
| Decisions | SIFT 29, LEARNED 750, REJECT 155 (sum 934) |
| Eligibility | both 168; learned-only 611; SIFT-only 0; neither 155 |
| Accepted pairs SIFT / learned / hybrid | 168 / 779 / 779 |
| Unique inliers | 14,493 / 498,659 / 454,013 |
| Graph components / largest / isolated | 7/80/5 · 1/96/0 · 1/96/0 |

Implementation details that shape downstream data:

- S = clip(log(N/15)/log(200/15)), C = weaker-endpoint foreground occupancy, E = 1 − p90/2.
- **Keypoint merge**: in the hybrid layout SIFT keypoints come first and SuperPoint indices are offset by the per-image SIFT count; there is **no cross-detector association** (hence 710,989 = 371,946 + 339,043). Possible track fragmentation is a documented risk.
- Because no pair was SIFT-only-eligible, the hybrid accepted-pair set equals the learned set (779); the hybrid differs from learned only in which branch supplies 29 pairs' correspondences. Union/intersection policies are deferred; **no weight/gate sensitivity run exists**. Thresholds are provisional.

## 7. Classical, learned and hybrid COLMAP branches (L10–L12)

```mermaid
flowchart LR
  EX["L9 exports + L4/L5 keypoints"] --> DBS["sift_baseline.sqlite<br/>371946 kp, 168 pairs"]
  EX --> DBL["learned_baseline.sqlite<br/>339043 kp, 779 pairs"]
  EX --> DBH["hybrid.sqlite<br/>710989 kp, 779 pairs"]
  DBS --> MS["mapper"] --> SS["sparse SIFT<br/>20 imgs, 1410 pts"]
  DBL --> ML["mapper"] --> SL["sparse learned<br/>96 imgs, 42866 pts"]
  DBH --> MH["mapper"] --> SH["sparse hybrid<br/>96 imgs, 43459 pts"]
  SS --> Q12["L12 read-only metrics"]
  SL --> Q12
  SH --> Q12
```

| Item | Detail |
|---|---|
| Database design (L10) | 96 cameras/rigs/frames/images per DB; `two_view_geometries` UNCALIBRATED (config 3) filled with verified inliers; raw `matches` and `descriptors` empty by design; DB hashes pinned; WAL empty |
| Mapper (L11) | Identical options in all branches (checked via `mapper.ini`); run on copies of the DBs; original DBs unchanged; one execution per branch |
| Registered images / points / mean reproj. error (px) | SIFT 20 / 1,410 / 0.634 · learned 96 / 42,866 / 1.340 · hybrid 96 / 43,459 / 1.318 |
| SIFT branch | Incomplete reconstruction (7 undersized models discarded); error not comparable to other branches |
| L12 | Read-only: reprojection, camera, track, geometry flags; 0 points removed. Recorded decision: hybrid = conditional dense candidate; learned = comparison baseline; SIFT = incomplete baseline. **“General hybrid superiority: NOT_ESTABLISHED.”** |

Provisional intrinsics (f = 1.2·max(w,h), 11 distinct image sizes, possible crops) apply to all three branches.

## 8. Coordinate normalization and dense reconstruction (L13–L14)

```mermaid
flowchart TD
  S3["3 sparse models"] --> N["L13 normalization per branch<br/>z-up, mid-ring yaw, centroid, bbox diagonal = 1"]
  N --> NH["hybrid normalized<br/>sparse/0 - primary dense input"]
  N --> A1["learned aligned to hybrid<br/>96 cameras, Umeyama"]
  N --> A2["SIFT aligned to hybrid<br/>20 cameras, Umeyama"]
  A1 --> CMP["comparison only"]
  A2 --> CMP
  NH --> UD["image_undistorter 1024 px"]
  UD --> PM["PatchMatch stereo<br/>geom consistency + filter"]
  PM --> FU["stereo fusion, geometric"]
  FU --> PLY["fused.ply 636440 pts"]
```

| Step | Detail |
|---|---|
| L13 | Transform is a similarity: **relative, non-metric**. Projection invariance audited (max discrepancy 2.05e-12 px). Learned→hybrid camera RMSE 0.1266 → 0.0078; SIFT→hybrid 1.0923 → 0.0649 (20 common cameras). Physical vertical axis and scale NOT_ESTABLISHED; SIFT orientation unresolved (no bottom cameras) |
| L14 pilot | 12 reference views, 159.5 s, mean geometric valid 30.55 % (**EXPERIMENTAL**; source-view setup differs from full) |
| L14 full | 96 references, 384 maps decoded, PatchMatch 1342.6 s, mean geometric valid 36.23 %, fusion 39.4 s, 636,440 points, 0 exact duplicates, colors and normals present |
| Executed settings | 12 source views per reference, `num_iterations 5`, `filter_min_num_consistent 2`; fusion reproj 2 px, depth err 0.01, normal 10°, `min_num_pixels 5` (taken from the run’s argument files; `configs/level14_dense_v1.json` lists 8 views — config/execution mismatch) |
| Runs | **Pinned:** `dense-full-hybrid-20261219-131121-033119`. `…130744-880161` is an unreferenced workspace-only directory |
| Not applied | Foreground masks were **not** applied during fusion (mask approval pending); background contamination remains |
| **Branch coverage** | **Dense reconstruction was performed only for the hybrid branch.** SIFT and learned models were never densified; no dense baseline comparison exists |

## 9. Point cloud processing (L15)

```mermaid
flowchart TD
  RAW["fused.ply 636440"] --> DG["15.2 diagnostics<br/>NN distances, bbox flags"]
  RAW --> SOR["15.3 SOR k=20 sigma 2.0<br/>-2836, 633604 left"]
  RAW --> RAD["15.3 radius 8 nbrs at P99<br/>-6365, 630075 left"]
  SOR --> CL["15.4 voxel connected components, 26-conn<br/>68 comps, 21 removed, 545 pts"]
  CL --> NM["15.5 normal sign check<br/>13 flips, no global orientation"]
  NM --> FULL["full_resolution.ply 633059"]
  NM --> VOX["voxel_downsampled.ply 381259"]
  FULL --> L16["to Level 16"]
  RAD -. "compared, not combined" .-> CL
  VOX -. "fallback, never meshed" .-> L16
```

- Primary candidate chain: **SOR → component clustering → normal preparation**; the radius filter is an alternative candidate and is not combined with SOR. Clustering is voxel-based connected components, **not DBSCAN**.
- Retention from raw 99.4688 %; 3,381 points removed in total. Raw cloud unchanged (SHA verified by audit).
- Outputs are PLY (colors + normals) with `.npz` index/mapping arrays tying each retained point to its raw index and voxel.
- Open limitations: complete background removal and global outward normal orientation NOT_ESTABLISHED; thresholds are heuristic multipliers chosen after inspecting this cloud; no config file; visual review recorded as text only.
- Figures: six matplotlib PNGs (diagnostics, outlier comparisons, cluster comparison, normal comparison) in the L15 run directories.

## 10. Mesh generation and quality-guided optimization (L16)

```mermaid
flowchart TD
  IN["full_resolution.ply 633059"] --> P8["Poisson depth 8 pilot<br/>85604 V, self-intersecting"]
  IN --> P9["Poisson depth 9 = M0<br/>351691 V, 703162 T"]
  P9 --> DG["depth-9 diagnostics fast<br/>self-intersection not evaluated"]
  P9 --> T1["M1 density P1"]
  P9 --> T2["M2 density P2"]
  P9 --> T3["M3 density P5"]
  P9 --> T4["M4 density P5 AND distance > 8x spacing"]
  T4 --> M5["M5 exact cleanup<br/>duplicate verts and faces"]
  M5 --> M6A["M6A edge repair<br/>primary research mesh"]
  M5 --> M6B["M6B dominant component<br/>secondary demo mesh"]
  M6A --> SEL["selection record, exception documented"]
  M6B --> SEL
  SEL --> AUD["independent audit"]
  AUD -.-> L17["L17 - PENDING"]
```

| Item | Detail |
|---|---|
| Algorithm | Open3D screened Poisson (scale 1.1) → per-vertex density/distance trimming → exact duplicate cleanup → over-shared-edge repair (keep two largest faces) → optional dominant-component isolation |
| Quality gates (config) | cloud RMSE and P95 ≤ +5 %, total surface-area retention ≥ 90 %, 100,000 surface samples, seed 42 |
| Candidate outcomes | M1–M4 all fail the 90 % area gate (M2, M3 also exceed the RMSE gate); M5/M6A/M6B carry no constraint block. Selection of M6A therefore rests on a **documented exception** (“original total-area retention constraint: FAIL”) |
| M6A (primary) | 347,979 V / 694,402 T; boundary edges 1,474; non-manifold edges 0; non-manifold vertices 21; components 77; cloud→mesh RMSE 0.000857; coverage 98.32 %; supported-area retention 99.47 % |
| M6B (demo) | 344,687 V / 688,402 T; 1 component; cloud RMSE 0.001359 (P95 +5.01 %, marginally over limit) |
| Topology | Not watertight, not orientable, not vertex-manifold; self-intersection at depth 9 **never evaluated** (deferred to L17) |
| Metrics meaning | Distances are measured against the same cloud that Poisson consumed: internal consistency, **not** accuracy |
| **Branch coverage** | **Mesh generation was performed only for the hybrid branch.** No mesh from the unprocessed cloud, SIFT or learned branch is compared |
| Not implemented | Photographic/UV texture mapping (vertex colors only); hole filling, smoothing, decimation (disabled in config) |
| Level 17 | **PENDING** — formal mesh quality assessment; no script or run exists |

Run-directory note: `mesh-depth9-diagnostics-20261219-161430-897416` and `…163045-761753` are empty; the pinned diagnostic is `mesh-depth9-diagnostics-fast-20261219-163400-837843`.

## 11. Cross-level artifact dependency table

Full run IDs; hashes are recorded values (first 8 hex chars), not recomputed here.

| Producer | Artifact (primary files) | Run directory | Consumer(s) | Pin / checkpoint |
|---|---|---|---|---|
| L1 | `aakriti.sqlite` (SHA `bbe8447b…`); 96 PNG | `data/metadata/catalog-20261218-111125-674518`; `data/processed/preprocessing-20261218-100156-108340` | L2, L3, L8, L10, L14 | `STATUS.md` §10 |
| L2 | `mask_manifest.csv`, `masks/`, `review_queue.csv` | `runs/masking-full-u2net-20261218-145549-645721` | L3–L8, L14 | `docs/LEVEL_2_RUN.md` |
| L3 | `candidate_pairs.csv` (`fd540e10`), recovery CSV (`589044c5`) | `runs/candidate-pairs-20261218-162353-574359`; inputs `runs/pairing-inputs-20261218-161151-801359` | L4–L10 | `docs/LEVEL_3.md` |
| L4 | `features/*.npz`, `feature_manifest.csv` | `runs/sift-features-20261218-170559-065929` | L6, L8, L10 | `docs/LEVEL_4_RUN.md` |
| L5 | `features/*.npz`, `feature_manifest.csv` | `runs/superpoint-features-20261218-173738-896445` | L6, L8, L10 | `checkpoint.json`, `docs/LEVEL_5_RUN.md` |
| L6 | `{sift,lightglue}/match_manifest.csv` + `*.npz` | `runs/matching-full-20261218-181657-630627` | L7, L8, L9 | `runs/matching-audit-20261218-182853-742808` |
| L7 | `geometry_manifest.csv`, per-pair `.npz` | `runs/geometry-full-20261218-190218-811376` | L8, L9 | `runs/geometry-audit-20261218-192446-122909` |
| L8 | `branch_features.csv`, `paired_features.csv` | `runs/pair-quality-full-20261218-195809-989940` | L9 | `runs/pair-quality-audit-20261218-200827-198321` |
| L9 | `decisions.csv`, `hybrid/`, `learned_baseline/`, `sift_baseline/`, `layouts/` | `runs/selector-full-20261218-210013-306417` | L10 | `runs/selector-audit-20261218-211247-319450` |
| L10 | `sift_baseline.sqlite`, `learned_baseline.sqlite`, `hybrid.sqlite` | `runs/colmap-db-full-20261218-220816-896611` | L11 | `runs/colmap-db-audit-20261218-221637-654399` (`a883538e`) |
| L11 | `sparse/0/*.bin` per branch | `runs/sfm-hybrid-primary-20261218-223734-7506173`, `sfm-learned-primary-20261218-224855-2115332`, `sfm-sift-primary-20261218-225820-3839775` | L12, L13 | `runs/sfm-audit-20261218-232439-7556065` |
| L12 | metric CSV/JSON/PNG, `readiness.json` | `runs/sparse-quality-*` (7 runs, 101219–102922) | L13 (decision only) | `runs/sparse-quality-audit-20261219-102922-654474` (`ccec1052`) |
| L13 | `hybrid/sparse/0`, `sparse_normalized.ply`, `transform.json`; aligned learned/SIFT | `runs/coordinate-normalization-20261219-110102-313471`; `runs/cross-branch-alignment-20261219-110424-132205` | L14 (hybrid only) | `runs/coordinate-alignment-audit-20261219-110828-680270` (`75888aa8`) |
| L14 | `fusion-geometric-…/fused.ply` (`6a98b2f6`) | `runs/dense-full-hybrid-20261219-131121-033119` | L15 | `STATUS.md` L14; `dense-full-quality-20261219-134158-817360` |
| L15 | `full_resolution.ply` (`27948d08`), `voxel_downsampled.ply` | `runs/point-cloud-normals-20261219-143948-701968` | L16 | `runs/point-cloud-audit-20261219-153605-290294` (`7be429be`) |
| L16 | `M6A_edge_repair.ply` (`f4512aa1`), `M6B_dominant_component.ply` (`3a3bc69b`), `_mapping.npz`, JSON | `runs/mesh-component-repair-20261219-165606-393971` | L17 (planned) | `runs/mesh-selection-20261219-170653-030185` (`e871f31b`); `runs/mesh-audit-20261219-170839-336986` (`4d54dbb3`) |

Everything under `data/`, `runs/`, `weights/` and `reference/` is Git-ignored; the repository contains code, configs and docs only.

## 12. Verification checkpoints and reproducibility

### 12.1 Verification pattern

| Stage type | Mechanism | Examples |
|---|---|---|
| Pre-run input gate | `verify_levelN_inputs.py`: re-hashes upstream pinned files and checks counts | L3.1, L6, L7, L8, L9.1, L10.1, L11.1, L12–L16 |
| Pilot gate | Small deterministic subset must succeed before full mode | L5 (3 imgs), L6 (12 pairs), L7 (13), L8 (16), L9 (16), L10 (4 imgs/2 pairs), L14 (12 refs) |
| Post-run audit | Independent verifier recomputes counts/metrics without importing the runner | `*-audit-*` runs for L6–L10, L11, L12, L13, L15, L16; docs-only for L2, L4, L5 |
| Immutability | Originals (DBs, `.bin` models, raw cloud, inputs) re-hashed before/after | L11–L16 audits |
| Independent recomputation | Projection samples, residuals, graph metrics recomputed with separate code | L7, L9, L12 (400 samples), L13 (656 samples) |

### 12.2 Recorded checkpoint results

| L | Evidence | Result |
|---|---|---|
| 3 | graph: 1 component, 0 bridges | PASS |
| 4–5 | 96 archives, 96 overlays decoded; pilot/full 3/3 (L5) | PASS |
| 6 | 192 + 1868 + 24 archives; pilot/full 12/12 both branches | PASS |
| 7 | 1868 geometry and matching archives | PASS |
| 8 | 784,560 field checks | PASS |
| 9 | 3,950 source hashes, 1,726 exports; 16 pilot decisions agree | PASS |
| 10 | 288 DB image records, 1,726 pair records, SQL integrity | PASS |
| 11 | 15 binary model files, config equivalence | PASS |
| 12 | 75 artifacts, 10 plots decoded, 15/15 binaries | PASS |
| 13 | 132,011 point + 666,686 observation checks | PASS |
| 14 | 384 maps decoded; raw cloud integrity | PASS technical; visual CONDITIONAL |
| 15 | 21 artifacts, 633,059 voxel memberships | PASS technical; visual CONDITIONAL |
| 16 | 9 summaries, 14 pinned files, 2 meshes | PASS technical; visual CONDITIONAL |

### 12.3 Reproducibility status

| Aspect | State |
|---|---|
| Determinism | Seeds recorded (SIFT/SuperPoint 42, RANSAC 42, mapper 0, mesh sampling 42); pilot/full exact agreement shown for L5, L6, L9 (L7 not) |
| Re-run evidence | One execution per branch for L11; no repeat runs for SfM, PatchMatch, Poisson |
| Environment | Lock file + `docs/ENVIRONMENT.md`; restoration verified on the **same laptop only** |
| Unscripted steps | L11 mapper invocation and L14 COLMAP undistort/PatchMatch/fusion were launched outside tracked scripts (arguments recorded in the run directories); Level 0 scripts were deleted from the repo |
| Provenance | Timestamped write-once run dirs; summaries embed input/output SHA-256 and script SHA-256 |
| Not in Git | All data and outputs (`.gitignore`); a fresh clone cannot reproduce or verify results |
| Hashes | Quoted from summaries in this document, not recomputed during its preparation |

## 13. Data-flow dependencies and implementation limitations

### 13.1 Critical dependencies

1. **Masks govern everything downstream.** 96 masks used provisionally (46 flagged, 0 individually approved); they enter L3 similarity, L4/L5 filtering, L8/L9 features (foreground occupancy), and L14 workspace preflight. Not applied in L14 fusion.
2. **Provisional intrinsics** (L10) propagate to all three SfM branches, L13, L14.
3. **Hybrid layout coupling.** L9 unified indices must match L4/L5 keypoint ordering; L10 hybrid DB relies on SIFT-first stacking.
4. **Hybrid-only tail.** L13 normalizes all branches but only the hybrid model feeds L14→L16; learned/SIFT stop at L13 (comparison alignment).
5. **Hash chain.** Each level pins upstream hashes; re-running any upstream level creates a new run dir that downstream verifiers will reject until pins are updated.
6. **Normalized frame.** L14–L16 numbers are in the unit-diagonal frame; spacing-derived thresholds (e.g. `reference_point_spacing 0.000611413`) are frame-dependent and calibrated on this cloud.

### 13.2 Implementation limitations (as built)

| Area | Limitation |
|---|---|
| Scope | One object, one session; no ground truth, no metric scale, no accuracy measure |
| Claims | Hybrid superiority **not established** (L12 states this); absolute geometric accuracy, scale, surface completeness NOT_ESTABLISHED |
| L2 | Segmentation choice is qualitative; no GT masks |
| L3 | Loop-closure and ordering inferred from filenames; weights/top-k provisional |
| L7 | 15-inlier cutoff exploratory; residual statistics differ by definition (pooled vs per-pair median) |
| L9 | Provisional gates; no sensitivity analysis; hybrid accepted set equals learned set |
| L10 | Detector tracks not merged across SIFT/SuperPoint |
| L11 | SIFT registers 20/96 images; single execution per branch |
| L14 | Hybrid only; whole-image valid-depth coverage; background points; 3.2 GiB free RAM at preflight |
| L15 | Heuristic thresholds; no global normal orientation; background removal incomplete |
| L16 | Open topology; area constraint failed (exception); no depth-9 self-intersection result; no texture; no baseline mesh |
| L17 | **PENDING** |
| Visuals | No saved render of any sparse model, dense cloud, cleaned cloud or mesh; "visual CONDITIONAL PASS" statements are text records |

### 13.3 Unresolved inconsistencies affecting this document

| # | Inconsistency | Treatment here |
|---|---|---|
| 1 | `STATUS.md` header ("Next: Level 7", "last updated 18 December") and §12–13 are stale versus the L3–L16 checkpoints | Used checkpoint sections |
| 2 | `configs/level14_dense_v1.json` (8 source views) vs executed run (12 views, iteration and filter parameters not in config) | Executed values reported |
| 3 | L16 total-area retention (≈87.7 % by audit computation; not recorded as a field for M5/M6A/M6B) vs the 99.47 % supported-area figure in `STATUS.md` | Stated as “exception documented”; no new figure asserted |
| 4 | SAM point-refinement documented as "no run result" while `runs/segmentation-sam-points-20261218-142248-854950` exists | Listed as EXPERIMENTAL pilot |
| 5 | Orphan/duplicate/empty run directories (`dense-full-hybrid-…130744`, empty `mesh-depth9-diagnostics-…` ×2, twin `selector-design-…`, twin `coordinate-alignment-plots-…`) | Excluded from the pinned chain |
| 6 | L7 runner hash differs between pilot and full | Pilot treated as EXPERIMENTAL |
| 7 | `defense/00_PROJECT_OVERVIEW.md` referenced but absent | Document made self-contained |
