# 03 — Experimental Results (Buddha-S01, Levels 0–16)

Scope: recorded results of experiments that were **actually executed** for Buddha-S01. No experiment was run, and no parameter changed, in preparing this document.

## 0. Evidence rules used

| Tag | Meaning |
|---|---|
| **[R]** | Recorded directly in a run file (`summary.json`, CSV, `parameters.json`, `execution*.json`) that I opened for this document |
| **[D]** | Recorded in `STATUS.md` or `docs/LEVEL_*_RUN.md` (or in `defense/PROJECT_AUDIT.md`, which cites them); the underlying run file was not re-opened here |
| **[C]** | Calculated by me from recorded values; formula given |
| **n/a** | Not recorded / not available — never estimated |

- Hashes are not repeated here except where a result is pinned; none were recomputed.
- "Technical PASS" = the run completed and its checks/audit passed. It is **not** visual approval and **not** geometric accuracy. No ground truth, metric scale, or reference scan exists for any level.
- Dense reconstruction (L14), point-cloud processing (L15) and meshing (L16) were **performed only for the hybrid branch**. No dense cloud or mesh exists for the SIFT or learned branch, and no baseline mesh comparison was performed.
- Conflicts between sources are listed in §9 instead of being resolved silently.
- Primary run evidence is quoted by run ID; full paths are `runs/<run-id>/…` unless stated (Level 1 runs are under `data/reports/`).

## 1. Experimental setup

### 1.1 Hardware and software [D: `STATUS.md` §2–6; run JSON for torch/CUDA/GPU names]

| Item | Value |
|---|---|
| CPU / RAM | AMD Ryzen 7 8845HS / 16 GB |
| GPU | NVIDIA GeForce RTX 4050 Laptop, 6141 MiB (confirmed in `segmentation-sam-…/run.json`, `resources_timeseries.csv`); driver 610.91 [D] |
| OS | Windows 11 |
| Python / NumPy / SciPy / OpenCV | 3.11.7 / 1.26.4 / 1.15.3 / 4.11.0 |
| PyTorch / CUDA | 2.9.1+cu126 / 12.6 [R: `sam` run JSON] |
| COLMAP / PyCOLMAP / Open3D | 4.2.1 CUDA CLI (commit bd1fcf6) / 4.2.1 CPU / 0.19.0 |
| Pretrained models | SuperPoint + LightGlue (`lightglue` rev `5a650c44…`), SAM ViT-B, U²-Net (Rembg 2.0.77, ORT 1.32.0, CPU) |
| Free RAM caveat | below the 6 GiB provisional guard at L14 preflight (3.23 GiB) and L16 input check (3.41 GiB) [D] |

Environment restoration passed on the **same laptop only** (`docs/ENVIRONMENT.md`).

### 1.2 Dataset and capture [R/D]

| Item | Value | Source |
|---|---|---|
| Object / session | Buddha statue, Buddha-S01 | `STATUS.md` §10 |
| Images | 96 JPEG → 96 PNG; bottom 35 / mid 33 / top 28 | `data/reports/ingestion-20261218-084900-194214` |
| Source size | 611,850,421 B; 68 images 9000×12000; 28 top images varying sizes | ingestion/metadata runs |
| Working images | 89 resized, 7 native; 288,434,828 B; long edge ≤ 2048 px | `preprocessing-20261218-100156-108340` |
| EXIF | Camera model, lens, focal length, capture time **missing on all 96**; orientation = 1 on all | `metadata-20261217-205012-964416` |
| Capture | Handheld, manual clockwise rotation, uneven steps, different starting views; nominal 15° step not reliable | `STATUS.md` §10 |
| Known uncertainties | Possible image crops (top ring); intrinsics unknown (provisional f = 1.2·max(w,h) used from L10 onward); mask approval pending; capture order only inferred from filenames | `docs/LEVEL_1.md`, `LEVEL_10.md` |

## 2. Level-wise quantitative results

### L0 — Environment and synthetic verification [D: `STATUS.md` §9]

No raw run outputs or scripts remain in the repository (scripts deleted in commit `2389023`); all numbers below are text records only. Synthetic data; not reconstruction evidence.

| Experiment (run ID) | Recorded result |
|---|---|
| 01 OpenCV SIFT (`20261217_081608_113195`) | 900×600; 427 keypoints; descriptors (427,128) float32; PASS |
| 02 COLMAP GPU SIFT (`20261217_144010_770`) | SIMPLE_RADIAL; 912 keypoints; uint8 (912,128); 0.036 min; exit 0 |
| 03 DB inspection | 1 camera, 1 image, 912 keypoints/descriptors, 0 matches |
| 04 Poisson depth 6 (`20261217_092438_781689`) | 5000 pts (r=1, seed 42) → 15,470 V / 30,936 T; 0.4009 s; boundary 0, non-manifold 0; near-degenerate 2; self-intersecting pairs 2; area error 0.0336 %; volume error 0.0068 %; radial RMSE 0.000534 |
| 05 Poisson depth 5 (`20261217_093617_496003`) | 4,004 V / 8,004 T; 0.3121 s; near-degenerate 0; self-intersecting True; area error 0.0307 %; volume error 0.1201 %; radial RMSE 0.000642 |
| 06 SuperPoint + LightGlue (`20261217_094534_101149`) | Synthetic pair (15°, ×0.9, (20,10) px): 660/534 kp, 390 matches; ≤1 px 31.79 %, ≤3 px 61.03 %, ≤5 px 80.00 %; mean error 3.30 px; extraction 1.24 s; matching 0.361 s; peak GPU 319.35 MiB |

### L1 — Inventory, preprocessing, quality [R: `data/reports/*`]

| Measure | Value |
|---|---|
| Verified files | 96 (35/33/28); 192 hashes checked in catalog; SQLite integrity ok; 0 FK errors; catalog SHA-256 `bbe8447b…a8955` [D] |
| Integrity | 96/96 decode; 68 large-image warnings (bottom + mid) [D] |
| Laplacian variance (global) | min 40.89 / p25 78.48 / median 98.26 / p75 125.21 / max 291.30 (`quality-20261218-103946-358191/quality_summary.json`) [R] |
| Laplacian variance, bottom ring | min 43.94 / median 83.18 / max 161.69 [R] |
| Mean intensity (global) | 70.74 – 121.67, median 102.17 [R] |
| RMS contrast (global) | 36.62 – 65.22, median 58.01 [R] |
| Any-channel saturation | 0.27 – 1.29 %, median 0.56 % [R] |
| Near-black / near-white | ≤ 0.0006 % / ≤ 0.038 % [R] |
| Automatic rejection | none (`automatic_rejection: false`) [R] |
| Pairwise dHash | 4,560 pairs (1,501 within-ring), 256-bit; 9 review pairs; 0 automatic exclusions (`similarity-20261218-105757-771932/summary.json`) [R] |

A sharpness cut-off of 100 would discard 49 of 96 views (`docs/LEVEL_1.md`) [D]; not applied.

### L2 — Segmentation pilots and masking

**Pilot (12 views: BOTTOM-005/015/020/027, MID-006/011/018/022, TOP-001/008/014/028; manifest `segmentation-pilot-20261218-125543-311255`)**

| Method (run) | Executed | Recorded outcome | Status |
|---|---|---|---|
| GrabCut, hand boxes v1 (`segmentation-grabcut-…130919-589317`) | yes | superseded by corrected boxes | superseded |
| GrabCut, corrected boxes (`…133834-010358`) | 12/12, 3 iterations, seed 42, 760 px preview | `generated_pending_review`, 0 degenerate | EXPERIMENTAL |
| SAM ViT-B box-only (`segmentation-sam-…141035-179166`) | GPU; model load 2.44 s | per-image IoU vs GrabCut in `results.csv` | EXPERIMENTAL |
| SAM box + adaptive points (`segmentation-sam-points-…142248-854950`) | **executed** (12/12, status `generated_pending_review`; model load 1.93 s) | 1 prompt disagreement; e.g. BOTTOM-015 395 components / 61.5 % coverage; MID-018 6 components [D] | EXPERIMENTAL (docs still say "prepared only" — §9) |
| Rembg U²-Net (`segmentation-rembg-u2net-…144255-359788`) | CPU, 4 threads, threshold 128 | 12/12, 0 degenerate; mean inference 1.004 s/image; IoU vs GrabCut 0.520 (MID-022) – 0.994 (TOP-028); vs box-SAM ≈0.99 on 7 views and ≈0 on 5 [D, `results.csv` columns exist] | selected (qualitative review) |

Per-method aggregate coverage/time for GrabCut and SAM pilots: **n/a** (not recorded in a summary; `results.csv` exists but was not aggregated, because quoted fields make naive aggregation unreliable). The model selection is qualitative; no ground-truth masks exist.

**Full masking (`masking-full-u2net-20261218-145549-645721/summary.json`)** [D/R]

| Measure | Value |
|---|---|
| Masks | 96 (35/33/28); degenerate 0; foreground-quality records 96 |
| Review-flagged | 46 (`review_queue.csv` 46 rows); automatically rejected 0 |
| Flag counts | border contact 38; multiple components 12; coverage outside pilot range 3 (sum 53 flag occurrences; overlap allowed) |
| Foreground coverage min / median / max | 22.85 / 37.29 / 52.63 % |
| Foreground Laplacian variance min / median / max | 56.49 / 215.38 / 689.57 |
| Pilot repeat | 12/12 pixel-identical, min IoU 1.000 (reproducibility, not accuracy) |
| Mean inference | 0.93746 s/image (CPU) |
| `visual_review` | **PENDING**; no individual mask approval |

### L3 — Candidate pairs and graph [R/D: runs `pairing-inputs-…`, `foreground-similarity-…`, `candidate-pairs-…`, `candidate-graph-…`]

| Measure | Value |
|---|---|
| Foreground similarity (4,560 pairs) | min / median / max 0.5172 / 0.6457 / 0.9467; 14.97 s |
| Candidate pairs / recovery pairs | 934 / 3,626 |
| Strategy counts | sequential 270; adjacent-ring 504; non-adjacent-ring 142; loop closure 18 (sum 934) |
| Reduction | 79.5175 % = 1 − 934/4560 [C; matches recorded] |
| Ring pairs (candidates) | bottom-bottom 105; bottom-mid 278; bottom-top 142; mid-mid 99; mid-top 226; top-top 84; within-ring 288, cross-ring 646 |
| Graph | 96 nodes, 934 edges, 1 component, 0 isolated, 0 bridges, 0 articulation points; degree min/median/mean/max 15/18/19.4583/29; density 0.2048; diameter 4; avg shortest path 2.1171 |

### L4–L5 — Feature extraction

| Measure | L4 SIFT (`sift-features-20261218-170559-065929`) | L5 SuperPoint (`superpoint-features-20261218-173738-896445`) |
|---|---|---|
| Images processed | 96/96 | 96/96 |
| Descriptor | 128-d float32 | 256-d |
| Detected → foreground → retained | n/a → n/a → **371,946** | 417,710 → 376,396 → **339,043** |
| Retained per image min / median / max | 2,034 / 4,096 / 4,096 | 2,338 / 3,567.5 / 4,096 |
| Cap / weak threshold | 4,096 / 100 | 4,096 / 100 |
| Median 8×8 grid coverage | 94.80 % | 100 % |
| Boundary-risk share | 8.18 % (radius 5.3·size+1) | 16.33 % (32 px) — **definitions differ** |
| Weak / zero-feature images | 0 / 0 | 0 / 0 |
| Extraction time | 66.869 s (CPU) | 15.1914 s (GPU) |
| Total execution time | 132.159 s | 91.9105 s |
| Peak GPU | n/a (CPU) | 1,553.36 MiB |
| Key settings | contrast 0.04, edge 10, σ 1.6, 3 layers | det. threshold 0.0005, NMS 4, border 4 |
| Reproducibility | no pilot | pilot/full exact array agreement 3/3 |

### L6 — Matching [R: `matching-audit-20261218-182853-742808`, `matching-full-…`; D]

| Measure | SIFT (BF, L2, ratio 0.75) | LightGlue (filter 0.10) |
|---|---|---|
| Pairs succeeded | 934/934 | 934/934 |
| Raw correspondences | 34,608 | 717,917 |
| Per-pair min / median / max | 4 / 21 / 1,431 | 0 / 619 / 2,654 |
| Zero-match pairs | 0 | 1 (BOTTOM-030/MID-019) |
| Matching time | 73.8114 s | 78.7243 s |
| Peak GPU | n/a | 531.5684 MiB |
| Pilot/full exact agreement (12 pairs) | indices 12/12, scores 12/12 | indices 12/12, scores 12/12 |

### L7 — Geometric verification (USAC_MAGSAC, 2.0 px, conf 0.999, ≤10,000 it., seed 42, 1 thread) [R: `geometry-audit-20261218-192446-122909`, `geometry-full-…`]

| Measure | SIFT | SuperPoint–LightGlue |
|---|---|---|
| Estimated / no valid model / insufficient | 666 / 257 / 11 | 867 / 16 / 51 |
| Raw → unique correspondences | 34,608 → 33,228 | 717,917 → (unique = raw per audit) |
| Raw / unique inliers | 20,041 / 19,030 | n/a / 499,644 |
| Inlier share of raw matches | 57.9 % [C = 20,041/34,608] | 69.6 % [C = 499,644/717,917] |
| Pooled unique-inlier median residual | 0.221443 px | 0.765415 px |
| Models with < 15 / ≥ 15 unique inliers | 496 / 170 | 85 / 782 |
| Near-zero pair-median residuals | 0 | 64 |
| Native/common mask disagreements | 0 | 5 |
| Geometry time | 120.162 s | 293.238 s |
| 15-inlier graph (exploratory) | 170 edges, 6 components, largest 91, isolated 5 | 782 edges, 1 component, largest 96, isolated 0 |

Model overlap: both 631; SIFT-only 35; LightGlue-only 236; neither 32; union 902. Homography-dominant flags and errors 0 in both. Pilot sweep (13 pairs × FM_RANSAC/USAC_MAGSAC × 1/1.5/2/3 px) is EXPERIMENTAL; its runner hash differs from the full run (§9). Pair acceptance, pose and accuracy: not assessed.

### L8 — Pair-quality features [R: `pair-quality-full-20261218-195809-989940`, `-audit-…`]

| Measure | Value |
|---|---|
| Branch records / fields | 1,868 × 215 |
| Paired records / fields | 934 × 410 (includes 8 cross-branch deltas) |
| Audited field checks | 784,560 = 1,868·215 + 934·410 [C; matches recorded] |
| Non-finite raw residuals | SIFT 4,783; LightGlue 689 |
| Pilot | 16 pairs (32 branch rows), deterministic selection, not random |
| Labels / training | none; ML selector postponed |

Per-feature distributions are in `selector-analysis-20261218-202854-281052/*.csv` (L9.1); not summarized here.

### L9 — Hybrid selector [R: `selector-full-20261218-210013-306417`; policy `configs/level9_selector_v1.json`]

| Measure | Value |
|---|---|
| Decisions | SIFT 29 / LEARNED 750 / REJECT 155 (sum 934) |
| Eligibility | both 168; learned-only 611; SIFT-only 0; neither 155 |
| Ring-pair decisions (SIFT/LEARNED/REJECT) | bottom-top 0/88/54; bottom-mid 0/211/67; mid-top 14/189/23; mid-mid 7/91/1; bottom-bottom 4/95/6; top-top 4/76/4 [D] |
| Pilot | 16 pairs: SIFT 3, LEARNED 3, REJECT 10 |
| Audit | 3,950 source hashes; 192 feature, 1,868 matching, 1,868 geometry archives; 1,726 exports; 16 pilot decisions agree |

`graph_metrics.csv`:

| Graph | Edges | Components | Largest | Isolated | Cross-ring | Bridges | Artic. pts | Degree min / median / max |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| candidate | 934 | 1 | 96 | 0 | 646 | 0 | 0 | 15 / 18 / 29 |
| SIFT baseline | 168 | 7 | 80 | 5 | 92 | 11 | 11 | 0 / 4 / 7 |
| learned baseline | 779 | 1 | 96 | 0 | 502 | 0 | 0 | 6 / 16 / 26 |
| hybrid | 779 | 1 | 96 | 0 | 502 | 0 | 0 | 6 / 16 / 26 |

Unique inliers: SIFT 14,493; learned 498,659; hybrid 454,013 (hybrid/learned = 91.05 % [C = 454,013/498,659]). The hybrid graph is identical to the learned graph in size and topology (no SIFT-only-eligible pair). No selector sensitivity or ablation was run.

### L10 — COLMAP database integration [R/D: `colmap-db-full-20261218-220816-896611`, audit `colmap-db-audit-…`]

| Measure | SIFT | Learned | Hybrid |
|---|---:|---:|---:|
| Image / camera / rig / frame records | 96 each | 96 each | 96 each |
| Keypoints | 371,946 | 339,043 | 710,989 |
| `two_view_geometries` rows (verified pairs) | 168 | 779 | 779 |
| Verified inliers | 14,493 | 498,659 | 454,013 |
| Components / largest / isolated | 7 / 80 / 5 (IDs 3,15,30,38,66) | 1 / 96 / 0 | 1 / 96 / 0 |
| Max Sampson residual (px) | 1.99818 | 1.99999646 | 1.99999646 |
| Database size | 3.34 MB | 7.43 MB | 10.06 MB |

Aggregates: 288 image records, 1,421,978 keypoints, 1,726 pair records, 967,165 inliers. Hybrid keypoints = 371,946 + 339,043 [C, equals recorded]. Raw `matches`/`descriptors` tables are empty by design. Pilot: 4 images, 2 pairs (inliers 1,394 / 4,545 / 3,364). Camera model: SIMPLE_RADIAL, f = 1.2·max(w,h) (provisional).

### L11 — Sparse reconstruction (COLMAP mapper, identical options) [R: `sfm-*-primary-*/execution*.json`, `mapper.log`; `sfm-audit-20261218-232439-7556065`]

| Measure | SIFT | Learned | Hybrid |
|---|---:|---:|---:|
| Registered images | 20 | 96 | 96 |
| Sparse points | 1,410 | 42,866 | 43,459 |
| Observations | 5,040 | 220,093 | 216,420 |
| Mean track length | 3.574 | 5.134 | 4.980 |
| Mean reprojection error (px) | 0.634393 | 1.339665 | 1.318277 |
| Mapper runtime (s) | 6.5792 | 297.7468 | 280.2124 |
| Exit code | 0 | 0 | 0 |

Mapper options: `min_num_matches 15`, `multiple_models 1`, `num_threads 8`, `random_seed 0`, focal and extra-parameter refinement on, principal point fixed, BA on CPU. SIFT log: 7 undersized models discarded. One execution per branch; audit: 15 binary model files, configuration equivalence PASS. Mapper runtimes cover the mapper only. Visual statements ("hybrid recognizable", "learned visually similar") are user/manual records [D] with no saved image.

### L12 — Sparse quality comparison [R: `sparse-quality-comparison-20261219-102717-472990/comparison.csv`, `hybrid_vs_learned.csv`]

| Metric | SIFT | Learned | Hybrid |
|---|---:|---:|---:|
| Registration rate (%) | 20.83 | 100 | 100 |
| Registered bottom / mid / top | 0 / 12 / 8 | 35 / 33 / 28 | 35 / 33 / 28 |
| Point mean error (px) | 0.6344 | 1.3397 | 1.3183 |
| Observation mean / median / RMSE / P95 (px) | 0.6749 / 0.5339 / 0.8679 / 1.7449 | 1.5594 / 1.4421 / 1.7965 / 3.1953 | 1.5360 / 1.4152 / 1.7756 / 3.1823 |
| Mean distinct-view support | 3.572 | 5.050 | 4.907 |
| Repeated-image tracks (count / %) | 3 / 0.21 | 2,692 / 6.28 | 2,413 / 5.55 |
| Median best effective angle (°) | 16.77 | 42.28 | 41.69 |
| Cross-ring points | 1,277 | 27,805 | 29,113 |
| Geometry diagnostic flags | 165 | 2,010 | 2,023 |
| Camera diagnostic (radial k IQR) flags | 0 | 17 | 17 |
| Radius-outlier flags | 76 | 120 | 244 |
| Invalid projections / non-positive depths | 0 / 0 | 0 / 0 | 0 / 0 |
| Common-image (20 images) mean obs. error (px) | 0.6749 | 1.6438 | 1.5724 |
| Readiness label | INCOMPLETE_RECONSTRUCTION | CONDITIONAL_DENSE_PILOT_CANDIDATE | CONDITIONAL_DENSE_PILOT_CANDIDATE |

Hybrid vs learned (`hybrid_vs_learned.csv`, recorded; relative change = (hybrid − learned)/learned):

| Metric | Learned | Hybrid | Change |
|---|---:|---:|---:|
| Sparse points | 42,866 | 43,459 | +1.38 % |
| Observations | 220,093 | 216,420 | −1.67 % |
| Point mean error (px) | 1.3397 | 1.3183 | −1.60 % |
| Observation mean error (px) | 1.5594 | 1.5360 | −1.50 % |
| Common-image mean error (px) | 1.6438 | 1.5724 | −4.34 % |
| Mean distinct-view support | 5.050 | 4.907 | −2.84 % |
| Cross-ring points | 27,805 | 29,113 | +4.70 % |
| Flagged points | 2,010 | 2,023 | +0.65 % |
| Radius-outlier flags | 120 | 244 | +103.33 % |

Interpretation limits: differences are small, mixed in sign (some favour hybrid, some learned), from one run per branch, with no ground truth and no repeat-run variance. **Hybrid superiority is not established** (L12 records "general hybrid superiority: NOT_ESTABLISHED"). SIFT's lower reprojection error reflects 20/96 registered images; on those same 20 images SIFT 0.675 px vs learned 1.644 px vs hybrid 1.572 px (recorded) — reprojection error is not an accuracy measure.
Audit: 400 direct projection samples, max discrepancy 6.845e-13 px; 15/15 binaries, 75 artifacts, 10 plots decoded; 0 points removed.

### L13 — Normalization and alignment [D: `docs/LEVEL_13_RUN.md`, `STATUS.md`; audit `coordinate-alignment-audit-20261219-110828-680270`]

| Measure | SIFT | Learned | Hybrid |
|---|---:|---:|---:|
| Normalization scale factor | 0.1152640444 | 0.2713364049 | 0.2389093329 |
| Normalized bbox diagonal | 1.0 | 1.0 | 1.0 |

| Alignment to normalized hybrid | Learned | SIFT |
|---|---:|---:|
| Common cameras | 96 | 20 |
| Similarity scale | 0.8784106353 | 1.0177365450 |
| Camera RMSE before → after | 0.1265587929 → 0.0077882285 (−93.85 %) | 1.0922978825 → 0.0649091862 (−94.06 % [C = 1 − 0.0649092/1.0922979]) |
| Mean rotation difference after | 0.133728° | 4.002792° (before: 98.13°) |
| Relative RMSE | 0.008886 | 0.159824 |

Audit: 5 transformations; 132,011 point and 666,686 observation transforms checked; 656 direct projection samples; max discrepancy 2.046e-12 px; 15 original binaries and 37 artifacts verified; 0 points removed. The frame is relative (non-metric); physical vertical axis and scale NOT_ESTABLISHED; SIFT orientation unresolved (no bottom cameras).

### L14 — Dense reconstruction (hybrid only) [R: `dense-full-hybrid-20261219-131121-033119` and sub-runs]

| Measure | Pilot (`dense-pilot-hybrid-20261219-123046-081548`) | Full (pinned) |
|---|---:|---:|
| Reference images | 12 (5 bottom, 5 mid, 2 top) | 96 |
| Maps decoded | 48 | 384 |
| PatchMatch runtime | 159.501 s | 1,342.606 s |
| Mean geometric valid depth | 30.5528 % | 36.2332 % (median 36.5990; min 22.3425; max 52.4097) |
| Mean photometric valid depth | n/a | 99.9882 % |
| Empty maps | 0 | 0 |
| Fusion runtime | — | 39.365 s |
| Dense points | — | 636,440 (file 17,184,127 B ≈ 16.39 MiB) |
| Duplicates / non-finite | — | 0 exact duplicates; finite coordinates PASS |
| Colors / normals | — | present (100 % unit normals) |
| NN distance median (50,000-sample) | — | 0.0006119945 (normalized units) |
| Executed settings | 7–8 explicit source views | 12 source views, `num_iterations 5`, geom. consistency, filter min consistent 2; fusion: reproj 2 px, depth err 0.01, normal 10°, min pixels 5; `max_image_size 1024` |

Ring means of geometric valid depth (full): bottom 35.95 %, mid 30.88 %, top 42.89 % [D]. Pilot → full for the same 12 references: 30.55 % → 35.19 % (9 of 12 improved) [D] — not a controlled comparison because source-view settings differ. Dense/sparse point ratio 14.645 [C = 636,440/43,459]. Resource log: §5. Pinned output SHA-256 `6a98b2f6…`. Visual assessment CONDITIONAL PASS (text record only); background contamination, isolated points, uneven density and surface noise are recorded. Foreground masks were not applied in fusion. Coverage is whole-image, not object-only. **Dense reconstruction for the SIFT and learned branches: not performed.**

### L15 — Point cloud cleaning and normals (hybrid only) [R: `point-cloud-*` runs; `outliers/summary.json`]

| Stage | Result |
|---|---|
| Raw dense cloud | 636,440 pts; bbox extent [1.106, 0.526, 0.905]; max NN distance 0.44218 [D] |
| Diagnostics flag (robust bbox P0.5–P99.5) | 19,068 pts (2.996 %) — diagnostic only |
| 15.3 SOR (k=20, σ=2.0, threshold 0.005667848) | retained 633,604; removed 2,836; retention 99.554 % |
| 15.3 Radius (8 neighbours, r = 0.004007639, P99) | retained 630,075; removed 6,365; retention 99.000 % |
| Filter overlap | both 2,630; SOR-only 206; radius-only 3,735; union 6,571 [D] |
| 15.4 Clustering (voxel 0.0025448743, 26-conn., on SOR output) | 68 components; 21 removed (545 pts); 47 kept; **633,059** retained |
| 15.5 Normals | 13 conservative sign flips; negative-dot share 1.4714 % → 1.4679 %; opposite-tangent pairs 3,887 → 3,713 [D] |
| Voxel downsample (voxel 0.001222826) | 381,259 pts (60.22 % of cleaned [C = 381,259/633,059]); 3,279 fallback normals |
| Cleaned bbox extent | [0.392, 0.336, 0.690]; max NN distance 0.0053 [D] |
| Retention raw → final | 99.4688 % [C = 633,059/636,440], 3,381 removed |

Runtimes: inputs 1.41 s; diagnostics 9.48 s; outliers 13.08 s (candidates 1.79 s and 1.83 s); clustering 8.80 s; normals 19.43 s; audit 6.01 s [R]. Audit: 5 summaries, 21 artifacts, 6 plots decoded, 633,059 voxel memberships; raw cloud SHA unchanged. Only two outlier candidates (SOR σ=2, radius P99) exist; they were compared, not combined. Full-resolution output feeds L16; the voxel candidate was never meshed. Complete background removal and global outward normal orientation: NOT_ESTABLISHED.

### L16 — Mesh generation, optimization, repair, selection (hybrid only)

**Poisson baselines** [R: `mesh-poisson-pilot-…155905-799081`, `mesh-poisson-depth9-…161137-938825`, `mesh-diagnostics-…160141-199541`, `mesh-depth9-diagnostics-fast-…163400-837843`]

| Measure | Depth 8 | Depth 9 (= M0) |
|---|---:|---:|
| Vertices / triangles | 85,604 / 171,099 | 351,691 / 703,162 |
| Poisson runtime | 2.2578 s (total 2.711 s) | 7.6635 s (total 8.449 s) |
| Peak process memory | 0.204 GiB | 0.393 GiB |
| Boundary / non-manifold edges | 79 / 5 | 78 / 31 |
| Components | 11 | 69 |
| Zero-area / near-zero-area | 0 / 18 | 4 / 110 |
| Duplicate vertices / triangles | 0 / 2 | 2 / 12 |
| Cloud→mesh RMSE | 0.001060197 | 0.000857319 |
| Mesh→cloud RMSE | 0.014397341 | 0.013818133 |
| Self-intersecting | **true** | NOT_EVALUATED (deferred) |
| Diagnostic runtime | 140.965 s | 14.160 s (fast variant, self-intersection skipped — not comparable) |

Depth 9 was selected for optimization; depth 8 was not optimized.

**All mesh candidates** [R: `mesh-optimization-20261219-164231-398766/comparison.csv` for M0–M4; `mesh-topology-repair-…165345-601015` for M5; `mesh-component-repair-…165606-393971` for M6A/M6B]

| Candidate | Rule | Vertices | Triangles | Components | Boundary edges | Non-manifold edges | Surface area | Area vs M0 [C] | Cloud RMSE | Cloud P95 | Mesh RMSE | Coverage % | Unsupported % | Original constraints |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| M0 raw | Poisson d9 | 351,691 | 703,162 | 69 | 78 | 31 | 0.5935867 | 100 % [R] | 0.00085732 | 0.00158003 | 0.0138181 | 98.3212 | 11.892 | pass (reference) |
| M1 | density < P1 | 348,172 | 695,282 | 72 | 930 | 31 | 0.5215733 | 87.868 % [R] | 0.00085812 | 0.00158054 | 0.00087657 | 98.3199 | 0.201 | **FAIL** (area) |
| M2 | density < P2 | 344,656 | 687,523 | 66 | 1,707 | 31 | 0.5138358 | 86.565 % [R] | 0.00103774 | 0.00159314 | 0.00077726 | 98.2760 | 0.020 | **FAIL** (RMSE +21.04 %, area) |
| M3 | density < P5 | 334,099 | 664,228 | 61 | 3,996 | 31 | 0.4961802 | 83.590 % [R] | 0.00134985 | 0.00168119 | 0.00070599 | 97.9970 | 0.003 | **FAIL** (RMSE +57.45 %, area) |
| M4 | density < P5 AND dist > 8×spacing | 347,981 | 694,456 | 74 | 1,400 | 31 | 0.5203373 | 87.660 % [R] | 0.00085732 | 0.00158003 | 0.00082448 | 98.3212 | 0.011 | **FAIL** (area only) |
| M5 | M4 + exact cleanup (2 dup. vertices merged, 4 zero-area, 12 duplicate faces removed) | 347,979 | 694,440 | 74 | 1,412 | 25 | 0.5203308 | 87.659 % [C] (99.9988 % of M4 [R]) | 0.00085732 | 0.00158003 | 0.00082319 | 98.3212 | 0.012 | not evaluated |
| **M6A** | M5 + edge repair (38 triangles removed) | 347,979 | 694,402 | 77 | 1,474 | 0 | 0.5203165 | 87.656 % [C] (99.9972 % of M5 [R]) | 0.00085732 | 0.00158003 | 0.00082120 | 98.3212 | 0.018 | not evaluated; total-area gate (90 %) would fail [C] |
| M6B | M5 + dominant component (6,038 triangles removed) | 344,687 | 688,402 | 1 | 1,140 | 0 | 0.5154700 | 86.840 % [C] (99.066 % of M5 [R]) | 0.00135876 | 0.00165920 | 0.00080827 | 97.9365 | 0.017 | not evaluated; RMSE +58.49 %, P95 +5.0107 % vs M5 [R] |

Area vs M0 formula: [C] = candidate surface area / 0.5935866657. Rows M0–M4 are recorded; M5, M6A, M6B total-area retention is **not recorded** by the run (only retention relative to the parent and "supported-area retention from raw") — calculated here for transparency. The original constraint block (RMSE and P95 ≤ +5 %, total area ≥ 90 %) exists only for M0–M4.

Additional recorded values:
- M6A supported-area retention from raw: 99.4695 %; estimated unsupported area 9.366e-5. M6B: 98.5440 %; 8.763e-5 [R].
- M6A: near-zero-area triangles 104; largest component 99.136 % of triangles; vertex-manifold false; orientable false; watertight false; non-manifold vertices 21 (from selection/audit record; not in the repair summary) [R/D]. M6B: near-zero 102; 1 component; same flags false.
- Self-intersection: NOT_EVALUATED for all depth-9 candidates (deferred to Level 17).
- Optimization-run runtime 44.028 s for M0–M4 (7.51 – 9.12 s each); M5 13.784 s; M6A+M6B 30.573 s [R].
- Boundary edges grow from 78 (M0) to 1,474 (M6A), 18.9× [C = 1,474/78]; components 69 → 77.

Failed/rejected candidates: M1–M4 fail the area gate; M2 and M3 also fail the RMSE gate; M3 has the lowest unsupported share (0.003 %) but the lowest coverage (97.997 %) and highest RMSE. Superseded or abnormal runs: two empty `mesh-depth9-diagnostics-…161430-897416` and `…163045-761753` (no outputs, cause not recorded); depth 8 not optimized; the voxel-downsampled cloud was never meshed.

## 3. Comparative experimental tables

### 3.1 SIFT vs SuperPoint (features; L4 vs L5) — see §2 L4–L5

| Metric | SIFT | SuperPoint | Derived [C] |
|---|---:|---:|---|
| Retained keypoints | 371,946 | 339,043 | SP/SIFT = 0.9115 (8.85 % fewer) |
| Median grid coverage | 94.80 % | 100 % | — |
| Extraction time | 66.869 s (CPU) | 15.1914 s (GPU) | 66.869/15.1914 = 4.40× (not a controlled benchmark) |
| Boundary-risk share | 8.18 % | 16.33 % | not comparable (different definitions) |

### 3.2 Classical vs learned matching and verification (L6–L7)

| Metric | Classical | Learned | Derived [C] |
|---|---:|---:|---|
| Raw correspondences | 34,608 | 717,917 | ratio 20.744 |
| Median matches / pair | 21 | 619 | — |
| Estimated geometric models | 666 | 867 | — |
| Unique inliers | 19,030 | 499,644 | ratio 26.25 [C = 499,644/19,030] |
| Pooled median residual | 0.2214 px | 0.7654 px | not a quality ranking (residual depends on inlier set size/definition) |
| Pairs ≥ 15 unique inliers | 170 | 782 | — |
| 15-inlier graph | 6 comps, 5 isolated | 1 comp, 0 isolated | — |
| Time (matching / geometry) | 73.81 s / 120.16 s | 78.72 s / 293.24 s | — |

Raw match counts are not accuracy. No ground-truth correspondences exist.

### 3.3 Classical vs learned vs hybrid (L9–L12)

| Metric | SIFT | Learned | Hybrid |
|---|---:|---:|---:|
| Accepted pairs | 168 | 779 | 779 |
| Unique inliers | 14,493 | 498,659 | 454,013 |
| Graph components / isolated | 7 / 5 | 1 / 0 | 1 / 0 |
| Registered images | 20 | 96 | 96 |
| Sparse points | 1,410 | 42,866 | 43,459 |
| Mean reprojection error (px) | 0.634 | 1.340 | 1.318 |
| Mean distinct-view support | 3.57 | 5.05 | 4.91 |
| Cross-ring points | 1,277 | 27,805 | 29,113 |
| Geometry flags | 165 | 2,010 | 2,023 |
| Mapper time (s) | 6.58 | 297.75 | 280.21 |
| Dense / mesh | not performed | not performed | **performed** |

Reading: learned and hybrid both complete 96/96; hybrid vs learned differs marginally and with mixed sign; SIFT is incomplete. This table does **not** show hybrid superiority and says nothing about absolute accuracy.

### 3.4 Point-cloud cleaning candidates (L15)

| Candidate | Points retained | Removed | Retention vs raw | Status |
|---|---:|---:|---:|---|
| Raw fused cloud | 636,440 | — | 100 % | input |
| `sor_sigma2` | 633,604 | 2,836 | 99.554 % | stage output; feeds clustering |
| `radius_p99` | 630,075 | 6,365 | 99.000 % | alternative candidate, not carried forward |
| Spatially cleaned (SOR + clustering) | **633,059** | 3,381 total | 99.469 % | **selected** (`full_resolution.ply`) |
| Voxel-downsampled | 381,259 | 251,800 [C = 633,059 − 381,259] | 59.90 % of raw [C] | fallback; never meshed |

### 3.5 Mesh candidates — see the L16 candidate table in §2 (M0–M6B).

## 4. Final selected artifacts

| Role | Artifact | Run ID | SHA-256 [R] | Evidence-based rationale | Not established |
|---|---|---|---|---|---|
| Sparse model (dense input) | `coordinate-normalization-20261219-110102-313471/hybrid/sparse/0` (normalized hybrid) | L13 | binaries pinned in audit `…110828-680270` (`75888aa8…` summary) | 96/96 registered; L12 readiness label CONDITIONAL_DENSE_PILOT_CANDIDATE; relative frame, projection-invariant | accuracy, scale, superiority over learned |
| Original sparse models | `sfm-{sift,learned,hybrid}-primary-…/sparse/0` | L11 | `model_manifest.csv` (15 rows) | preserved unchanged | — |
| Dense cloud | `dense-full-hybrid-20261219-131121-033119/fusion-geometric-20261219-134800-676818/fused.ply` (636,440 pts) | L14 | `6a98b2f6f00e6bef003d3a1b4c18169e97c27c37940407c3981bc6dbe1db8e86` | only completed full dense run; integrity checks pass | background removal, density uniformity, completeness |
| Cleaned point cloud | `point-cloud-normals-20261219-143948-701968/full_resolution.ply` (633,059 pts) | L15 | `27948d0870989aa9fb605b94779bd8df0193d84e63a61d2751724aa5c42ae8e6` | 99.47 % retention; max NN distance reduced; original coordinates/colours preserved (audit) | outward normal orientation, complete background removal |
| **Primary research mesh** | `mesh-component-repair-20261219-165606-393971/M6A_edge_repair.ply` | L16 | `f4512aa1a8d743138585371dafff603d90c66f7cde36be600ced3879d1a3ac79` | cloud→mesh RMSE unchanged from M0 (0.000857); coverage 98.32 %; non-manifold edges 0; unsupported 0.018 % (from 11.892 %); no indiscriminate component removal | watertight, orientable, vertex-manifold, self-intersection-free, accuracy; total-area gate failed |
| Demonstration mesh | `…/M6B_dominant_component.ply` | L16 | `3a3bc69b1e4255fa27c4c6ca4f58eb8fe7ff71d170de8b42cedb8a72d7f2a72e` | single component (cleaner for display) | RMSE +58.49 %, P95 +5.01 % vs M5, lower coverage |
| Selection record / audit | `mesh-selection-20261219-170653-030185/summary.json` / `mesh-audit-20261219-170839-336986/summary.json` | L16 | `e871f31b…` / `4d54dbb3…` | status PASS; visual CONDITIONAL_PASS; exception documented | — |

Selection rationale as recorded: preserves cloud-to-mesh agreement; eliminates non-manifold edges; reduces estimated unsupported surface; avoids indiscriminate component removal. The `original_area_retention_constraint` is recorded as **FAIL** with a documented exception (“removed surface was predominantly poorly supported by the reconstructed point cloud”). Note the exception is judged against the point cloud used to build the mesh, not against an independent reference.

## 5. Execution time and computational performance

| Stage | Recorded time | Device / resource | Source |
|---|---|---|---|
| L2 Rembg inference | 0.93746 s/image (full); 1.004 s/image (pilot) | CPU, 4 threads | L2 summaries |
| L4 SIFT | 66.869 s extraction; 132.159 s total | CPU | L4 summary |
| L5 SuperPoint | 15.1914 s; 91.9105 s total; peak GPU 1,553.36 MiB | GPU | L5 summary |
| L6 matching | SIFT 73.8114 s; LightGlue 78.7243 s; peak GPU 531.57 MiB | CPU / GPU | `matching-audit` |
| L7 geometry | SIFT 120.162 s; LightGlue 293.238 s | CPU, 1 thread | `geometry-full` |
| L8–L10 stage times | n/a (not located in the summaries opened) | — | — |
| L11 mapper | 6.579 / 297.747 / 280.212 s (SIFT / learned / hybrid); sum 584.5 s [C] | CPU, 8 threads | `execution*.json` |
| L12–L13 stage times | n/a | CPU | — |
| L14 workspace preparation | 8.145 s | — | `dense-workspace-hybrid-…/execution.json` |
| L14 pilot PatchMatch | 159.501 s | GPU | pilot quality summary |
| L14 full PatchMatch | 1,342.606 s | GPU | full quality summary |
| L14 fusion | 39.365 s | — | `fusion_execution.json` |
| L15 | inputs 1.41; diagnostics 9.48; outliers 13.08; clustering 8.80; normals 19.43; audit 6.01 s (sum 58.2 s [C]) | CPU (workers 4) | run summaries |
| L16 | Poisson d8 2.26 s; d9 7.66 s; optimization M0–M4 44.03 s; M5 13.78 s; M6A/B 30.57 s; audit 11.75 s | CPU | run summaries |

GPU utilization (L14, sampled `resources_timeseries.csv`, 622 rows in the full run): pilot average 93.41 %, max 67 °C, peak reported VRAM 249 MiB; full average 93.86 %, max 70 °C, peak reported VRAM 329 MiB, minimum free RAM 5.029 GiB [D: `docs/LEVEL_14_RUN.md`; the CSV was not re-aggregated]. Peak PyTorch allocations for L5/L6 are in the table above. CPU utilization: **not measured**. L1–L3, L8–L10, L12–L13 wall-clock times: not located. End-to-end wall-clock: not recorded.

## 6. Verification status by level

| Level | Technical | Visual | Accuracy | Evidence |
|---|---|---|---|---|
| L0 | text record | — | — | `STATUS.md` §9 |
| L1 | PASS | contact sheets reviewed | — | `docs/LEVEL_1.md` |
| L2 | PASS | **PENDING** (46 flagged, none individually approved) | not established | `LEVEL_2_RUN.md` |
| L3 | PASS | — | — | graph run |
| L4–L5 | PASS (96/96 archives, overlays decoded) | overlay approval not verified | — | `LEVEL_4_RUN.md`, `checkpoint.json` |
| L6 | PASS | pilot overlays decoded | not established | `matching-audit` |
| L7 | PASS | — | pair acceptance/pose not assessed | `geometry-audit` |
| L8 | PASS | — | — | `pair-quality-audit` |
| L9 | PASS | — | no ground truth | `selector-audit` |
| L10 | PASS | — | — | `colmap-db-audit` (`a883538e…`) |
| L11 | PASS | preliminary (manual) | not established | `sfm-audit` |
| L12 | PASS | plots decoded | not established | `sparse-quality-audit` (`ccec1052…`) |
| L13 | PASS | plots decoded | relative only | alignment audit (`75888aa8…`) |
| L14 | PASS | CONDITIONAL PASS | not established | full-quality + cloud audits |
| L15 | PASS | CONDITIONAL PASS | not established | `point-cloud-audit` (`7be429be…`) |
| L16 | PASS | CONDITIONAL PASS | not established | `mesh-audit` (`4d54dbb3…`) |
| L17 | **PENDING** (not implemented) | — | — | `docs/LEVEL_17_HANDOFF.md` only |

No saved render of any sparse model, dense cloud, cleaned cloud or mesh exists, so visual statements cannot be re-checked from files.

## 7. Experimental evidence references

| Level | Run IDs |
|---|---|
| 1 | `data/reports/{metadata-20261217-205012-964416, ingestion-20261218-084900-194214, integrity-20261218-090319-118708, visual-20261218-090851-093212, preprocessing-pilot-20261218-093001-649995, preprocessing-20261218-100156-108340, quality-20261218-103946-358191, similarity-20261218-105757-771932}`; `data/metadata/catalog-20261218-111125-674518` |
| 2 | `segmentation-pilot-20261218-125543-311255`, `segmentation-grabcut-20261218-130919-589317`, `…-133834-010358`, `segmentation-prompt-revision-20261218-133833-2031257`, `segmentation-sam-20261218-141035-179166`, `segmentation-sam-points-20261218-142248-854950`, `segmentation-rembg-u2net-20261218-144255-359788`, `masking-full-u2net-20261218-145549-645721` |
| 3 | `pairing-inputs-20261218-161151-801359`, `foreground-similarity-20261218-162021-272932`, `candidate-pairs-20261218-162353-574359`, `candidate-graph-20261218-162638-872551` |
| 4–5 | `sift-features-20261218-170559-065929`; `superpoint-pilot-20261218-173521-788846`, `superpoint-features-20261218-173738-896445` |
| 6 | `matching-inputs-20261218-181030-166443`, `-pilot-…181425-267561`, `-full-…181657-630627`, `-audit-…182853-742808` |
| 7 | `geometry-inputs-20261218-185154-987453`, `-pilot-…185645-073572`, `-full-…190218-811376`, `-audit-…192446-122909` |
| 8 | `pair-quality-inputs-20261218-194148-051903`, `-pilot-…195535-736736`, `-full-…195809-989940`, `-audit-…200827-198321` |
| 9 | `selector-analysis-20261218-202854-281052`, `selector-design-20261218-204149-419008` / `…204219-076432` (identical twins), `selector-pilot-20261218-205231-140668`, `selector-full-20261218-210013-306417`, `selector-audit-20261218-211247-319450` |
| 10 | `colmap-inputs-20261218-215119-108922`, `colmap-db-pilot-20261218-220406-263859`, `colmap-db-full-20261218-220816-896611`, `colmap-db-audit-20261218-221637-654399` |
| 11 | `sfm-inputs-20261218-223444-8175657`, `sfm-hybrid-primary-20261218-223734-7506173`, `sfm-learned-primary-20261218-224855-2115332`, `sfm-sift-primary-20261218-225820-3839775`, `sfm-audit-20261218-232439-7556065` |
| 12 | `sparse-quality-{inputs-20261219-101219-364760, extraction-…101520-931107, reprojection-…101758-875929, camera-…102144-840472, geometry-…102426-574539, comparison-…102717-472990, audit-…102922-654474}` |
| 13 | `alignment-inputs-20261219-105115-243083`, `coordinate-normalization-20261219-110102-313471`, `cross-branch-alignment-20261219-110424-132205`, `coordinate-alignment-audit-20261219-110828-680270`, `coordinate-alignment-plots-20261219-111157-731117` / `…111358-051300` (identical) |
| 14 | `dense-inputs-20261219-115503-496463`, `dense-workspace-hybrid-20261219-122318-415928`, `dense-pilot-hybrid-20261219-123046-081548`, **`dense-full-hybrid-20261219-131121-033119`** (pinned), `…130744-880161` (workspace-only, unreferenced) |
| 15 | `point-cloud-{inputs-20261219-141605-363851, diagnostics-…141840-843831, outliers-…142217-111185, clustering-…142538-239731, normals-…143948-701968, audit-…153605-290294}` |
| 16 | `mesh-inputs-20261219-155104-084769`, `mesh-poisson-pilot-…155905-799081`, `mesh-diagnostics-…160141-199541`, `mesh-poisson-depth9-…161137-938825`, `mesh-depth9-diagnostics-…161430-897416` (empty), `…163045-761753` (empty), `mesh-depth9-diagnostics-fast-…163400-837843`, `mesh-optimization-…164231-398766`, `mesh-topology-repair-…165345-601015`, `mesh-component-repair-…165606-393971`, `mesh-selection-…170653-030185`, `mesh-audit-…170839-336986` |

Configuration files used: `config.json`, `configs/level9_selector_v1.json`, `level13_normalization_v1.json`, `level14_dense_v1.json`, `level16_mesh_optimization_v1.json`. All run directories are Git-ignored (`/runs/`, `/data/`); results cannot be re-verified from a fresh clone.

## 8. Unavailable measurements

| Item | Status |
|---|---|
| Ground truth (camera poses, scale, scan, masks, correspondences) | none |
| Absolute geometric accuracy, metric scale, surface completeness | NOT_ESTABLISHED at all levels |
| Dense / mesh for SIFT and learned branches; baseline mesh comparison | not performed |
| Self-intersection result for depth-9 candidates | NOT_EVALUATED (depth 8: true) |
| Saved renders/screenshots of sparse, dense, cleaned cloud, meshes | none |
| Per-method aggregate metrics for GrabCut/SAM pilots | not extracted here |
| L1–L3, L8–L10, L12–L13 execution times; CPU utilization; end-to-end time | n/a |
| Selector sensitivity/ablation; repeat runs for SfM, PatchMatch, Poisson | none |
| Level 0 raw outputs and logs | none |
| Level 17 | not implemented |
| UV texture mapping | not implemented |

## 9. Conflicts and caveats

| # | Item | Treatment |
|---|---|---|
| 1 | L16 total-area retention: `STATUS.md` quotes 99.4695 % (supported-area, from raw); total area retention of M6A is 87.656 % [C]; selection record says constraint FAIL | Both shown; neither replaced |
| 2 | L14 config says 8 source views; executed run used 12 | Executed values reported |
| 3 | `STATUS.md` §11/docs say SAM point refinement has no run result; run `segmentation-sam-points-…142248-854950` exists | Reported as executed, EXPERIMENTAL |
| 4 | L7 pilot runner hash (`e1fffb20…`) differs from full runner hash (`cc602a57…`) | Pilot sweep treated as experimental |
| 5 | L7 "median residual": pooled unique-inlier median (0.2214 / 0.7654 px) vs median-of-pair-medians in `geometry-full/summary.json` (0.00145 / 0.7758 px) | Pooled value used; do not mix |
| 6 | L14 peak VRAM: 329 MiB (docs, sampled total memory used) vs L5/L6 peak allocated 1,553 / 532 MiB (PyTorch) | Different measurement methods |
| 7 | Hybrid common-image error (1.572 px) is lower than learned (1.644 px) but SIFT (0.675 px) is far lower on the same 20 images | Reported as recorded; no inference drawn |
| 8 | Three identical L14 `dense-cloud-audit-…` directories; the doc cites `…135135-400019` | Pinned doc value used |
| 9 | `STATUS.md` header ("Next: Level 7", "last updated 18 December") stale | Checkpoint sections used |
| 10 | Level 0 numbers have no surviving raw outputs | Tagged [D] |
| 11 | `defense/00_PROJECT_OVERVIEW.md` is absent from the repo | Not used |
| 12 | The brief given for this document ended mid-sentence ("Mark unavailable"); unavailable items are marked in §5 and §8 | — |
