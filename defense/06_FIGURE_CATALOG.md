# 06 — Figure Catalog (Buddha-S01, Levels 0–16)

Purpose: a catalog of existing and missing visual evidence for the report, research documentation and defense. Nothing was generated, copied, moved or modified; no viewer, script or experiment was run. Figures were located with read-only file listings and **20 representative images were opened and looked at** during this task (listed in §7.2). All other files are identified by path/name/count only.

Sources: `defense/PROJECT_AUDIT.md`, `03_EXPERIMENT_RESULTS.md`, `04_RESEARCH_FINDINGS.md`, `05_LIMITATIONS.md`, `STATUS.md`, run manifests and directory listings.

## 0. Conventions

| Status tag | Meaning |
|---|---|
| **INSPECTED** | I opened and viewed the image in this task; the "what it shows" note comes from that viewing |
| **EXISTS** | File/directory confirmed to exist by listing; content **not viewed**; no description given |
| **GEOMETRY ONLY** | A PLY/binary geometry artifact exists, but it is **not** a figure or render |
| **MISSING** | No image exists; a source artifact may exist from which one could be produced later |

Priority: **P0** essential for the defense, **P1** strongly recommended, **P2** supporting/appendix. Use: **R** report, **P** presentation, **V** viva (backup slide), **A** appendix.

Important points up front:
- **No image of any mesh, dense cloud render, or sparse-model render exists.** All `runs/mesh-*` directories contain zero images (listing: 0 PNG/JPG). The three `scripts/view_level16_*.py` viewers are interactive and save nothing. The only 3D-looking evidence is Level 12 matplotlib camera/point plots and Level 15 matplotlib orthographic scatter projections.
- A PLY file is a geometry artifact, not a screenshot.
- File existence and visual inspection are kept separate throughout; "visual quality established" is never inferred from filenames, counts or numeric metrics.
- Images found: about 1,494 image files under `runs/` and 197 under `data/` (counted by extension; includes duplicated workspace images and pilot sets). Most are repetitive per-image artifacts, grouped below.

## 1. Visual evidence inventory by level

| Level | Available visual evidence (path pattern) | Count / form | Inspected? | Notes |
|---|---|---|---|---|
| **L0** | **None.** No synthetic-experiment images or logs survive. `reference/Aakriti-Level-0/sample-results/masked/masks/*.png` (6 masks) belong to an earlier template, not the Level 0 runs | 0 (+6 unrelated) | no | Level 0 numbers exist only as text in `STATUS.md` §9 |
| **L1** | Original photographs `data/raw/Buddha/{Bottom,Mid,Top}` (35/33/28 JPEG); working PNGs `data/processed/preprocessing-20261218-100156-108340/Buddha/{bottom,mid,top}`; ring contact sheets `data/reports/visual-20261218-090851-093212/buddha_{bottom,mid,top}.jpg`; dHash review sheet `data/reports/similarity-20261218-105757-771932/review.jpg`; zips `quality_reports.zip`, `similarity_reports.zip`, `sharpness-review-20261218-104540-303.zip` (contents not listed) | 96 + 96 photos; 3 contact sheets; 1 review sheet | `buddha_mid.jpg` inspected only | **No image-quality plot exists as an image**; quality data are CSV/JSON (`quality-20261218-103946-358191/image_quality.csv`, `quality_summary.json`) |
| **L2** | Pilot comparison sheets (`runs/segmentation-rembg-u2net-20261218-144255-359788/rembg_comparison_{bottom,mid,top}.jpg`, GrabCut `review_*.jpg` ×2 runs, SAM `comparison_*.jpg`, SAM+points `refinement_*.jpg`); pilot masks/overlays (12 each per run); **full run** `runs/masking-full-u2net-20261218-145549-645721/`: 96 masks, 96 score maps, 96 overlays, `review/overview_{bottom,mid,top}.jpg`, `review/{bottom,mid,top}_{01..03}.jpg` | many | `rembg_comparison_mid.jpg`, `review/overview_mid.jpg` inspected | Red overlay on red-toned original backdrop noted in docs as hard to read |
| **L3** | `runs/candidate-graph-20261218-162638-872551/{candidate_graph,adjacency_matrix,degree_distribution}.png` | 3 | `candidate_graph.png` inspected | No similarity-score visualization beyond these |
| **L4** | `runs/sift-features-20261218-170559-065929/overlays/*.jpg` | 96 | `MID-017.jpg` inspected | Preview-size overlays with cyan mask outline |
| **L5** | `runs/superpoint-features-20261218-173738-896445/overlays/*.jpg` (96); pilot `runs/superpoint-pilot-20261218-173521-788846/overlays/{BOTTOM-018,MID-017,TOP-015}.jpg` | 96 + 3 | `MID-017.jpg` inspected | Full-resolution overlay |
| **L6** | **Pilot only** (12 pairs): `runs/matching-pilot-20261218-181425-267561/{sift,lightglue}/<pair_id>.jpg`; **no overlays for the full 934-pair run** | 12 + 12 | pair `ade17d46…` (MID-014/MID-013) inspected for both branches | File names are pair-ID hashes; map to labels through `match_manifest.csv` |
| **L7** | **Pilot only** (13 pairs × 8 configs × 2 branches): `runs/geometry-pilot-20261218-185645-073572/{sift,lightglue}/{FM_RANSAC,USAC_MAGSAC}-{1,1.5,2,3}/<pair_id>.jpg`; none for the full run | 208 | SIFT `USAC_MAGSAC-2/ade17d46….jpg` inspected | Green = inlier, red = outlier (observed) |
| **L8** | **None.** Tables only (`pair-quality-full-…/branch_features.csv`, `paired_features.csv`) | 0 | — | Distribution tables in `selector-analysis-…/*.csv`; no plots |
| **L9** | **None.** Tables only (`selector-full-…/decisions.csv`, `graph_metrics.csv`, `ring_strategy_counts.json`, `graph_sensitivity.csv`) | 0 | — | The selector's central results have no figure |
| **L10** | **None** (SQLite databases + `import_plan.json` + audit JSON) | 0 | — | Verification evidence is textual/numeric |
| **L11** | **None from L11 itself.** Sparse models are COLMAP `.bin`; no renders | 0 | — | Camera/point plots come from L12 |
| **L12** | `runs/sparse-quality-camera-20261219-102144-840472/{camera_parameter_comparison.png, sift|learned|hybrid/camera_geometry.png}`; `…geometry-…/{geometry_comparison.png, sift|learned|hybrid/sparse_geometry_flags.png}`; `…reprojection-…/{error_histograms.png, per_image_errors.png}` | 10 | `hybrid/camera_geometry.png`, `sift/camera_geometry.png`, `hybrid/sparse_geometry_flags.png`, `error_histograms.png` inspected | Plotted in the COLMAP model frame (before L13 normalization) |
| **L13** | `runs/coordinate-alignment-plots-20261219-111358-051300/{camera_alignment_comparison,normalization_invariance}.png` (identical duplicate in `…111157-731117`) | 2 (+2 duplicates) | `camera_alignment_comparison.png` inspected | `sparse_normalized.ply` ×3 and `sparse_aligned.ply` ×2 exist but are geometry only |
| **L14** | `runs/dense-pilot-hybrid-20261219-123046-081548/pilot_contact_sheet.png` + 12 `previews/NN_comparison.png`; **full** `runs/dense-full-hybrid-20261219-131121-033119/dense-full-quality-20261219-134158-817360/previews/NN_comparison.png` (96, each = undistorted image, photometric depth, geometric depth, geometric normals); 8 `…/dense-workspace-hybrid-…/workspace-audit-…/mask_review/mask_review_01..08.png`; `fused.ply` (GEOMETRY ONLY) | 96 + 12 + 1 + 8 | `01_comparison.png` (full), `pilot_contact_sheet.png` inspected | **No render of the fused cloud** |
| **L15** | `runs/point-cloud-diagnostics-20261219-141840-843831/{spatial_diagnostics,distance_distributions}.png`; `…outliers-…/{outlier_comparison_full,outlier_comparison_detail}.png`; `…clustering-…/cluster_comparison.png`; `…normals-…/normal_comparison.png` | 6 | `spatial_diagnostics`, `outlier_comparison_full`, `cluster_comparison`, `normal_comparison` inspected | **These are the project's only point-cloud figures**: matplotlib orthographic scatter projections (X–Y, X–Z, Y–Z), not renders |
| **L16** | **None.** Meshes exist only as PLY: `mesh-poisson-pilot-…/raw_mesh.ply` (depth 8), `mesh-poisson-depth9-…/raw_mesh.ply` (M0), `mesh-optimization-…/candidates/M1..M4_*.ply`, `mesh-topology-repair-…/M5_exact_repair.ply`, `mesh-component-repair-…/M6A_edge_repair.ply`, `M6B_dominant_component.ply` | 0 images | — | GEOMETRY ONLY. "Visual CONDITIONAL_PASS" is a text record in `docs/LEVEL_16_RUN.md` |

## 2. Figure catalog

IDs are catalog IDs (F-xx); "Run ID" gives the run directory name; paths are relative to the project root. Priorities reflect usefulness for the defense.

### 2.1 Existing figures

| ID | Level | Title | Path | Run ID | Purpose | Finding / claim supported | Status | Use | Pri. |
|---|---|---|---|---|---|---|---|---|---|
| F-01 | L1 | Buddha mid-ring contact sheet (33 photographs) | `data/reports/visual-20261218-090851-093212/buddha_mid.jpg` (siblings `buddha_bottom.jpg`, `buddha_top.jpg`) | visual-20261218-090851-093212 | Show the dataset and capture conditions | Gold-coloured statue photographed all around on a dark-green backdrop with a light cloth surface; viewpoint and framing change from frame to frame; header states "33 photographs, filename order, visual inspection only" | **INSPECTED** (mid); bottom/top EXISTS | R, P | P0 |
| F-02 | L2 | Original vs GrabCut vs box-only SAM vs Rembg (mid ring, 4 views) | `runs/segmentation-rembg-u2net-20261218-144255-359788/rembg_comparison_mid.jpg` (also `_bottom`, `_top`) | segmentation-rembg-u2net-20261218-144255-359788 | Justify qualitative model choice | In the displayed views GrabCut leaves a dark backdrop patch unexcluded beside the head; box-only SAM looks unreliable on MID-018 and MID-022 (backdrop not excluded); Rembg excludes the backdrop in all four. Qualitative only; no ground-truth masks | **INSPECTED** (mid); bottom/top EXISTS | R, P | P0 |
| F-03 | L2 | Full 96-mask review: overview, mid ring | `runs/masking-full-u2net-20261218-145549-645721/review/overview_mid.jpg` (also `overview_bottom`, `overview_top`) | masking-full-u2net-20261218-145549-645721 | Show the whole ring of masks and the review flags | Red marks excluded pixels; each tile labelled with foreground % and component count; "!" marks review flags (not rejection). Statue shape is retained in the tiles at this scale; subtle leakage not judged here | **INSPECTED** (mid) | R, V | P1 |
| F-04 | L3 | Candidate graph, 96 images / 934 pairs | `runs/candidate-graph-20261218-162638-872551/candidate_graph.png` (also `adjacency_matrix.png`, `degree_distribution.png`) | candidate-graph-20261218-162638-872551 | Show pair-reduction structure and cross-ring links | Three rows (TOP/MID/BOTTOM) of nodes in filename order with dense cross-ring edges; footer states the layout is filename order, not camera poses. Individual edges are not legible | **INSPECTED** (graph); others EXISTS | R, P | P1 |
| F-05 | L4–L5 | SIFT vs SuperPoint keypoints, same image MID-017 | `runs/sift-features-20261218-170559-065929/overlays/MID-017.jpg`; `runs/superpoint-features-20261218-173738-896445/overlays/MID-017.jpg` | sift-features-…; superpoint-features-… | Compare spatial feature distribution | SIFT keypoints (green) appear concentrated on the head curls and high-contrast edges; SuperPoint keypoints appear spread more evenly over the body and pedestal, including smooth areas. Both are inside the mask. Overlays differ in size (SIFT preview vs SuperPoint full-resolution) and in apparent colour rendering of the backdrop | **INSPECTED** | R, P | P0 |
| F-06 | L6 | Classical vs learned matches, pair MID-014 / MID-013 | `runs/matching-pilot-20261218-181425-267561/sift/ade17d46fa91afb526c7f9cbcb53615553d9e1cb807914b12b3b1ec33d9c2db9.jpg` and `…/lightglue/ade17d46….jpg` | matching-pilot-20261218-181425-267561 | Visual contrast of raw correspondences | SIFT lines are fewer and a handful visibly cross at steep angles; LightGlue lines are denser, spread over head, body and base, and look near-parallel. Pilot pair only (full run has no overlays); raw matches before RANSAC | **INSPECTED** | R, P | P0 |
| F-07 | L7 | RANSAC inliers (green) and outliers (red), SIFT, USAC_MAGSAC 2 px | `runs/geometry-pilot-20261218-185645-073572/sift/USAC_MAGSAC-2/ade17d46….jpg` (LightGlue counterpart: `…/lightglue/USAC_MAGSAC-2/ade17d46….jpg`) | geometry-pilot-20261218-185645-073572 | Show what geometric verification removes | The same pair as F-06: the crossing/steep lines are coloured red; parallel-looking lines are green. Pilot configuration (not the full run's output) | **INSPECTED** (SIFT); LightGlue EXISTS | R, P | P0 |
| F-08 | L12 | Hybrid camera geometry (96 cameras, sampled sparse points) | `runs/sparse-quality-camera-20261219-102144-840472/hybrid/camera_geometry.png` (also `learned/…`) | sparse-quality-camera-20261219-102144-840472 | Show camera distribution around the object | 96 cameras by ring (bottom/mid/top colours) with viewing-direction arrows around a central point blob. **Plotted in the COLMAP model frame before normalization**: axes are "relative", and the ring order along Z is not physically vertical (bottom-ring cameras plot higher than top-ring ones) | **INSPECTED** (hybrid) | R, P | P0 |
| F-09 | L12 | SIFT camera geometry (20 cameras) | `runs/sparse-quality-camera-20261219-102144-840472/sift/camera_geometry.png` | same | Show the incomplete SIFT reconstruction | Only mid (blue) and top (green) cameras appear — no bottom ring — and the sparse points form a thin elongated strip rather than a compact blob | **INSPECTED** | R, P | P0 |
| F-10 | L12 | Reprojection-error distributions (SIFT/learned/hybrid) | `runs/sparse-quality-reprojection-20261219-101758-875929/error_histograms.png` (also `per_image_errors.png`) | sparse-quality-reprojection-20261219-101758-875929 | Compare internal consistency | SIFT peaks near 0.2–0.3 px; learned and hybrid are broad, centred near 1 px with a longer tail, and nearly overlap each other; legend lists fractions above range (0.04 / 1.04 / 0.98 %) | **INSPECTED** | R, P | P0 |
| F-11 | L12 | Hybrid sparse-geometry diagnostic flags | `runs/sparse-quality-geometry-20261219-102426-574539/hybrid/sparse_geometry_flags.png` (also `learned/`, `sift/`, `geometry_comparison.png`) | sparse-quality-geometry-20261219-102426-574539 | Where diagnostic flags fall | 3D scatter of the hybrid sparse cloud in the COLMAP frame (tilted), flagged points in red concentrated in some regions, including a dense red cluster at one end. No object geometry is evident beyond blob lobes; orientation arbitrary | **INSPECTED** | A | P2 |
| F-12 | L13 | Camera-alignment comparison (before/after, learned and SIFT) | `runs/coordinate-alignment-plots-20261219-111358-051300/camera_alignment_comparison.png` (duplicate in `…111157-731117`) | coordinate-alignment-plots-20261219-111358-051300 | Show alignment residuals | Left: camera-centre RMSE before vs after on a log axis (learned and SIFT drop by roughly an order of magnitude); right: relative residual (%), learned near 1 %, SIFT about 16 %. Relative units | **INSPECTED** | R, A | P2 |
| F-13 | L14 | Per-image depth/normal preview, reference BOTTOM image `1784383808041.png` | `runs/dense-full-hybrid-20261219-131121-033119/dense-full-quality-20261219-134158-817360/previews/01_comparison.png` (96 siblings `NN_comparison.png`) | dense-full-hybrid-20261219-131121-033119 | Show what PatchMatch produced | Four panels: undistorted image, photometric depth (100 %, noisy across background), geometric depth (31.9 %, concentrated on the statue with some scattered fragments), geometric normals. Illustrates why geometric filtering is applied; one image only | **INSPECTED** (1 of 96) | R, P | P0 |
| F-14 | L14 | Pilot reference views contact sheet | `runs/dense-pilot-hybrid-20261219-123046-081548/pilot_contact_sheet.png` | dense-pilot-hybrid-20261219-123046-081548 | Show which views were chosen | 12 selected references with source-view counts (7–8); most tiles show the statue's rear/back-side views, consistent with the docs' statement | **INSPECTED** | A, V | P2 |
| F-15 | L15 | Raw dense cloud diagnostics (RGB and local spacing, 3 projections) | `runs/point-cloud-diagnostics-20261219-141840-843831/spatial_diagnostics.png` (also `distance_distributions.png`) | point-cloud-diagnostics-20261219-141840-843831 | Show the raw cloud, its extent and noise | Orthographic scatter views of a recognizable seated statue with sparse stray points far outside the body and low-density speckle around the base; lower row colours the local spacing. Matplotlib scatter, not a render | **INSPECTED** (spatial); distance plot EXISTS | R, P | P0 |
| F-16 | L15 | SOR vs radius removal (red = removed) | `runs/point-cloud-outliers-20261219-142217-111185/outlier_comparison_full.png` (also `outlier_comparison_detail.png`) | point-cloud-outliers-20261219-142217-111185 | Compare cleaning candidates | SOR removals (red) lie mostly outside the body — base surroundings and stray points above the head; the radius filter additionally colours many points on and inside the body silhouette and pedestal | **INSPECTED** (full); detail EXISTS | R, P | P0 |
| F-17 | L15 | Clustering removal overlay and cleaned candidate | `runs/point-cloud-clustering-20261219-142538-239731/cluster_comparison.png` | point-cloud-clustering-20261219-142538-239731 | Show component removal | Top row: small red clusters around the base and far from the body; bottom row: cleaned cloud without them. Visible changes are small | **INSPECTED** | R, A | P1 |
| F-18 | L15 | Normal-direction colouring, full vs voxel | `runs/point-cloud-normals-20261219-143948-701968/normal_comparison.png` | point-cloud-normals-20261219-143948-701968 | Show normal preparation and full-vs-voxel candidates | Two rows (full resolution, voxel downsample) of normal-direction colours; they look alike at this scale; large-scale colour gradients follow the surface. Does not show whether orientation is outward | **INSPECTED** | A | P2 |
| F-19 | L2 | Full-run flag examples (other ring sheets / per-ring 01–03) | `runs/masking-full-u2net-20261218-145549-645721/review/{bottom,mid,top}_{01,02,03}.jpg`, `overview_bottom.jpg`, `overview_top.jpg` | masking-full-… | Additional mask-review evidence | — | EXISTS | A | P2 |
| F-20 | L3 | Adjacency matrix, degree distribution | `runs/candidate-graph-20261218-162638-872551/{adjacency_matrix,degree_distribution}.png` | same | Graph statistics | — | EXISTS | A | P2 |
| F-21 | L1 | dHash review sheet | `data/reports/similarity-20261218-105757-771932/review.jpg` | similarity-20261218-105757-771932 | Near-duplicate pairs reviewed | — | EXISTS | A | P2 |
| F-22 | L12 | Camera parameter / geometry comparison plots | `runs/sparse-quality-camera-…/camera_parameter_comparison.png`; `…geometry-…/geometry_comparison.png`; `…reprojection-…/per_image_errors.png`; `learned|sift/sparse_geometry_flags.png` | sparse-quality-*-… | Quantitative comparison | — | EXISTS | A | P2 |
| F-23 | L13 | Normalization invariance plot | `runs/coordinate-alignment-plots-…111358-051300/normalization_invariance.png` | same | Show that normalization preserves projections | — | EXISTS | A | P2 |
| F-24 | L5 | SuperPoint pilot overlays (BOTTOM-018, MID-017, TOP-015) | `runs/superpoint-pilot-20261218-173521-788846/overlays/` | superpoint-pilot-… | Pilot check | — | EXISTS | A | P2 |
| F-25 | L14 | Mask review of undistorted masks (8 sheets) | `runs/dense-workspace-hybrid-20261219-122318-415928/workspace-audit-20261219-122647-754526/mask_review/mask_review_01..08.png` | dense-workspace-hybrid-… | Mask alignment check at dense stage | — | EXISTS | A | P2 |
| F-26 | L2 | SAM / SAM+points / GrabCut pilot sheets | `runs/segmentation-sam-20261218-141035-179166/comparison_*.jpg`; `runs/segmentation-sam-points-20261218-142248-854950/refinement_*.jpg`; `runs/segmentation-grabcut-…{130919-589317,133834-010358}/review_*.jpg` | respective runs | Alternative pilots | — | EXISTS | A | P2 |

### 2.2 Repetitive artifacts (grouped, not enumerated)

| Group | Path pattern | Count | Recommended representative(s) | Basis |
|---|---|---|---|---|
| Per-image SIFT overlays | `runs/sift-features-…/overlays/*.jpg` | 96 | MID-017 (inspected) | Only inspected example; other views not judged |
| Per-image SuperPoint overlays | `runs/superpoint-features-…/overlays/*.jpg` | 96 | MID-017 (inspected) | same |
| Pilot match overlays | `runs/matching-pilot-…/{sift,lightglue}/*.jpg` | 24 | pair `ade17d46…` (inspected) | Pair-ID hashes; label lookup via `match_manifest.csv` |
| Pilot RANSAC overlays | `runs/geometry-pilot-…/*/*/*.jpg` | 208 | `USAC_MAGSAC-2/ade17d46…` | Threshold-sweep folders: FM_RANSAC/USAC_MAGSAC × 1/1.5/2/3 px |
| Full masks / scores / overlays | `runs/masking-full-…/{masks,scores,overlays}` | 96 each | `review/overview_*.jpg` instead | Overview sheets summarize |
| Dense per-image previews | `…/dense-full-quality-…/previews/NN_comparison.png` | 96 | `01_comparison.png` (inspected) | Other 95 not viewed |
| Working/raw photographs | `data/raw/…`, `data/processed/…`, duplicated under `runs/dense-*/workspace/images` | 96 each (+ duplicates) | contact sheets | Do not enumerate |

## 3. Important comparative figures

| Comparison needed | Existing figure(s) | Status | Gap |
|---|---|---|---|
| Original image vs segmentation mask | F-02 (rembg_comparison_mid: original, GrabCut, SAM, Rembg); F-03 (overview with red exclusion) | **Available, inspected** | A single-image original-vs-binary-mask pair (white/black) exists as files (`masks/…`) but was not viewed |
| SIFT vs SuperPoint features | F-05 (MID-017, both) | **Available, inspected** | Single view only; overlays differ in size; no side-by-side composite exists |
| Classical vs learned matches | F-06 | **Available, inspected** | Pilot pair only; no full-run overlays |
| Raw vs RANSAC-verified correspondences | F-06 (raw) + F-07 (inliers/outliers) | **Available (SIFT inspected)**; LightGlue verified overlay EXISTS (not viewed) | Raw and verified overlays come from different pilot runs; no learned inlier overlay inspected |
| Classical vs learned vs hybrid sparse reconstruction | F-08, F-09 (camera plots), F-10 (error histograms), F-11 | **Partial** | **No sparse-model render for any branch; no learned-vs-hybrid side-by-side** |
| Selector decisions / graph connectivity | None | **MISSING** | `decisions.csv`, `graph_metrics.csv` exist; no figure |
| Raw vs cleaned dense point cloud | F-15 (raw), F-16/F-17 (removals and cleaned candidate) | **Partial, inspected** | Orthographic scatter only; no coloured multi-view render of `fused.ply` vs `full_resolution.ply` |
| Different mesh candidates (depth 8/9, M0–M6B) | None | **MISSING (GEOMETRY ONLY)** | All meshes exist as PLY |
| Mesh before and after repair | None | **MISSING** | M4/M5/M6A PLYs exist |
| Primary vs demonstration mesh | None | **MISSING** | M6A/M6B PLYs exist |
| Final reconstruction from multiple viewpoints | None | **MISSING** | M6A PLY exists |
| Original photographs beside reconstruction | None | **MISSING** | Photos and PLY exist |

## 4. Missing visual evidence (to capture or generate later; **not created here**)

| ID | Missing figure | Existing source artifact(s) | Intended visualization | Evidence it would provide | Pri. |
|---|---|---|---|---|---|
| M-01 | Sparse reconstruction renders, SIFT / learned / hybrid, same viewpoint | `runs/coordinate-normalization-20261219-110102-313471/{sift,learned,hybrid}/sparse_normalized.ply` (GEOMETRY ONLY, normalized frame) | Coloured point renders side by side, with camera frusta by ring | Whether the 20/96 SIFT model is visibly partial; hybrid vs learned visual similarity (currently a user-reported statement) | **P0** |
| M-02 | Camera trajectories in the normalized frame | `…/hybrid/sparse/0` (COLMAP bin) or `sparse_normalized.ply` | Cameras per ring around the object in canonical orientation | Confirms ring structure, replaces F-08's arbitrary-frame view | P1 |
| M-03 | Raw dense cloud render, multi-view | `runs/dense-full-hybrid-20261219-131121-033119/fusion-geometric-20261219-134800-676818/fused.ply` | Coloured renders: front/rear/side/top | Documents the background contamination, isolated points and density unevenness currently described only in text | **P0** |
| M-04 | Cleaned point cloud render, same viewpoints as M-03 | `runs/point-cloud-normals-20261219-143948-701968/full_resolution.ply` | Same camera views, raw vs cleaned | Visual effect of L15 cleaning | **P0** |
| M-05 | Mesh candidate comparison grid | `mesh-poisson-pilot-…/raw_mesh.ply` (d8), `mesh-poisson-depth9-…/raw_mesh.ply` (M0), `mesh-optimization-…/candidates/M1..M4_*.ply`, `mesh-topology-repair-…/M5_exact_repair.ply`, M6A, M6B | Same view, same lighting, labelled grid | The only visual evidence for density-trimming effects, hole creation and fragmentation | **P0** |
| M-06 | M0 vs M6A with unsupported surface highlighted | `mesh-poisson-depth9-…/raw_mesh.ply`, `M6A_edge_repair.ply` (+ `…_mapping.npz`) | Overlay of removed vs retained surface | Visual evidence for the L16 exception (and its limits) | P1 |
| M-07 | Final primary (M6A) multi-view renders: front, rear, left, right, top, underside | `runs/mesh-component-repair-20261219-165606-393971/M6A_edge_repair.ply` | Six standard views | Replaces the text-only "visual CONDITIONAL_PASS"; documents the incomplete underside | **P0** |
| M-08 | M6B demonstration renders | `…/M6B_dominant_component.ply` | Same views as M-07 | Cleaner silhouette vs M6A's detached fragments | P1 |
| M-09 | Close-ups of defects/improvements | M6A, M5, M0 PLYs | Ears, base/pedestal, face, boundary-edge regions; non-manifold-vertex locations | Documents "facial features rough", "detached fragments near ears and base", pedestal contamination | **P0** |
| M-10 | Original photograph beside reconstruction from the matching viewpoint | `data/processed/…` PNG + M6A render | Side-by-side | Qualitative fidelity check (not a metric) | **P0** |
| M-11 | Selector decision visualization | `selector-full-…/decisions.csv`, `ring_strategy_counts.json`, `graph_metrics.csv` | Candidate graph coloured by strategy (SIFT/LEARNED/REJECT); reject share per ring pair | Central contribution currently has no figure; would show rejects concentrated in bottom-involving pairs and the 29 SIFT selections | **P0** |
| M-12 | Learned vs hybrid graph comparison | same | Figure or table showing identical connectivity | Makes the "identical graphs" finding visible | P1 |
| M-13 | Level 1 image-quality plots | `data/reports/quality-20261218-103946-358191/image_quality.csv` | Laplacian variance / intensity / contrast by ring | Dataset-quality figure (currently only CSV/zips) | P1 |
| M-14 | Level 0 synthetic verification figures | none surviving | — | Cannot be produced without re-running (outside freeze); mention as text only | P2 |
| M-15 | Full-run correspondence examples (learned inliers) | match archives (`*.npz`) | Overlay for a representative cross-ring pair, e.g. a rejected bottom–top pair | Visual for rejection reasons | P2 |
| M-16 | Dense cloud vs sparse cloud / coverage map | `fused.ply`, `sparse_normalized.ply` | Same view, density comparison | Dense-stage contribution | P2 |

## 5. Recommended defense figure shortlist (20)

Twelve figures already exist (inspected); eight must be captured later.

| # | Theme | Figure | Source / ID | Availability |
|---|---|---|---|---|
| S1 | Dataset and capture | Mid-ring contact sheet (+ bottom/top if time) | F-01 | **Available** |
| S2 | Segmentation | Original vs GrabCut vs SAM vs Rembg | F-02 | **Available** |
| S3 | Segmentation | Full-run mask overview with review flags | F-03 | **Available** |
| S4 | Pairing | Candidate graph (934 pairs) | F-04 | **Available** |
| S5 | Feature extraction | SIFT vs SuperPoint keypoints, same image | F-05 | **Available** |
| S6 | Matching | SIFT vs LightGlue matches, same pair | F-06 | **Available** |
| S7 | Geometric verification | Inliers/outliers after RANSAC | F-07 | **Available** |
| S8 | Hybrid selection | Selector decisions on the candidate graph, coloured by strategy; reject rate by ring pair | M-11 | **Needs capture** |
| S9 | Sparse reconstruction | SIFT / learned / hybrid sparse renders side by side | M-01 | **Needs capture** |
| S10 | Sparse reconstruction | Camera geometry hybrid vs SIFT | F-08, F-09 | **Available** |
| S11 | Sparse reconstruction | Reprojection-error distributions | F-10 | **Available** |
| S12 | Dense reconstruction | Per-image photometric vs geometric depth and normals | F-13 | **Available** |
| S13 | Dense reconstruction | Raw dense cloud multi-view render | M-03 | **Needs capture** |
| S14 | Point-cloud processing | Raw diagnostics / SOR vs radius removal | F-15, F-16 | **Available** |
| S15 | Point-cloud processing | Raw vs cleaned render | M-04 | **Needs capture** |
| S16 | Mesh generation | Candidate comparison grid (M0, M2/M3, M4, M6A, M6B) | M-05 | **Needs capture** |
| S17 | Mesh optimization | M0 vs M6A with unsupported surface highlighted; defect close-ups | M-06, M-09 | **Needs capture** |
| S18 | Final outcome | M6A in six views | M-07 | **Needs capture** |
| S19 | Final outcome | M6A vs M6B | M-08 | **Needs capture** |
| S20 | Final outcome | Original photograph beside reconstruction | M-10 | **Needs capture** |

Backup/viva slides: F-17 (clustering), F-18 (normals), F-12 (alignment), F-14 (pilot views), F-03 other rings.

## 6. Caption guidance for the shortlist

Captions state what is shown, not improvements or accuracy.

| # | Suggested caption |
|---|---|
| S1 | "Mid-ring photographs of the Buddha statue in filename order (33 of 96 images). The statue is photographed against a dark backdrop with changing viewpoint and framing; EXIF camera data are unavailable." |
| S2 | "Foreground masks for four mid-ring views from GrabCut, box-prompted SAM and U²-Net (Rembg); red marks excluded pixels. The comparison is qualitative; no ground-truth masks were available." |
| S3 | "Full-run U²-Net masks for the mid ring (red = excluded). Labels give foreground percentage and component count; '!' marks review flags, not rejections. Individual mask approval is pending." |
| S4 | "Candidate image-pair graph (934 of 4,560 possible pairs) drawn in filename order by ring; the layout does not represent camera poses." |
| S5 | "SIFT and SuperPoint keypoints retained inside the foreground mask for view MID-017. Overlays differ in resolution; keypoint counts are capped at 4,096 per image." |
| S6 | "Raw correspondences for pair MID-014/MID-013 from the classical (ratio-test) and learned (LightGlue) matchers, before geometric verification. Pilot pair; not representative of all pairs." |
| S7 | "Inliers (green) and outliers (red) of USAC_MAGSAC fundamental-matrix estimation (2 px) for the pair in S6 (pilot run). Geometric consistency does not guarantee correct correspondences." |
| S8 | "Selector decisions per candidate pair (SIFT 29, LEARNED 750, REJECT 155). The accepted learned and hybrid graphs have identical connectivity." *(to be captured)* |
| S9 | "Sparse reconstructions from the classical, learned and hybrid branches, same viewpoint, normalized frame. The classical model registers 20 of 96 images." *(to be captured)* |
| S10 | "Camera positions and viewing directions by ring for the hybrid (96 cameras) and SIFT (20 cameras) models in the COLMAP model frame before normalization; axes are relative and not physically vertical." |
| S11 | "Reprojection-error distributions of the three sparse models. Errors measure internal consistency and are not independent accuracy; the SIFT model covers fewer images." |
| S12 | "Depth and normal maps for one reference image: photometric depth, geometric-consistency-filtered depth (31.9 % valid) and normals. Single example of 96." |
| S13 | "Raw fused dense point cloud (636,440 points) from several viewpoints, showing residual background points. The cloud is geometry without ground truth." *(to be captured)* |
| S14 | "Raw point-cloud diagnostics and the points removed (red) by statistical outlier removal and radius filtering, in orthographic projections. The comparison shows removal locations, not correctness of removal." |
| S15 | "Raw and cleaned point clouds (636,440 and 633,059 points) from the same viewpoints." *(to be captured)* |
| S16 | "Poisson mesh candidates M0–M6B under identical rendering settings. Differences reflect trimming and repair operations; no ground-truth surface is available." *(to be captured)* |
| S17 | "Raw Poisson mesh (M0) and the selected mesh (M6A) with surface farther than the support threshold from the input cloud highlighted, with close-ups of remaining defects. 'Unsupported' is defined relative to the same point cloud used to build the mesh." *(to be captured)* |
| S18 | "Selected mesh M6A from front, rear, side, top and underside views. The mesh is not watertight or orientable, and the underside is incomplete." *(to be captured)* |
| S19 | "Primary (M6A) and demonstration (M6B, dominant component only) meshes. M6B has a cleaner silhouette at the cost of larger cloud-to-mesh error." *(to be captured)* |
| S20 | "A source photograph and the reconstruction rendered from a similar viewpoint, for qualitative comparison only." *(to be captured)* |

## 7. Visual evidence readiness

### 7.1 Summary

| Category | Count / status |
|---|---|
| Existing figure groups/catalogued figures | 26 catalog entries (F-01 … F-26) plus 7 repetitive groups |
| Files confirmed through actual viewing | 20 images (below) |
| Files identified but not viewed | all other images, including the other 95 dense previews, 94 SIFT and 95 SuperPoint overlays, 11 pilot match pairs, 207 pilot RANSAC overlays, SAM/GrabCut sheets, 8 dense mask reviews, remaining L12 and L13 plots, and the zip archives |
| Levels with no image evidence | L0, L8, L9, L10, L11, L16 |
| Levels with only tables for their key result | L8 (features), L9 (selector), L10 (database) |
| Missing figures catalogued | 16 (M-01 … M-16), 8 of them P0/shortlist items |
| Meshes with any image | 0 |

### 7.2 Images actually viewed

1. `data/reports/visual-20261218-090851-093212/buddha_mid.jpg`
2. `runs/masking-full-u2net-20261218-145549-645721/review/overview_mid.jpg`
3. `runs/segmentation-rembg-u2net-20261218-144255-359788/rembg_comparison_mid.jpg`
4. `runs/candidate-graph-20261218-162638-872551/candidate_graph.png`
5. `runs/sift-features-20261218-170559-065929/overlays/MID-017.jpg`
6. `runs/superpoint-features-20261218-173738-896445/overlays/MID-017.jpg`
7. `runs/matching-pilot-20261218-181425-267561/sift/ade17d46….jpg`
8. `runs/matching-pilot-20261218-181425-267561/lightglue/ade17d46….jpg`
9. `runs/geometry-pilot-20261218-185645-073572/sift/USAC_MAGSAC-2/ade17d46….jpg`
10. `runs/sparse-quality-camera-20261219-102144-840472/hybrid/camera_geometry.png`
11. `runs/sparse-quality-camera-20261219-102144-840472/sift/camera_geometry.png`
12. `runs/sparse-quality-reprojection-20261219-101758-875929/error_histograms.png`
13. `runs/sparse-quality-geometry-20261219-102426-574539/hybrid/sparse_geometry_flags.png`
14. `runs/coordinate-alignment-plots-20261219-111358-051300/camera_alignment_comparison.png`
15. `runs/dense-full-hybrid-20261219-131121-033119/dense-full-quality-20261219-134158-817360/previews/01_comparison.png`
16. `runs/dense-pilot-hybrid-20261219-123046-081548/pilot_contact_sheet.png`
17. `runs/point-cloud-diagnostics-20261219-141840-843831/spatial_diagnostics.png`
18. `runs/point-cloud-outliers-20261219-142217-111185/outlier_comparison_full.png`
19. `runs/point-cloud-clustering-20261219-142538-239731/cluster_comparison.png`
20. `runs/point-cloud-normals-20261219-143948-701968/normal_comparison.png`

Viewing was a single look at each image at the displayed scale; it was **not** a systematic quality review. For example, subtle mask leakage, track-level match errors, or small defects cannot be judged from these views.

### 7.3 Visual observations worth noting (from the inspected images)

- The Level 12 camera plots are in the COLMAP model frame, so ring order along Z looks inverted (bottom-ring cameras plot higher than top-ring ones); label them as pre-normalization or avoid reading "up/down".
- In the SIFT and SuperPoint overlays of MID-017 the backdrop looks near-black with a grey surface, whereas in the contact sheet and dense pilot sheet the backdrop is dark green with a white cloth. The reason (display/colour handling in overlays vs source photographs) was not investigated; do not use the overlays as evidence of photographic colour.
- The Level 15 "renders" are 2D orthographic scatter plots of subsamples ("RGB = retained sample"); they are good evidence of point distribution but not photographic-quality renders.
- The inspected L15 outlier figure agrees visually with the recorded finding that the radius filter removes many points the SOR filter retains; it does not show whether those points were noise.

### 7.4 Highest-priority capture requirements

1. Final mesh renders: M6A in six views, plus M6B (M-07, M-08).
2. Mesh candidate comparison grid and M0-vs-M6A unsupported-surface view (M-05, M-06).
3. Close-ups of defects (ears, base, face, boundary regions) (M-09).
4. Raw vs cleaned dense point-cloud renders (M-03, M-04).
5. Sparse reconstruction renders for the three branches in the normalized frame (M-01).
6. Selector decision figure and learned-vs-hybrid graph comparison (M-11, M-12).
7. Photograph-beside-reconstruction pair (M-10).

All sources already exist (PLY files and CSV/JSON); capturing requires opening geometry in a viewer or plotting existing tables, which is outside this task and subject to the development freeze (needs your decision).

### 7.5 Evidence limitations affecting the defense

| Limitation | Effect |
|---|---|
| No image of any mesh | The "visual CONDITIONAL_PASS" statements for L14–L16 cannot be shown or audited; the final product cannot be shown from existing figures |
| No renders of sparse or dense models | The sparse-branch comparison rests on plots and numbers; "learned visually similar to hybrid" is a user statement |
| Match and RANSAC overlays exist only for pilot pairs | Cannot illustrate typical full-run behavior or rejected pairs |
| Selector has no figure | Central contribution lacks a visual |
| L0 and L10 have no surviving visual evidence | Must be presented as text/tables |
| Many catalogued figures not viewed | Only 20 images checked; the others are listed by existence |
| Figures use pre-normalization or arbitrary frames (L12) and subsampled scatter (L15) | Must be captioned accordingly |
| Duplicate/orphan runs | `coordinate-alignment-plots-…111157-731117` duplicates `…111358-051300`; use either, cite one |

### 7.6 Inconsistencies noted

| # | Item |
|---|---|
| 1 | Docs describe SAM point refinement as "prepared only", but `runs/segmentation-sam-points-20261218-142248-854950` contains executed results and `refinement_*.jpg` sheets (F-26) |
| 2 | L16 docs report a "visual assessment" and "visual observations", but no image exists in any `runs/mesh-*` directory |
| 3 | `STATUS.md` text "Level 17 pending" — no L17 figures exist (none expected) |
| 4 | `defense/00_PROJECT_OVERVIEW.md` (named in earlier requests) is not present |
