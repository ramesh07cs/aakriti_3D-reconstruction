# Level 14 — Dense Multi-View Stereo Reconstruction (hybrid branch only)

Status: **EXECUTED — technical PASS; visual assessment CONDITIONAL PASS; dense reconstruction exists for the selected HYBRID branch ONLY.** No dense reconstruction of the SIFT or learned model was performed, so no dense baseline comparison exists. Physical scale, absolute accuracy and surface completeness are NOT_ESTABLISHED.
Object/session: Buddha-S01. Tool: COLMAP 4.2.1 (CUDA) command line, launched manually from PowerShell.
Evidence tags: **[R]** read from a run file/log/config in this task, **[D]** from `docs/`/`STATUS.md`, **[C]** calculated here (formula given), **[I]** interpretation, **[3P]** standard PatchMatch/COLMAP theory or behaviour (background; implemented inside COLMAP, not by the project), **[V]** direct visual inspection of a saved image in this task, **n/a** not recorded.
**Division of responsibility:** undistortion, PatchMatch stereo and stereo fusion are COLMAP's. Aakriti's contributions are the input selection and verification, the workspace audit, the pilot design (reference/source selection), the quality measurement scripts, resource logging and the integrity/provenance checks.

## 1. Objective and role in the pipeline
Turn the sparse hybrid model (43,459 points) into a **dense, coloured, oriented point cloud** by estimating a depth map and normal map for each of the 96 registered images and fusing them. The result `fused.ply` is the raw input of Level 15 (point cloud processing) and, through it, of the Level 16 meshes.

## 2. Problem being addressed
- A sparse model contains only points at matched feature locations; surfaces without distinctive features (smooth gold regions) are empty, so no surface can be built from it directly.
- Multi-view stereo (MVS) estimates a depth (and surface normal) for *every* pixel of every reference image using the known camera poses, producing a dense point set from which a surface can later be fitted.
- Constraints: a laptop with 6 GB VRAM and 16 GB RAM (free RAM 3.23 GiB at preflight), so image size and source views must be limited (resource-conscious pilot first).

## 3. Inputs and preceding dependencies
| Input | Detail |
|---|---|
| Primary sparse model | `runs/coordinate-normalization-20261219-110102-313471/hybrid/sparse/0` (normalised hybrid; 96 registered images, 43,459 points, 216,420 observations; Level 13) |
| Fallback / comparison models | original hybrid `runs/sfm-hybrid-primary-20261218-223734-7506173/sparse/0`; normalised learned `…/learned/sparse/0` (configured as comparison; **never densified**) |
| Images | `data/processed` (96 working PNGs) |
| Foreground masks | transformed to the undistorted grid for **review only**; **not applied** during fusion (original approval pending) |
| Tool / hardware | COLMAP 4.2.1 CUDA build (`Tools\COLMAP\COLMAP.bat`), RTX 4050 Laptop 6141 MiB; PyCOLMAP CPU wheel cannot run CUDA stereo |
| Preflight | `runs/dense-inputs-20261219-115503-496463` (SHA-256 `88fa8329…cc6b`): CUDA COLMAP, help texts of the three COLMAP tools, resource snapshot, image inventory |
| Configuration | `configs/level14_dense_v1.json` (SHA-256 `526c7dba…278b7a`) — see §7 for conflicts with executed commands |
Normalisation is **not** a mathematical prerequisite for COLMAP dense reconstruction (`LEVEL_14_HANDOFF.md`); the normalised model was used for the downstream convention (unit-diagonal frame, so later distances are in normalised units).

## 4. Algorithmic and mathematical foundations
### 4.1 Sparse versus dense reconstruction
| | Sparse (Levels 11–13) | Dense (Level 14) |
|---|---|---|
| Unknowns | camera poses/intrinsics, 3D points at matched features | per-pixel depth and normal for each reference image |
| Supervision | feature correspondences + bundle adjustment | photometric agreement across views given fixed poses |
| Output here | 43,459 points | 636,440 fused points (≈14.6× [C]) |
| Reliability | points are geometrically verified tracks | per-pixel estimates filtered by consistency; textureless/specular regions are weak |
Camera poses and intrinsics are **fixed inputs** to MVS: errors in the (provisional) intrinsics propagate into depth.

### 4.2 Image undistortion [3P]
COLMAP `image_undistorter` removes the SIMPLE_RADIAL distortion, re-renders each image under an ideal PINHOLE camera, and (with `--max_image_size 1024`) downsizes so the longer side is at most 1024 px; the sparse model is rewritten consistently. Standard stereo assumes pinhole geometry so that epipolar and homography relations hold.

### 4.3 PatchMatch stereo (Schönberger, Zheng, Frahm, Pollefeys, ECCV 2016, as implemented in COLMAP) [3P]
For each reference pixel \(\ell\) COLMAP keeps a **plane hypothesis** \(\theta_\ell=(d_\ell,n_\ell)\) (depth along the ray and unit normal in the reference camera frame). The plane induces, for source camera \(s\) with relative pose \((R_{rs},t_{rs})\) and intrinsics \(K_r,K_s\), the homography
\[
H_{rs}(\theta)=K_s\Big(R_{rs}-\tfrac{t_{rs}\,n^\top}{d_\perp}\Big)K_r^{-1},\qquad d_\perp=n^\top X\ \text{(plane offset)},
\]
which maps a patch around \(\ell\) in the reference image into the source image.
1. **Photometric consistency** — bilateral-weighted normalised cross-correlation over a square window (default radius 5 px):
\[
\rho_s=\frac{\sum_{x}w(x)\,(I_r(x)-\bar I_r)(I_s(H_{rs}x)-\bar I_s)}{\sqrt{\sum w(x)(I_r-\bar I_r)^2\ \sum w(x)(I_s-\bar I_s)^2}},\quad w(x)=\exp\!\Big(-\tfrac{\|x-\ell\|^2}{2\sigma_{spat}^2}-\tfrac{(I_r(x)-I_r(\ell))^2}{2\sigma_{col}^2}\Big),
\]
cost \(m_s=1-\rho_s\). Default \(\sigma_{col}=0.2\) (verified in `patch_match_stereo_help.txt`); `ncc_sigma` 0.6 and `incident_angle_sigma` 0.9 appear in the per-view weighting.
2. **Joint view selection:** per-pixel, source views are weighted by a probabilistic occlusion/visibility model (triangulation angle, incident angle, resolution and NCC), and the cost over views is a weighted aggregate of \(m_s\); `num_samples` 15 views are sampled per pixel.
3. **Propagation and refinement:** hypotheses are initialised randomly, propagated from neighbours in a checkerboard (GPU-parallel) scheme, and refined by random perturbation of depth and normal; `num_iterations` = 5.
4. **Geometric consistency (second pass):** the photometric depth maps of the source views are used to compute a **forward–backward reprojection error** \(\xi_s=\min(\|\ell-\mathrm{proj}_r(\mathrm{back}_s(\mathrm{proj}_s(\ell,d_\ell),d_s))\|,\psi)\), and the cost becomes \(m_s^{geo}=m_s+\eta\,\xi_s\) with \(\eta\)=`geom_consistency_regularizer` 0.3 and \(\psi\)=`geom_consistency_max_cost` 3 px.
5. **Filtering:** pixels are discarded when NCC < `filter_min_ncc` (0.1), triangulation angle < `filter_min_triangulation_angle` (3°), fewer than `filter_min_num_consistent` (2) consistent source views, or geometric cost > `filter_geom_consistency_max_cost` (1). The outputs are `*.photometric.bin` and `*.geometric.bin` depth and normal maps; invalid pixels are 0.

### 4.4 Stereo fusion [3P]
For every valid pixel of every geometric depth map, COLMAP back-projects it to 3D and projects it into the other images; an observation is **consistent** if the relative depth error ≤ `max_depth_error` (0.01), reprojection error ≤ `max_reproj_error` (2 px) and normal angle ≤ `max_normal_error` (10°). Clusters with at least `min_num_pixels` (5) consistent pixels become one output point with aggregated position, normal and colour (the exact aggregation rule was not verified here). Fusion therefore reduces the ~per-pixel estimates to 636,440 points.

### 4.5 Verified implementation behaviour vs standard theory
The theory above is the published algorithm; verified project facts: the executed options (§7), the existence of both `photometric` and `geometric` maps, and 384 decoded maps (96 × {photometric, geometric} × {depth, normal}). Internal PatchMatch details beyond the printed default options were not inspected.

## 5. Actual implementation workflow
1. **14.1 inputs** (`verify_level14_inputs.py`): hash-pins Levels 12–13, checks the normalised hybrid model (96 images, 43,459 points, 216,420 observations), image paths, masks and COLMAP CUDA; saves help texts and resources; writes `dense-inputs-…`.
2. **14.2 workspace** (`COLMAP image_undistorter`, manual): `--image_path data\processed --input_path <normalised hybrid sparse/0> --output_path <workspace> --output_type COLMAP --max_image_size 1024`; 8.145 s, exit 0 (`dense-workspace-hybrid-20261219-122318-415928/{command.json, execution.json, undistortion.log}`).
3. **14.3 workspace audit** (`verify_level14_workspace.py`): 96 undistorted images; points 43,459 and observations 216,420 unchanged; max point/camera-centre/rotation discrepancy 0.0; max observation error 1.19e-7 px (P95 3.2e-8); RGB warp MAE 1.574 grey levels; 96 masks transformed to the undistorted grid with 8 review sheets (approval PENDING); original model and workspace unchanged.
4. **14.4 pilot** (`prepare_level14_pilot.py` + COLMAP `patch_match_stereo`): see §8.
5. **14.5 full PatchMatch** (COLMAP, manual): §7 arguments; 1,342.606 s.
6. **14.6 fusion** (COLMAP `stereo_fusion`, manual): §7 arguments; 39.365 s.
7. **Quality assessment** (`run_level14_pilot_quality.py`, `run_level14_full_quality.py`, `run_level14_dense_cloud_quality.py`): decode every map, compute valid-pixel statistics, write per-image CSV, previews, cloud audit.
8. **Resource monitoring:** `resources_timeseries.csv` sampled during PatchMatch (PowerShell).
The COLMAP commands are **not scripted in the repository**; they are reproducible from the recorded `command.json`, `patchmatch_arguments.txt`, `fusion_arguments.txt`.

## 6. Scripts and source modules
| File | Responsibility |
|---|---|
| `scripts/verify_level14_inputs.py` | input verification, writes `dense-inputs-…` |
| `scripts/verify_level14_workspace.py` | undistorted-workspace audit (identity of points/poses/observations, warp error, mask transformation, review sheets) |
| `scripts/prepare_level14_pilot.py` | pilot reference/source selection, workspace copy, `patch-match.cfg`, contact sheet |
| `scripts/run_level14_pilot_quality.py`, `run_level14_full_quality.py` | decode depth/normal maps, per-image statistics, previews |
| `scripts/run_level14_dense_cloud_quality.py` | raw cloud audit (bounds, NN distances, duplicates, normals); contains a hard-coded absolute project path |
| COLMAP `image_undistorter`, `patch_match_stereo`, `stereo_fusion` | the dense reconstruction (third party) |
No `src/aakriti` module.

## 7. Parameters, executed commands and documented rationale
### Executed PatchMatch / fusion arguments [R]
| Stage | Arguments recorded |
|---|---|
| Pilot PatchMatch (`patchmatch_command.json`) | `patch_match_stereo --workspace_path <pilot workspace> --PatchMatchStereo.max_image_size 1024 --gpu_index 0 --geom_consistency true --filter true --cache_size 1.0` (iterations and `filter_min_num_consistent` not passed → defaults 5 and 2) |
| Full PatchMatch (`patchmatch_arguments.txt`) | `patch_match_stereo --workspace_path <workspace> --workspace_format COLMAP --PatchMatchStereo.max_image_size 1024 --gpu_index 0 --num_iterations 5 --geom_consistency true --filter true --filter_min_num_consistent 2 --write_consistency_graph false`; per-reference source list `__auto__, 12` in `stereo/patch-match.cfg`; `cache_size` not passed (default 32) |
| Fusion (`fusion_arguments.txt`) | `stereo_fusion --workspace_path <workspace> --workspace_format COLMAP --input_type geometric --output_path …\fused.ply --StereoFusion.max_image_size 1024 --min_num_pixels 5 --max_reproj_error 2 --max_depth_error 0.01 --max_normal_error 10 --num_threads 4` (`use_cache`, `cache_size` not passed → defaults 0 / 32) |
| Resource limits actually observed | peak reported VRAM 329 MiB; minimum free RAM 5.029 GiB |
### Rationale and conflicts
| Item | Value | Rationale / issue |
|---|---|---|
| Image size | max 1024 px | resource-conscious (6 GB VRAM); equals half of the 2048 working size for the 1536×2048 images [C scale 0.5]; no quality trade-off study |
| Source views | pilot 7–8 explicit; full 12 (auto) | **`configs/level14_dense_v1.json` says 8 for both pilot and full**; the executed full run used 12 and the pilot's config comparison is "not a controlled experiment" |
| Cache settings | config: `cache_size 1.0`, `use_cache true` | executed full PatchMatch and fusion did **not** pass these options (COLMAP defaults 32 GB / use_cache 0) — config–execution mismatch |
| Iterations, filter options, fusion thresholds | 5, 2, (5, 2 px, 0.01, 10°) | appear in executed arguments (and defaults), **not** in the config JSON; no tuning recorded |
| Mask in fusion | deferred (`apply_mask_during_fusion: DEFERRED`) | mask approval pending; masks transformed for review only |
| Recovery policy | 6 sources at 800 px | prepared fallback; **never used** |
| `execution_approved` | false in config | the config was not updated after execution |
| Generated `run-colmap-*.sh` | COLMAP template (max size 2000, Poisson/Delaunay mesher lines) | **not executed**; they are COLMAP's generated templates, not Aakriti's commands |

## 8. Experimental methodology
1. **Pilot design** (`prepare_level14_pilot.py`): evaluate all 4,560 image pairs using the sparse model: a pair is an eligible edge if its shared **foreground** sparse points (mask used for selection only) number ≥ 25 and the median triangulation angle lies in [2°, 70°]; edge score \(=\)count·min(angle/8°, 1). 1,657 eligible edges; 12 reference images chosen (5 bottom, 5 mid, 2 top) with a connected, reciprocal, degree-capped source graph (47 selected edges; 7–8 source views per reference; source-depth dependency closure and connectivity verified). The pilot references "mainly covered the rear of the statue" [D; contact sheet inspected in this task, §10].
2. **Pilot execution:** PatchMatch on 12 references → 48 maps; assessed (valid-depth statistics, previews) before the full run.
3. **Full execution:** all 96 images as references, 12 auto-selected source views each; 384 maps decoded.
4. **Fusion** of geometric maps; raw-cloud audit (finite coordinates, duplicates, colours/normals, unit normals, 50,000-sample nearest-neighbour distances).
5. **Quality metrics:** valid-depth percentage per map = \(100\cdot\#\{d>0,\text{finite}\}/\#\text{pixels}\) (whole image, not object-only); ratio geometric/photometric valid pixels; median valid depth; unit-length fraction of normals.
6. Pilot and full are **not a controlled comparison** (different source views and image selection).

## 9. Quantitative results [R] (`dense-pilot-hybrid-20261219-123046-081548`, `dense-full-hybrid-20261219-131121-033119`)
| Quantity | Pilot | Full |
|---|---:|---:|
| Reference images | 12 (5 bottom / 5 mid / 2 top) | 96 (35 / 33 / 28) |
| Source views per reference | 7–8 | 12 |
| Maps generated / decoded | 48 / 48 | 384 / 384 |
| PatchMatch runtime | 159.501 s | 1,342.606 s (22.4 min) |
| Runtime per reference [C = runtime/references] | 13.29 s | 13.99 s |
| Mean photometric valid depth | 99.9926 % | 99.9882 % |
| Mean geometric valid depth | 30.5528 % | **36.2332 %** |
| Median / min / max geometric valid | 30.3016 / 26.2606 / 36.9865 % | 36.5990 / 22.3425 / 52.4097 % |
| Empty geometric maps | 0 | 0 |
| Ring mean geometric valid [D] | — | bottom 35.9506 %, mid 30.8839 %, top 42.8910 % |
| Same 12 references, pilot → full [D] | 30.5528 % → 35.1935 % (9 of 12 improved) | — |
| GPU utilisation (sampled mean) / max temp / peak VRAM | 93.41 % / 67 °C / 249 MiB | 93.86 % / 70 °C / 329 MiB |
| Minimum free RAM | n/a | 5.029 GiB |
| Resource samples | n/a | 622 |
| Undistortion runtime | — | 8.145 s |
| Stereo fusion | — | 39.365 s, exit 0, 96 images |

### Raw fused cloud (`fusion-geometric-20261219-134800-676818/fused.ply`) [R]
| Property | Value |
|---|---|
| Points | **636,440** (file 17,184,127 B ≈ 16.39 MiB); sparse points 43,459 → ratio 14.64 [C = 636,440/43,459] |
| SHA-256 | `6a98b2f6f00e6bef003d3a1b4c18169e97c27c37940407c3981bc6dbe1db8e86` |
| Finite coordinates / duplicates | PASS / 0 exact duplicates |
| Colours / normals | present (colour range 0.0157–1.0) / present, 100 % unit length (median length 1.0000000018) |
| Bounding box min / max | (−0.7552, −0.2854, −0.3695) / (0.3507, 0.2410, 0.5360); extent (1.1059, 0.5264, 0.9055); centroid (−0.0117, −0.0032, −0.0350) |
| Box diagonal [C = √(1.1059²+0.5264²+0.9055²)] | 1.523 (vs the unit-diagonal sparse model) |
| NN distance (50,000 samples) p05 / median / p95 | 0.000236 / 0.000612 / 0.001275 (normalised units) |
| Visual review | PENDING (JSON); CONDITIONAL PASS (docs) |

## 10. Significant observations and research findings
1. **[O]** Photometric depth is "valid" for 99.99 % of pixels, but only 36.2 % survive geometric-consistency filtering: the per-pixel photometric search always returns a hypothesis; consistency with other views is what separates reliable from unreliable pixels. **[V]** In the inspected preview `previews/01_comparison.png` (a bottom-ring view), the photometric map is filled everywhere but noisy and unstructured in the background, while the geometric map (31.9 % valid) is concentrated on the statue with small scattered fragments outside it and structured colours in the normal map.
2. **[O]** Whole-image valid coverage varies by ring: top 42.9 %, bottom 35.95 %, mid 30.9 %; range 22.3–52.4 % per image. **[I]** Because it is whole-image, it mixes object and background and image framing (the statue fills 22.9–52.6 % of mask area per Level 2); the ring differences were not tested against framing, texture or baseline.
3. **[O]** Pilot → full improved the same 12 references from 30.55 % to 35.19 % (9/12 improved). **[I]** Plausibly from more source views (7–8 → 12), but source selection also differed (custom list vs COLMAP `__auto__`), so the effect of view count is not isolated.
4. **[O]** The fused cloud is 14.6× denser than the sparse model yet occupies a larger box (diagonal 1.52 vs 1.0 for the sparse model): the dense cloud contains points far from the statue (see Level 15: removing 0.53 % of points shrinks the extent to [0.392, 0.336, 0.690]). Hence background contamination is present in the raw cloud.
5. **[O]** Per-reference runtime was stable (13.3–14.0 s), and GPU utilisation ≈ 94 % with peak VRAM 329 MiB, so the 6 GB GPU was not the limiting resource in this run; free system RAM was low at preflight (3.23 GiB) but never fell below 5.0 GiB during PatchMatch.
6. **[V]** In the pilot contact sheet most tiles show back/rear views of the statue (visual confirmation of "mainly covered the rear"); the pilot therefore says little about front-view depth quality.
7. **[D]** Visual findings: recognisable front, side and rear geometry; body, posture, robe and pedestal reconstructed; isolated points around the statue; residual background contamination near the base; uneven density and surface noise remain. These are text records; no render of `fused.ply` exists (see `defense/06_FIGURE_CATALOG.md`).
8. **Observed links to earlier levels [I, untested]:** provisional intrinsics (per-ring focal lengths differ; Level 12), possible cropping, and unmasked fusion (masks not applied) are all plausible contributors to background points and noise; none was varied experimentally.
9. **Hybrid-only:** every number in this level concerns the hybrid-based reconstruction. Whether learned- or SIFT-based models would densify differently is unknown; the sparse differences between hybrid and learned were small, so the dense result cannot be attributed to the selector.

## 11. Output artifacts and downstream dependencies
| Artifact | Location | Used by |
|---|---|---|
| **Raw fused cloud (pinned)** | `runs/dense-full-hybrid-20261219-131121-033119/fusion-geometric-20261219-134800-676818/fused.ply` | **Level 15 input** (never modified) |
| Depth / normal maps | `…/workspace/stereo/{depth_maps,normal_maps}/*.{photometric,geometric}.bin` (96 × 2 × 2), `consistency_graphs/` | quality assessment |
| Workspace | `…/workspace/{images,sparse,stereo,run-colmap-*.sh}` | PatchMatch/fusion |
| Quality | `dense-full-quality-20261219-134158-817360/{quality_summary.json, full_map_quality.csv, previews/NN_comparison.png (96)}` | analysis |
| Cloud audit | `…/dense-cloud-audit-20261219-135135-400019/dense_cloud_quality.json` (documented pin); two identical later audits `…135916-578456`, `…140059-818662` | Level 15 verification |
| Logs | `patchmatch.log`, `patchmatch_arguments.txt`, `patchmatch_execution.json`, `resources_timeseries.csv` (622 rows), `fusion_arguments.txt`, `fusion_execution.json` | provenance |
| Pilot | `runs/dense-pilot-hybrid-20261219-123046-081548/{pilot_contact_sheet.png, previews, selected_pairs.json, …}` | pilot evidence |
| Superseded | `dense-full-hybrid-20261219-130744-880161` (workspace only; no depth maps/logs; undocumented) | none |

## 12. Verification procedures and checkpoint status
Technical **PASS** (`docs/LEVEL_14_RUN.md`): 384 maps generated and decoded; exit codes 0; raw cloud integrity (finite, no duplicates, colours, unit normals); raw cloud preserved (SHA-256 pinned and re-checked); workspace audit (undistortion exact for model, 1e-7 px observations). **Visual assessment CONDITIONAL PASS.** Absolute geometric accuracy, physical scale and surface completeness: NOT_ESTABLISHED. Pilot summary status `PENDING_VISUAL_REVIEW`; `patchmatch_execution: NOT_RUN` appears in the pilot-preparation summary (its pre-execution state).

## 13. Challenges and limitations
1. **Hybrid only; no dense baselines** for learned or SIFT; hybrid superiority not established.
2. **Whole-image coverage metric** does not measure object coverage, accuracy or completeness; geometric consistency measures agreement among views, not truth.
3. **Background contamination and isolated points; masks not applied in fusion;** approval pending.
4. **Uneven density, surface noise, missing regions** (e.g. the underside and weakly textured, specular gold areas); no support map was produced.
5. **Provisional, per-image intrinsics** and possible crops enter every depth estimate.
6. **Image size 1024 px** (≈ 0.5 of the working size, ≈ 0.085 of the original 12,000-px side [C = 1024/12000]) limits detail; no resolution study.
7. **Config–execution mismatches** (source views, cache options, iterations, fusion thresholds) and an unreferenced orphan run; COLMAP steps are unscripted.
8. **Pilot vs full not controlled;** single execution, no repeat runs (GPU PatchMatch is not guaranteed bit-reproducible).
9. **Computational constraints:** 6 GB VRAM and low free RAM at preflight shaped the settings; runtime 22 min for PatchMatch.
10. Distances are in normalised units; no metric scale.

## 14. Viva questions
1. **Why dense reconstruction after SfM?** A sparse model only contains feature locations; to fit a surface we need depth at (almost) every pixel, which MVS provides given fixed poses.
2. **Explain PatchMatch stereo.** Each reference pixel holds a plane hypothesis (depth, normal); hypotheses are randomly initialised, propagated between neighbouring pixels and refined by perturbation, selecting those with the lowest multi-view matching cost.
3. **Define the photometric cost.** Bilateral-weighted normalised cross-correlation \(\rho\) between a reference patch and the source patch warped by the plane-induced homography; cost \(1-\rho\), aggregated over probabilistically selected source views.
4. **What is geometric consistency?** A forward–backward check: project a pixel with its depth into a source view, read the source's depth, project back, and penalise the reprojection error (regularizer 0.3, capped at 3 px); pixels without enough consistent views are filtered.
5. **Why only 36 % geometric valid pixels versus 99.99 % photometric?** Photometric search always returns a hypothesis; the geometric filters (NCC ≥ 0.1, angle ≥ 3°, ≥ 2 consistent views, cost ≤ 1) remove inconsistent pixels, including background and weakly textured areas. The metric is whole-image.
6. **How does fusion work?** Pixels from different depth maps are back-projected and merged if depth (1 %), reprojection (2 px) and normal (10°) agree and at least 5 pixels support the point; 636,440 points resulted.
7. **What did you configure and what are the limits?** 1024 px images, 5 iterations, 12 source views, geometric consistency and filter on, GPU 0, fusion thresholds as above; the config JSON differs from the executed commands (8 vs 12 views, cache options).
8. **Why a pilot before the full run?** To test the pipeline on a connected 12-image subset under the resource limits and check map quality; the pilot's references mostly show the rear, so it was not a controlled preview of the whole object.
9. **Was dense reconstruction done for all branches?** No — only the normalised hybrid model; there are no learned or SIFT dense results, so the dense stage says nothing about hybrid superiority.
10. **What does the point count prove?** Only density: 636,440 points (14.6× the sparse model). It does not measure accuracy, completeness or the removal of background; the raw cloud still contains contamination.
11. **Which weaknesses could provisional intrinsics cause?** Systematic depth errors and inconsistent consistency checks; the per-ring focal-length differences found at Level 12 make this a real risk, but its effect was not measured.

## 15. Supporting evidence references
`configs/level14_dense_v1.json`; `scripts/{verify_level14_inputs,verify_level14_workspace,prepare_level14_pilot,run_level14_pilot_quality,run_level14_full_quality,run_level14_dense_cloud_quality}.py`; `docs/LEVEL_14.md`, `LEVEL_14_RUN.md`, `LEVEL_14_HANDOFF.md`, `STATUS.md` (Level 14 Checkpoint); `runs/dense-inputs-20261219-115503-496463` (`patch_match_stereo_help.txt`, `stereo_fusion_help.txt` for defaults), `dense-workspace-hybrid-20261219-122318-415928` (`command.json`, `execution.json`, audit `summary.json`), `dense-pilot-hybrid-20261219-123046-081548` (`summary.json`, `patchmatch_command.json`, `selected_pairs.json`), `dense-full-hybrid-20261219-131121-033119` (`patchmatch_arguments.txt`, `patchmatch_execution.json`, `fusion_arguments.txt`, `dense-full-quality-…/quality_summary.json`, `dense_cloud_quality.json`); viewed images `previews/01_comparison.png`, `pilot_contact_sheet.png`; Schönberger et al. (2016) "Pixelwise View Selection for Unstructured Multi-View Stereo", ECCV; `defense/03_EXPERIMENT_RESULTS.md`, `defense/06_FIGURE_CATALOG.md`, `defense/PROJECT_AUDIT.md`.
