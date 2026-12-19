# Level 11 — Structure from Motion (classical, learned and hybrid)

Status: **EXECUTED — technical PASS (independent model audit); the mapper itself is COLMAP's, launched manually (not scripted in the repo); absolute geometric accuracy NOT_ESTABLISHED.**
Object/session: Buddha-S01. One mapper execution per branch (SIFT, learned, hybrid).
Evidence tags: **[R]** read from run files/logs in this task, **[D]** from `docs/`/`STATUS.md`, **[C]** calculated here (formula given), **[I]** interpretation, **[3P]** standard SfM theory or COLMAP behaviour (background; implemented inside COLMAP, not by the project), **n/a** not recorded.
**Division of responsibility:** all SfM algorithms below (initialisation, triangulation, PnP, bundle adjustment, filtering) are performed by the **COLMAP 4.2.1 incremental mapper**. Aakriti's contributions at this level are the input databases (Level 10), the identical mapper configuration across branches, preservation of originals, execution records and the independent audit.

## 1. Objective and pipeline role
Estimate camera poses, refined camera parameters and sparse 3D points from the three databases, producing three comparable sparse models (SIFT / learned / hybrid) that Level 12 assesses and Level 13 normalises. The hybrid model is later the input to dense reconstruction.

## 2. Problem and motivation
Given two-dimensional correspondences between images with unknown poses and unknown (here provisional) intrinsics, recover where each camera was and the 3D structure that explains the observations. The experimental question is whether reconstruction from the selector's hybrid correspondences differs from reconstruction from either branch alone.

## 3. Inputs and dependencies
| Input | Detail |
|---|---|
| Databases | `runs/colmap-db-full-20261218-220816-896611/{sift_baseline,learned_baseline,hybrid}.sqlite` (Level 10; originals unchanged, working copies used) |
| Images | `data/processed` (the working PNGs) |
| Tool | `C:\FINAL_YEAR_PROJECT\Tools\COLMAP\COLMAP.bat` (COLMAP 4.2.1 CUDA build; bundle adjustment run on CPU) |
| Preflight | `runs/sfm-inputs-20261218-223444-8175657` (help-text/cache gate; `verify_level11_inputs.py`) |

## 4. Algorithmic and mathematical foundations [3P]
### 4.1 Camera model and coordinate systems
A world point \(X\) is mapped to the camera frame \(X_c=RX+t\) (world-to-camera pose \((R,t)\); camera centre \(C=-R^\top t\)). With normalised coordinates \((x_n,y_n)=(X_c/Z_c,\,Y_c/Z_c)\) and COLMAP's `SIMPLE_RADIAL` model the pixel is
\[
u=f\,x_n\,(1+k\,r^2)+c_x,\quad v=f\,y_n\,(1+k\,r^2)+c_y,\quad r^2=x_n^2+y_n^2 .
\]
Intrinsics \((f,c_x,c_y,k)\) are camera properties; extrinsics \((R,t)\) are per image. (This is the same formula used in the Level 12 independent reprojection code — verified in `run_level12_reprojection.py`.)

### 4.2 Two-view geometry
Corresponding rays satisfy \(x_b^\top F x_a=0\) with \(F=K_b^{-\top}[t]_\times R\,K_a^{-1}\) (essential matrix \(E=[t]_\times R\) in normalised coordinates). Relative pose \((R,t)\) is recovered from \(E\) up to the sign/translation scale: **the translation direction is known but not its length**.

### 4.3 Incremental reconstruction (COLMAP)
1. **Initial pair:** choose a pair with enough inliers, sufficient triangulation angle and not forward motion (options below); triangulate its tracks.
2. **Registration (PnP):** for a new image, find 2D–3D correspondences with existing points and estimate its pose by a RANSAC Perspective-n-Point solver, requiring a minimum number of inliers.
3. **Triangulation:** extend/create 3D points from tracks seen in ≥2 registered images (here two-view tracks are ignored: `tri_ignore_two_view_tracks=true`); a point is accepted if reprojection errors and triangulation angle meet thresholds.
4. **Bundle adjustment (BA):** minimise \(\sum_{i,j}\rho\big(\|\pi(K_i,R_i,t_i,X_j)-x_{ij}\|^2\big)\) over poses, points and (optionally) intrinsics; local BA after each registration, global BA periodically; points with large reprojection error or small triangulation angle are filtered.
5. Repeat until no more images can be registered; if images remain, a **new model** is started (multiple models). Models smaller than `min_model_size` are discarded.
6. **Tracks:** a 3D point's track is the set of (image, keypoint) observations triangulated into it; track length = number of observations. Observations are connected through the verified correspondence graph, so a keypoint that has no verified match cannot extend a track.

### 4.4 Ambiguities
Without known absolute scale, the solution is determined only up to a **similarity transform** (rotation, translation, uniform scale; 7 DOF): scaling all points and camera centres by \(s\) leaves all projections unchanged. Provisional intrinsics add the possibility of a focal–depth ambiguity. Hence reprojection error and registration counts measure internal consistency, not metric accuracy. Normalisation (Level 13) fixes a *convention*, not a physical scale.

## 5. Actual implementation and execution
1. **11.1 preflight** (`verify_level11_inputs.py`): verifies the databases, captures mapper help text and tests the PyCOLMAP database cache (help-only, "never the mapper itself").
2. **11.2–11.4 mapper runs** — COLMAP command line, launched manually, one per branch:
`COLMAP.bat mapper --database_path <branch>.sqlite --image_path data\processed --output_path <run>\sparse` with the options in §7. Each run first copies the original database into the run directory and records `invocation.json` (executable, arguments, source database hash). `sparse/0` holds `cameras.bin, images.bin, points3D.bin, rigs.bin, frames.bin, project.ini`.
3. **11.5 audit** (`sfm-audit-20261218-232439-7556065`): hashes of databases, 15 binary model files, analyser validation, equivalence of mapper configurations, registered-image and point counts, original database preservation.
There is **no mapper wrapper script and no audit script in the repository** (only `verify_level11_inputs.py`).

## 6. Scripts and modules
| Item | Role |
|---|---|
| `scripts/verify_level11_inputs.py` | preflight gate (versions, help text, cache test) |
| COLMAP `mapper` | the SfM algorithm (third party) |
| `runs/sfm-*-primary-*/{invocation.json, execution*.json, mapper.log, mapper.ini, model-0-analysis.log}` | recorded execution evidence |

## 7. Parameters and documented rationale

### Mapper options (recorded in `invocation.json`; unspecified options are COLMAP 4.2.1 defaults as listed in `mapper.ini`)
| Option | Value | Rationale in the repository |
|---|---|---|
| `--Mapper.min_num_matches` | 15 | not justified (consistent with the 15-inlier cut-off of Levels 7/9) |
| `--Mapper.multiple_models` | 1 (up to `max_num_models` 50) | allows disconnected components to become separate models |
| `--Mapper.num_threads` | 8 | hardware |
| `--Mapper.random_seed` | 0 | determinism |
| `--Mapper.ba_refine_focal_length` | 1 | intrinsics are provisional, so focal length is refined |
| `--Mapper.ba_refine_principal_point` | 0 | principal point kept at centre |
| `--Mapper.ba_refine_extra_params` | 1 | radial coefficient \(k\) refined |
| `--Mapper.ba_use_gpu` | 0 | CPU BA |
| `--Mapper.extract_colors` | 1 | point colours |
| Selected defaults (`mapper.ini`) | `init_min_num_inliers` 100, `init_min_tri_angle` 16°, `init_max_error` 4 px, `init_max_forward_motion` 0.95, `init_num_trials` 200, `abs_pose_min_num_inliers` 30, `abs_pose_min_inlier_ratio` 0.25, `abs_pose_max_error` 12 px, `max_reg_trials` 3, `filter_max_reproj_error` 4 px, `filter_min_tri_angle` 1.5°, `tri_ignore_two_view_tracks` true, `ba_local_num_images` 6, `min_model_size` 10, `ba_global_frames_ratio` 1.1 | COLMAP defaults, not tuned |
Configuration equivalence: the learned and SIFT `mapper.ini` files differ only in database/output paths; the hybrid run's `project.ini` likewise (audit: "Mapper configuration equivalence: PASS").

## 8. Experimental results [R] (`sfm-*-primary-*`, audit `sfm-audit-20261218-232439-7556065`)
| Metric | SIFT | Learned | Hybrid |
|---|---:|---:|---:|
| Verified pairs / inliers in input | 168 / 14,493 | 779 / 498,659 | 779 / 454,013 |
| Registered images | **20** | **96** | **96** |
| Registration rate | 20.83 % | 100 % | 100 % |
| Sparse points | 1,410 | 42,866 | 43,459 |
| Observations | 5,040 | 220,093 | 216,420 |
| Mean track length (= observations/points) | 3.574468 | 5.134442 | 4.979866 |
| Mean observations per image [C] | 252.0 | 2,292.6 | 2,254.4 |
| Mean reprojection error (COLMAP, point mean, px) | 0.634393 | 1.339665 | 1.318277 |
| Mapper runtime (s) | 6.579 | 297.747 | 280.212 |
| Exit code | 0 | 0 | 0 |
| Initial image pair (ids) | #61/#95 (first of 35 attempts) | #61/#95 | #42/#71 |
Hybrid vs learned [C = (hybrid − learned)/learned]: points +1.38 %; observations −1.67 %; mean error −1.60 %; mean track length −3.01 %; runtime −5.89 %; verified inliers −8.95 %.
**SIFT log:** 35 initial-pair attempts; 39 discards — 27 "bad initial pair", 7 "insufficient size", 5 "no initial pair"; the saved model has 20 registered images (12 mid, 8 top, 0 bottom [D, Level 12]).

## 9. Observations and research findings
- **[V]** Both learned-based branches register all 96 images; the SIFT branch registers 20 (21 %), none from the bottom ring. The SIFT input graph has 80 images in its largest component, yet only 20 images were registered. [I] The SIFT correspondence graph is connected for 80 images but probably too weak (few inliers, small baselines) for the mapper to register them; the exact reason was not diagnosed, and the available evidence does not map the 20 registered images onto the input components.
- **[O]** The SIFT reconstruction's mean reprojection error is the lowest (0.634 px) but it covers only 20 images and 1,410 points; **lower error does not mean better reconstruction** (also see Level 12: on the 20 common images SIFT 0.675 vs learned 1.644 vs hybrid 1.572 px).
- **[O]** Learned and hybrid differ little: hybrid has slightly more points, slightly lower error, slightly shorter tracks, fewer observations, and was 5.9 % faster in a single run.
- **[O]** The hybrid run selected a **different initial image pair** (#42/#71) from the learned run (#61/#95) although the two databases share the same 779 pairs and differ in only 29 pairs' correspondences. [I] The incremental pipeline is path-dependent: a small change in inputs can change initialisation, so the observed differences between hybrid and learned cannot be separated from run-to-run variation without repeat runs, which were not performed.
- **[O]** Track statistics: mean track lengths 3.57 / 5.13 / 4.98; hybrid has shorter tracks than learned, consistent with (but not proof of) detector-track fragmentation (§12).
- **Visual:** hybrid "recognisable Buddha geometry from multiple views" and learned "visually similar to hybrid, as reported by user"; SIFT "visibly incomplete" — manual statements, no saved image.

## 10. Output artifacts and downstream dependencies
| Artifact | Location | Used by |
|---|---|---|
| Sparse models | `runs/sfm-{hybrid,learned,sift}-primary-…/sparse/0/{cameras,images,points3D,rigs,frames}.bin`, `project.ini` | **Levels 12–13**; the hybrid model is the fallback for Level 14 |
| Working databases | `…/<branch>.sqlite` (hashes pinned: hybrid `03E1A078…88C3`, learned `967B18CE…EF50`, SIFT `63EF5F9E…1BE35`) | audit |
| Logs/records | `mapper.log`, `invocation.json`, `execution.json`/`execution_summary.json`, `mapper.ini`, `model-0-analysis.log` | provenance |
| Audit | `runs/sfm-audit-20261218-232439-7556065/{audit_summary.json, model_manifest.csv (15 rows with SHA-256)}` | Levels 12–13 pins |
| Preflight | `runs/sfm-inputs-20261218-223444-8175657` | — |

## 11. Verification and checkpoint status
- Technical checkpoint PASS (`docs/LEVEL_11_RUN.md`): 15 binary model files audited, working-database hashes, model-analyser validation (registered images/points match the mapper log), configuration equivalence, original-database preservation.
- Absolute geometric accuracy NOT_ESTABLISHED; metric scale NOT_ESTABLISHED; ML selector training postponed.
- The audit summary has no self-hash or auditor SHA (unlike Levels 9–10).

## 12. Challenges and limitations
1. **Provisional calibration** (focal prior 1.2, per-image cameras, fixed principal point) and possible cropping.
2. **Single execution per branch;** no repeat runs, no variance estimate; COLMAP BA/RANSAC outcomes can vary.
3. **Similarity ambiguity:** no metric scale; reprojection error is internal consistency only.
4. **Hybrid track fragmentation risk** (no cross-detector association); repeated-image tracks exist in all branches (Level 12).
5. **SIFT failure modes** observed: bad/no initial pair (32 of 39 discards) and insufficient model size; bottom ring unregistered.
6. **Unscripted execution:** the mapper command and audit are not in the repository; reproducibility relies on the recorded `invocation.json`/logs.
7. **Mask/feature dependence:** features are mask-filtered upstream; mask approval pending.
8. **Runtime** covers the mapper only (not feature extraction, matching or database creation).
9. Visual assessments are user statements without saved images.

## 13. Viva questions
1. **What is the SfM problem?** Given 2-D observations in many images with unknown poses (and intrinsics), recover camera poses and 3-D points by minimising reprojection error, up to a similarity transform.
2. **Write the projection model you used.** \(X_c=RX+t\); \((x_n,y_n)=(X_c/Z_c,Y_c/Z_c)\); \(u=fx_n(1+kr^2)+c_x\) with \(r^2=x_n^2+y_n^2\) (COLMAP SIMPLE_RADIAL).
3. **How does incremental SfM work?** Initialise from a good pair, register new images by PnP against existing points, triangulate new tracks, run local/global bundle adjustment, and repeat; start a new model when no more images can be registered.
4. **What is a feature track and how long are yours?** The set of image keypoints triangulated into one 3-D point; mean lengths 3.57 (SIFT), 5.13 (learned), 4.98 (hybrid).
5. **Why is reconstruction ambiguous in scale?** Scaling points and camera centres by \(s\) leaves all projections unchanged; without known dimensions only a similarity transform is determined, so no metric scale is claimed.
6. **What mapper settings did you use?** Min matches 15, multiple models, 8 threads, seed 0, refine focal and radial coefficient but not the principal point, CPU BA, colours on; all other options are COLMAP defaults and identical across branches.
7. **What did you implement versus delegate?** Delegated: all SfM algorithms (COLMAP mapper). Implemented: the three input databases, identical configuration, preservation of originals, execution recording and audit.
8. **What are the results?** Registered images 20 / 96 / 96; points 1,410 / 42,866 / 43,459; mean reprojection error 0.634 / 1.340 / 1.318 px; runtime 6.6 / 297.7 / 280.2 s.
9. **Why did SIFT register only 20 images, and why is its error lowest?** Its graph is fragmented and weak (35 initialisation attempts, 39 discarded models); the lowest error is on a small, self-selected subset of images, so it is not evidence of better reconstruction.
10. **Does hybrid beat learned?** Not demonstrably: differences are small (+1.38 % points, −1.60 % error), mixed in sign, single-run, and the hybrid run even chose a different initial pair; no repeats exist.
11. **Is reprojection error accuracy?** No; it measures internal consistency of the estimated model with provisional intrinsics, not agreement with the real object.
12. **What would strengthen the comparison?** Repeat runs, a reference geometry or scale, calibrated intrinsics, and per-branch densification.

## 14. Evidence references
`scripts/verify_level11_inputs.py`; `docs/LEVEL_11.md`, `LEVEL_11_RUN.md`, `LEVEL_11_HANDOFF.md`, `STATUS.md` (Level 11 Checkpoint); `runs/sfm-{inputs-20261218-223444-8175657, hybrid-primary-20261218-223734-7506173, learned-primary-20261218-224855-2115332, sift-primary-20261218-225820-3839775, audit-20261218-232439-7556065}` (`invocation.json`, `mapper.ini`, `mapper.log`, `model-0-analysis.log`, `execution*.json` read; binary models not opened); `scripts/run_level12_reprojection.py` (projection model); `defense/PROJECT_AUDIT.md` (Level 11 section).
