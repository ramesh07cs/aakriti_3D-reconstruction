# Level 10 — Custom COLMAP Database Integration

Status: **IMPLEMENTED — technical PASS (10.1 input/compatibility, 10.2 pilot, 10.3 full, 10.5 independent audit; there is no stage 10.4).** No poses or 3D points are estimated at this level.
Object/session: Buddha-S01. Three separate databases: SIFT baseline, learned baseline, hybrid.
Evidence tags: **[R]** read from run/source files in this task, **[D]** from `docs/`/`STATUS.md`, **[C]** calculated here, **[I]** interpretation, **[3P]** third-party COLMAP/PyCOLMAP behaviour (background knowledge, not verified in this task), **n/a** not recorded.

## 1. Objective and pipeline role
Translate the externally verified, selector-chosen correspondences of Level 9 into the **COLMAP SQLite database format** so that COLMAP's standard incremental mapper (Level 11) can reconstruct from them **without re-matching**. Three databases are built with identical image identities so that classical, learned and hybrid reconstructions are comparable.

## 2. Problem and motivation
- COLMAP normally extracts features and matches them itself. Aakriti computes its own SIFT/SuperPoint features, matches and verification (Levels 4–9); to reconstruct from them, they must be written as cameras, images, keypoints and verified two-view geometries in COLMAP's schema.
- Feature **index identity** is critical: a correspondence is a pair of *row indices* into each image's keypoint table, so any mismatch between the keypoints written and the indices stored silently corrupts tracks.
- The hybrid needs a single keypoint table per image containing both detectors' features, with correct index offsets; descriptor dimensions differ (128-d SIFT vs 256-d SuperPoint), which is one reason descriptors are *not* imported (below).
- Intrinsics are unknown, so cameras must be created without pretending to be calibrated.

## 3. Inputs and dependencies
| Input | Detail |
|---|---|
| Selector exports | `runs/selector-full-20261218-210013-306417/{sift_baseline,learned_baseline,hybrid}` (168 / 779 / 779 pairs) and 96 layouts (Level 9; summary SHA-256 `2a0831e6…69b9`) |
| Working images | 96 PNG (sizes in §8) with file hashes |
| Feature archives | 192 (L4/L5), recovery partition (3,626) |
| Tools | PyCOLMAP 4.2.1 (CPU wheel; has_cuda False) for database writing/reading; COLMAP 4.2.1 CUDA banner `Commit bd1fcf6 on 2026-09-29 with CUDA, boost hash maps` for compatibility |
| Template | empty compatibility database `colmap-inputs-…/compatibility.sqlite` |

## 4. Algorithms, representations and conventions
### 4.1 COLMAP database (SQLite) — reused, third-party [3P]
Tables (observed in `colmap-inputs-…/summary.json`): `cameras, images, keypoints, descriptors, matches, two_view_geometries, rigs, rig_sensors, frames, frame_data, pose_priors`. Role of each table:
| Table | Content | Used by Aakriti |
|---|---|---|
| `cameras` | model id, width, height, parameter vector, prior-focal flag | **yes** — one per image |
| `rigs`, `frames`, `frame_data`, `rig_sensors` | sensor/rig/frame bookkeeping in COLMAP 4.x | **yes** — a trivial one-camera rig and frame per image |
| `images` | image id, name, camera id | **yes** |
| `keypoints` | per-image float32 array of keypoint coordinates | **yes** |
| `descriptors` | per-image uint8 descriptor matrix | **no — empty by design** |
| `matches` | raw putative matches per pair | **no — empty by design** |
| `two_view_geometries` | per pair: configuration, F/E/H matrices, **inlier matches** (uint32 index pairs) | **yes** — the verified correspondences |
| `pose_priors` | optional pose priors | not used |
Writing "verified inliers directly into `two_view_geometries`" lets the mapper treat them as geometrically verified matches; descriptors and raw matches are not needed because no further matching or verification is requested (this is the Aakriti design, not a COLMAP requirement).

### 4.2 Identifiers
- **Image id**: integer 1…96 assigned by the sorted project image id (identical across the three databases). Pair id (COLMAP convention) \(= \text{id}_1\cdot 2{,}147{,}483{,}647+\text{id}_2\) with \(\text{id}_1<\text{id}_2\) (`pair_id_api` PASS; the pilot code uses the same formula).
- Within a pair, COLMAP requires ascending numeric image ids: if the Aakriti pair has \(a>b\), the code swaps images, reverses the match columns and transposes \(F\) (\(F\to F^\top\)), preserving \(x_b^\top Fx_a=0\).
- **Correspondence indexing**: each stored match is \((i,j)\) with \(i\) a row index into image \(a\)'s keypoint table and \(j\) into \(b\)'s, stored as uint32. The importer checks that, for every match, `layout[group][index]` equals the verified original coordinate.

### 4.3 Feature layouts
| Database | Keypoint table per image | Index space of matches |
|---|---|---|
| `sift_baseline` | SIFT keypoints only (native order, 371,946 total) | native SIFT indices |
| `learned_baseline` | SuperPoint keypoints only (339,043 total) | native SuperPoint indices |
| `hybrid` | SIFT keypoints first, then SuperPoint keypoints (710,989 = 371,946 + 339,043 [C, matches recorded]) | unified: SIFT index \(i\); SuperPoint index \(i+n_S\) (per image) |
No keypoint is merged across detectors, so a SIFT and a SuperPoint keypoint at the same pixel remain two features; tracks may therefore fragment ([I]; not measured).

### 4.4 Coordinate convention and fundamental-matrix transformation
Archive coordinates are zero-based working-image pixel positions (Pillow/OpenCV index convention), whereas COLMAP places the origin at the image corner so the first pixel centre is at (0.5, 0.5). Aakriti therefore stores \(x'=x+(0.5,0.5)\) and checks \(0\le x'_x<w,\ 0\le x'_y<h\). Since \(x'=Tx\) with \(T=\begin{psmallmatrix}1&0&0.5\\0&1&0.5\\0&0&1\end{psmallmatrix}\), the epipolar constraint \(x_b^\top Fx_a=0\) becomes \(x_b'^\top (T^{-\top}FT^{-1})x_a'=0\); the code stores \(F'=T_I^\top F\,T_I\) with \(T_I=T^{-1}\) (implemented as `TI.T @ F @ TI`). The audit reports a maximum \(F\) back-transform error of 2.2e-16.

### 4.5 Camera model and provisional intrinsics
COLMAP `SIMPLE_RADIAL`: parameters \((f,c_x,c_y,k)\) with projection \(u=f\,x_n(1+kr^2)+c_x\) (\(r^2=x_n^2+y_n^2\) on the normalised plane). Aakriti creates one camera per image with **\(f=1.2\max(w,h)\)**, principal point at the image centre, \(k=0\) (from `pc.Camera.create_from_model_id`), and `has_prior_focal_length = False`, so the mapper may refine focal length. The factor 1.2 is a generic prior; it is "not treated as a calibrated prior" (`LEVEL_10.md`). Reason for one camera per image: sizes differ (11 distinct size combinations) and possible crops make a shared camera unjustified; this removes shared-intrinsic constraints.

### 4.6 Two-view geometry configuration
Configuration **3 = UNCALIBRATED** (values read from the COLMAP enumeration: 0 undefined, 1 degenerate, 2 calibrated, 3 uncalibrated, 4 planar, 5 panoramic, 6 planar-or-panoramic, 7 watermark, 8 multiple, 9 calibrated-rig). Only \(F\) and the inlier matches are stored (no \(E\), \(H\)), consistent with the fundamental-matrix verification of Level 7 and the absence of calibration.

## 5. Actual implementation workflow
1. **10.1** (`verify_level10_inputs.py`): pin 4,155 source data hashes and 3,950 selector hashes; record COLMAP/PyCOLMAP versions, schema, pair-id API and an **empty-database read-back** test; record dimension counts.
2. **10.2 pilot** (`run_level10_database_pilot.py`): 4 images, 2 pairs, three databases (inliers SIFT 1,394 / learned 4,545 / hybrid 3,364), covering both hybrid-selection branches; mapper-cache load test.
3. **10.3 full** (`run_level10_database_full.py`): copy the template, create cameras/rigs/images/frames, write shifted keypoints, write two-view geometries; **read back** images, keypoints, geometries, build a COLMAP `DatabaseCache` with `min_num_matches = 15` and compare correspondence counts per pair; SQLite `integrity_check`/`foreign_key_check`; assert row counts and graph topology against Level 9; compare the pilot subset against the pilot databases.
4. **10.5 audit** (`verify_level10_checkpoint.py`): independent re-check of source provenance, feature coordinates, indices, F, graph topology, WAL files, pilot consistency.
An `import_plan.json` records the intent (camera model, focal initialisation, pixel shift, configuration 3, "raw matches not imported", "descriptors not imported").

## 6. Scripts and modules
| File | Responsibility |
|---|---|
| `scripts/verify_level10_inputs.py` | compatibility and input verification (10.1) |
| `scripts/run_level10_database_pilot.py` | 4-image/2-pair pilot databases (10.2) |
| `scripts/run_level10_database_full.py` | three full databases; writer (cameras, rigs, frames, images, keypoints, two-view geometries) and read-back verification (10.3); contains an expected-result table (pairs, inliers, keypoints, graph stats) |
| `scripts/verify_level10_checkpoint.py` | independent audit (10.5) |
No `src/aakriti` module. Script hashes pinned in the audit: pilot `56c46d0a…17ac`, full `110f7d1a…ecbb`, auditor `f9380b9b…4da074`.

## 7. Parameters and documented rationale
| Parameter | Value | Rationale in the repository |
|---|---|---|
| Camera model | SIMPLE_RADIAL | not justified beyond COLMAP's default single-focal model; refined radial `k` and focal later |
| Initial focal | 1.2 · max(w,h) | "provisional… not a calibrated prior"; value origin not documented |
| Cameras | one per image | handles heterogeneous sizes/possible crops; not formally justified |
| Principal point | image centre, **not refined** by the mapper | COLMAP default (`ba_refine_principal_point 0`) |
| Pixel shift | +0.5 on both axes | COLMAP corner-origin convention |
| Two-view configuration | 3 (UNCALIBRATED) | no calibration |
| Raw matches / descriptors | not imported | "preserved in upstream runs" |
| Mapper-cache `min_num_matches` | 15 | matches the mapper option used at Level 11 |
| Keypoint dtype | float32 (N,2) | from the writer code |

## 8. Experimental results [R] (`colmap-db-full-20261218-220816-896611`)
| Metric | SIFT | Learned | Hybrid |
|---|---:|---:|---:|
| Image / camera / rig / frame / frame_data rows | 96 each | 96 each | 96 each |
| Keypoints | 371,946 | 339,043 | 710,989 |
| `two_view_geometries` rows (verified pairs) | 168 | 779 | 779 |
| Verified inliers | 14,493 | 498,659 | 454,013 |
| `matches` / `descriptors` rows | 0 / 0 | 0 / 0 | 0 / 0 |
| Graph components / largest / isolated | 7 / 80 / 5 (ids 3, 15, 30, 38, 66) | 1 / 96 / 0 | 1 / 96 / 0 |
| Component sizes | 80, 11, 1, 1, 1, 1, 1 | 96 | 96 |
| Max Sampson residual in stored inliers | 1.99818 px | 1.99999646 px | 1.99999646 px |
| Database file size | 3.34 MB | 7.43 MB | 10.06 MB |
Aggregates over the three databases: 288 image records, 1,421,978 keypoints, 1,726 pair records, 967,165 verified inliers; these count separate databases, not unique photographs or observations. Hybrid pairs/graph equal learned; hybrid inliers are 8.95 % fewer [C = 1 − 454,013/498,659].
Working-image sizes (10.1): 1536×2048 ×68; the remaining 28 (top ring) range from 1091×1937 to 1154×2048 (e.g. 1152×2048 ×12, 1153×2048 ×6, 1151×2048 ×3).
Pilot (10.2): 4 images, 2 pairs, mapper-cache PASS in all three databases.

## 9. Observations and research findings
- **[V]** Integration preserved the verified correspondences: counts, indices and coordinates read back identically; F transformations are accurate to ~2e-16; the mapper cache reproduces each stored pair's correspondence count.
- **[O]** The SIFT database contains 91 images in connected components but only 168 pairs; the five isolated images (ids 3, 15, 30, 38, 66) cannot be registered from it.
- **[O]** The hybrid database is the largest (10.06 MB) although its pair set equals learned: its keypoint tables contain both detectors' features, of which only those referenced by the 29 SIFT pairs plus the learned pairs matter.
- **[I]** The camera setup leaves intrinsics essentially unconstrained: each image has its own focal length; at Level 12, per-camera normalised focal lengths range from 0.76 to 1.84 (see Level 12), compared with the 1.2 prior — evidence that the provisional-intrinsics assumption matters.
- **Successful technical integration ≠ scientific improvement:** this level shows the three inputs are well-formed COLMAP databases; it says nothing about reconstruction quality.

## 10. Output artifacts and downstream dependencies
| Artifact | Location | Used by |
|---|---|---|
| Three databases | `runs/colmap-db-full-20261218-220816-896611/{sift_baseline,learned_baseline,hybrid}.sqlite` (SHA-256 SIFT `0b79fdab…4048`, learned `823cda2e…b1bb1`, hybrid `c032b941…`) | **Level 11** (copied to working databases; originals preserved) |
| Import plan, summary | `import_plan.json` (138 KB), `summary.json` | audit |
| Input run | `runs/colmap-inputs-20261218-215119-108922` (`compatibility.sqlite`, `sqlite_schema.json`, `pycolmap_api.json`, `image_inventory.json`, help texts) | writers |
| Pilot | `runs/colmap-db-pilot-20261218-220406-263859` | 10.3 consistency check |
| Audit | `runs/colmap-db-audit-20261218-221637-654399/summary.json` (SHA-256 `a883538e…fb42`) | Level 11 pins |
`-shm`/`-wal` auxiliary files are present but empty (WAL size 0) and rejected as stable artifacts by the audit.

## 11. Verification and checkpoint status
- Pinned summaries and writer source PASS; originals 96 images/masks, 192 feature archives, 96 layouts; recovery partition PASS; SQLite integrity PASS (all three); F, indices and graph topology PASS; pilot subset consistency PASS (`docs/LEVEL_10_RUN.md`).
- Compatibility test in 10.1 used an **empty** database only; population was tested at 10.2/10.3.
- `LEVEL_10_RUN.md` has no summary SHA for the full run (it appears in the audit as `c5173fd4…73fd0`); `LEVEL_10_HANDOFF.md` is largely a Level 9 re-paste.

## 12. Challenges and limitations
1. **Provisional intrinsics:** `f = 1.2·max(w,h)`, centred principal point, per-image cameras; no calibration or EXIF; possible crops (11 size combinations).
2. **Detector-track fragmentation** in the hybrid database (no association of SIFT and SuperPoint features).
3. **UNCALIBRATED configuration only; no E/H stored**; relative poses must be re-derived by the mapper from the provisional cameras.
4. **No raw matches/descriptors** in the databases: COLMAP-side verification, re-matching, or inspection tools relying on them are not available.
5. **Graph connectivity** of the written pairs does not guarantee successful SfM.
6. **Hard-coded expectations:** the full writer embeds expected totals for the Buddha exports (not reusable for other data).
7. **10.1 compatibility test used an empty database;** COLMAP's own GUI/tools were not used to inspect the populated databases (only PyCOLMAP and SQLite).
8. Coordinates, masks and matches remain provisional (mask approval pending).

## 13. Viva questions
1. **What is COLMAP's database and which tables did you populate?** An SQLite file storing cameras, images, keypoints, descriptors, matches and two-view geometries (plus rig/frame tables in COLMAP 4.x); Aakriti fills cameras, rigs, frames, images, keypoints and two-view geometries, and leaves descriptors and matches empty.
2. **Why not import descriptors and raw matches?** The mapper only needs verified inlier matches and keypoints; matching and verification were already done externally, and descriptors differ in dimension (128 vs 256) so a single hybrid descriptor table would be ill-defined.
3. **How are correspondences represented?** As pairs of row indices into each image's keypoint table (uint32), stored as the inlier matches of a two-view geometry; the pair is identified by an id formed as \(\text{id}_1\cdot2147483647+\text{id}_2\).
4. **How does the hybrid database keep indices consistent?** SIFT keypoints first, then SuperPoint keypoints offset by the per-image SIFT count; each stored index is validated against the original verified coordinate.
5. **Why add 0.5 to every coordinate?** COLMAP places the origin at the image corner (pixel centres at half-integers) whereas the archives use zero-based pixel indices; \(F\) is transformed as \(T_I^\top F T_I\) to keep \(x_b^\top F x_a=0\).
6. **What camera did you assume and why is it provisional?** One SIMPLE_RADIAL camera per image with \(f=1.2\max(w,h)\), centred principal point and zero distortion, because no calibration or EXIF exists and image sizes vary; the mapper refines focal length and radial coefficient but not the principal point.
7. **What does configuration UNCALIBRATED mean?** The pair has an \(F\) and inlier matches but no calibrated essential matrix/homography; appropriate because intrinsics are unknown.
8. **What did you reuse from COLMAP and what did you build?** Reused: the database schema, ID conventions, the `DatabaseCache`/mapper, PyCOLMAP's API. Built: the entire translation layer — coordinate convention and \(F\) transformation, per-detector and unified layouts, index validation, three-database construction, read-back and independent audits.
9. **How was the integration verified?** Hash pinning, SQLite integrity, read-back of keypoints and geometries, mapper-cache correspondence counts, graph topology versus Level 9, pilot consistency, and an independent audit of F, indices and provenance.
10. **Does a connected database graph guarantee a good reconstruction?** No; SIFT's database graph has 7 components, and even connected graphs may fragment tracks or fail to initialise.
11. **What limits the hybrid database?** No cross-detector association (possible track fragmentation) and the same provisional intrinsics as the baselines.

## 14. Evidence references
`scripts/{verify_level10_inputs,run_level10_database_pilot,run_level10_database_full,verify_level10_checkpoint}.py` (writer code read); `docs/LEVEL_10.md`, `LEVEL_10_RUN.md`, `LEVEL_10_HANDOFF.md`, `STATUS.md` (Level 10 Checkpoint); `runs/colmap-{inputs-20261218-215119-108922, db-pilot-20261218-220406-263859, db-full-20261218-220816-896611, db-audit-20261218-221637-654399}` (summaries read; databases not opened); `docs/LEVEL_9_RULES.md` (integration design); `defense/PROJECT_AUDIT.md`, `defense/02_IMPLEMENTATION_MAP.md`.
