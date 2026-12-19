# Level 4 — SIFT Feature Extraction (classical branch)

Status: **IMPLEMENTED — technical PASS (independent local checkpoint recorded); overlay visual approval NOT VERIFIED; mask review PENDING.**
Object/session: Buddha-S01, 96 images (35 bottom / 33 mid / 28 top).
Evidence tags: **[R]** read from a run file in this task, **[D]** from `docs/`/`STATUS.md`, **[C]** calculated here from recorded values (formula given), **[I]** interpretation, **n/a** not recorded.
Scope of this note: what was actually implemented and executed. Theory is labelled as background (§3.1); the project did **not** implement SIFT itself — it calls OpenCV.

## 1. Objective and role in the pipeline
Produce classical local features (keypoints + 128-d descriptors) for every working image, restricted to the Buddha foreground, as the **classical branch** of the two-branch design. Outputs feed Level 6 (classical matching), Level 8 (feature-support and boundary statistics) and Level 10 (SIFT keypoints written into the COLMAP databases). Level 4 performs no matching, pose estimation or reconstruction.

## 2. Input data and preceding dependencies
| Input | Detail | Source |
|---|---|---|
| Working images | 96 PNG, `data/processed/preprocessing-20261218-100156-108340/Buddha/{bottom,mid,top}` (long edge ≤ 2048 px, Lanczos) | Level 1 |
| Foreground masks | 96 binary masks (0/255) from `masking-full-u2net-20261218-145549-645721`, **provisional** (46 flagged, none individually approved) | Level 2 |
| Pinned input manifest | `runs/pairing-inputs-20261218-161151-801359/input_manifest.csv`, SHA-256 `d14ed105…2204` | Level 3 |
| Candidate pairs | 934 candidate / 3,626 recovery (do **not** limit per-image extraction) | Level 3 |

## 3. Algorithmic and mathematical foundations
### 3.1 SIFT background (standard theory, implemented inside OpenCV)
1. **Scale space.** \(L(x,y,\sigma)=G(x,y,\sigma)*I(x,y)\), with \(G=\frac{1}{2\pi\sigma^2}e^{-(x^2+y^2)/2\sigma^2}\). Scales within an octave are \(\sigma_s=\sigma_0 k^s\), \(k=2^{1/n}\) with \(n=\) `nOctaveLayers` (here 3); the image is halved between octaves.
2. **Difference of Gaussians.** \(D(x,y,\sigma)=L(x,y,k\sigma)-L(x,y,\sigma)\approx(k-1)\sigma^2\nabla^2G*I\), a cheap approximation to the scale-normalised Laplacian.
3. **Extrema detection.** A sample is a candidate if it is larger/smaller than its 26 neighbours (8 in its own scale, 9 above, 9 below).
4. **Localisation and rejection.** A quadratic fit refines position/scale; low-contrast candidates are discarded (`contrastThreshold`, 0.04 here, which OpenCV scales by the number of layers); edge-like responses are discarded using the Hessian ratio \(\mathrm{tr}(H)^2/\det(H)<(r+1)^2/r\) with \(r=\)`edgeThreshold`=10.
5. **Orientation.** A gradient-orientation histogram (36 bins, Gaussian-weighted) around the keypoint gives a dominant angle; secondary peaks (≥80 % of the maximum) create additional keypoints at the same location.
6. **Descriptor.** In the orientation-normalised, scale-normalised patch, gradients are accumulated into a 4×4 grid of cells × 8 orientation bins = **128 dimensions**, normalised (with clipping) for partial illumination invariance.
7. **Invariances.** Scale and rotation invariance come from steps 1–3 and 5; invariance to monotonic illumination change is partial (step 6). SIFT is **not** invariant to large perspective/affine change or to specular changes — relevant for the shiny gold statue.

### 3.2 What is project-specific (not part of SIFT)
Foreground mask passed to the detector; additional keypoint-centre check; response-ranked cap at 4,096; boundary-risk and grid-coverage diagnostics; NPZ archive layout; hash/provenance checks.

## 4. Actual implementation workflow (`scripts/run_sift_features.py`)
1. Verify the pinned input manifest, image/mask hashes, image/mask grid equality and binary mask values; set OpenCV to 4 threads and **disable OpenCL**.
2. Read each working PNG in colour, convert to grayscale with `cv2.cvtColor(BGR2GRAY)`.
3. `sift.detectAndCompute(gray, mask)` — the foreground mask is passed to OpenCV, so detection is restricted to mask-valued pixels; the real pixels (not a blacked-out background) are used, avoiding artificial mask-edge features.
4. Round each keypoint centre to the nearest pixel (`floor(x+0.5)`) and keep it only if the mask is 255 there.
5. Sort the eligible keypoints by **descending response** (ties by index) and keep at most **4,096** (`MAX_FEATURES`).
6. Compute diagnostics: exact Euclidean distance to the mask boundary (distance transform on a zero-padded mask so image borders count as background), **boundary-risk** flag when distance ≤ 5.3 × keypoint size + 1 px, and an 8×8 **grid coverage** (occupied cells / cells containing foreground).
7. Save one compressed NPZ per image, an overlay JPG, `feature_manifest.csv`, `parameters.json`, `summary.json`.

## 5. Scripts and source modules
| File | Responsibility |
|---|---|
| `scripts/run_sift_features.py` | Whole Level 4 extraction (no `src/` module; no pilot mode) |
| `scripts/verify_level2_checkpoint.py` | Re-used path-safety / hash helpers |
| `scripts/verify_level4_checkpoint.py` | Independent audit: finds the run by its recorded digests, rechecks per-view hashes, foreground membership, descriptor integrity, coverage, boundary flags, recomputes aggregates; writes `docs/LEVEL_4_RUN.md` |
| `scripts/verify_level4_checkpoint.py.bak` | Obsolete untracked earlier verifier (reads keys that do not exist in `parameters.json`) |

## 6. Parameters and documented rationale
| Parameter | Value | Rationale in the repository |
|---|---|---|
| OpenCV / NumPy | 4.11.0 / 1.26.4 | environment pin |
| `nfeatures` | 0 (no OpenCV cap) | cap applied afterwards by response and foreground filtering (`LEVEL_4.md`) |
| `nOctaveLayers` | 3 | OpenCV default; not separately justified |
| `contrastThreshold` | 0.04 | OpenCV default; not separately justified |
| `edgeThreshold` | 10 | OpenCV default; not separately justified |
| `sigma` | 1.6 | OpenCV default; not separately justified |
| `enable_precise_upscale` | not set (OpenCV default) | `LEVEL_4.md` says "disabled"; the script does not set it explicitly |
| Cap (`MAX_FEATURES`) | 4,096 | "bounds later matching cost" (`LEVEL_4.md`); the specific value is not further justified |
| Weak-image threshold | < 100 retained features | stated, not justified |
| Boundary radius | ≤ 5.3 × size + 1 px | "heuristic, not a measurement of contamination"; the factor 5.3 is **not** in `parameters.json` (hard-coded in script and verifier) and its origin is not documented |
| Grid | 8 × 8 | not justified |
| Threads | 4, OpenCL off | stated, no reason recorded |
| Coordinates | working-PNG pixels, zero-based x/y | — |

## 7. Experimental results (run `sift-features-20261218-170559-065929`)
| Quantity | Value | Source |
|---|---|---|
| Images processed / failed | 96 / 0 | `summary.json` [R] |
| Detected = eligible (inside mask) | 662,773 | sum of `detected`/`eligible` in `feature_manifest.csv` [C] |
| Retained (after 4,096 cap) | **371,946** | summary [R]; 56.1 % of eligible [C = 371,946/662,773] |
| Retained per image min / median / max | 2,034 / 4,096 / 4,096 | [R] |
| Images at the cap | 72 of 96 | count of `retained = 4096` in manifest [C] |
| Per ring: images / eligible / retained / mean kept / at cap | bottom 35 / 325,416 / 143,360 / 4,096.0 / 35; mid 33 / 153,167 / 121,500 / 3,681.8 / 18; top 28 / 184,190 / 107,086 / 3,824.5 / 19 | manifest [C] |
| Median 8×8 foreground-grid coverage | 94.8043 % (mean per ring: bottom 0.9284, mid 0.9429, top 0.9488) | [R]/[C] |
| Boundary-risk features | 30,433 = 8.182102 % | manifest sum [C]; matches the checkpoint's 8.182102 % (the run `summary.json` stores 8.18) |
| Weak / zero-feature images | 0 / 0 | [R] |
| Extraction time (sum over images) | 66.869 s (≈0.70 s per image [C]) | [R] |
| Total elapsed | 132.159 s | [R] |
| Descriptor | 128-d float32 | [D] |
| Archive size | 63 MB for 96 NPZ | file listing |

## 8. Observations and research findings
- **[O]** Every bottom-ring image reaches the 4,096 cap (35/35) and the bottom ring has by far the most eligible keypoints (325,416 vs 153,167 mid), so the cap discards 55.9 % of the bottom ring's eligible keypoints (1 − 143,360/325,416 [C]). The surplus is dropped by response rank, not by spatial balance. [I] A cap at 4,096 may therefore affect bottom-ring images more than others; no experiment tested a different cap.
- **[O]** Coverage is high (median 94.8 %), but coverage measures occupied foreground-containing grid cells, not surface completeness or uniform density.
- **[O, one image]** In the viewed overlay of MID-017 (`overlays/MID-017.jpg`, preview-size) SIFT keypoints appear concentrated on the head curls and high-contrast edges and sparse on smooth gold regions (visual inspection of a single image only).
- **[I]** The median at the cap suggests detection saturation; the mask-restricted detector still finds more features than the cap allows in most views.
- **[O]** Level 5 comparison: SIFT retains 9.7 % more keypoints (371,946 vs 339,043) but takes 4.40× longer in extraction (66.869 s CPU vs 15.1914 s GPU; **not** a controlled benchmark).

## 9. Output artifacts and downstream dependencies
| Artifact | Location | Content | Used by |
|---|---|---|---|
| Feature archives | `runs/sift-features-20261218-170559-065929/features/<ID>.npz` (96) | `xy` (N,2), `descriptors` (N,128) float32, `size`, `angle`, `response`, `octave`, `class_id`, `boundary_distance_px`, `boundary_risk`, `image_size_wh` (per `LEVEL_4.md`) | L6 matching, L8, L10 |
| Manifest | `feature_manifest.csv` (96 rows: `detected, eligible, retained, weak, boundary_risk_count, grid_coverage, seconds, feature_file, feature_sha256, mask_review_flags`) | per-image statistics/hashes | L6 (path + hash check) |
| Overlays | `overlays/*.jpg` (96) | keypoints (lower-risk vs flagged), mask outline | visual review only |
| Parameters | `parameters.json` (SHA-256 `10e6543f…8ad1`), `summary.json` | settings/provenance | audit |

## 10. Verification and checkpoint status
- Independent checkpoint (`docs/LEVEL_4_RUN.md`): technical output integrity **PASS** — 96 images / 96 NPZ / 96 decodable overlays; keypoints 371,946; boundary risk 8.182102 %; extractor SHA-256 `495d9ac5…09fb`; feature-manifest SHA-256 `ca579d36…99f5`.
- Mask review: PENDING. Overlay visual approval: NOT VERIFIED. Geometric verification: NOT_RUN at this level.
- The Level 6 input audit independently re-checks the extractor hash (recorded = current).
- **Doc inconsistency:** `docs/LEVEL_4.md` still states "independent local checkpoint pending / run directory to be resolved" although `LEVEL_4_RUN.md` records PASS; it also cites a user-supplied `summary(3).json` whose field names differ from the script.

## 11. Challenges and limitations
1. Foreground masks are provisional; mask errors directly change which keypoints exist.
2. SIFT descriptors are computed from the full image, so descriptor neighbourhoods near the mask boundary can include background; the boundary-risk flag (8.18 %) is a heuristic and features are not removed on that basis.
3. Cap at 4,096 by response removes features without regard to spatial distribution (§8).
4. No pilot and no repeat run; reproducibility of SIFT extraction is untested (OpenCV SIFT is deterministic for fixed input/version, but this was not verified here).
5. Strong specular highlights on the gold surface and smooth regions are expected to limit repeatable detections (not measured).
6. Feature counts and coverage do not establish matching accuracy, camera registration or 3D quality.
7. No separate audit run directory exists for Level 4 (only the doc/record).

## 12. Viva questions
1. **Why SIFT as the classical branch?** It provides scale- and rotation-tolerant local features and is the standard baseline in COLMAP-style pipelines, giving a reproducible comparison for the learned branch.
2. **Did you implement SIFT?** No. The project calls OpenCV's `cv2.SIFT_create`; project code adds mask handling, ranking/cap, diagnostics and archives.
3. **How does SIFT achieve scale invariance?** It searches for extrema of the difference-of-Gaussians across a Gaussian scale-space pyramid, so each keypoint carries the scale at which it is stable; the descriptor patch is sampled at that scale.
4. **How is rotation invariance obtained?** A dominant gradient orientation is assigned to each keypoint and the descriptor is computed relative to it.
5. **Why use masks, and why pass them to the detector instead of blacking out the background?** The statue rotated against a fixed backdrop, so background matches would support the wrong motion; blacking out would create artificial edges that produce spurious features.
6. **What does the 128-d descriptor encode?** A 4×4 spatial grid of 8-bin gradient-orientation histograms around the keypoint, normalised — not a 3D point or coordinate.
7. **Why a cap of 4,096 and what is its cost?** It bounds matching cost; it was reached in 72/96 images (all 35 bottom images) and discards low-response features regardless of spatial distribution; its value is not otherwise justified.
8. **What does the boundary-risk number mean?** 8.18 % of retained keypoints lie within 5.3×size+1 px of the mask boundary, so their descriptor windows may include background; it is a diagnostic, not a measured contamination.
9. **Does a high feature count prove good reconstruction?** No; features must be matched, geometrically verified and registered (Levels 6–11); SIFT later registered only 20 of 96 images.
10. **Can you state SIFT's accuracy from Level 4?** No; Level 4 measures extraction integrity and distribution only.

## 13. Evidence references
`scripts/run_sift_features.py`, `scripts/verify_level4_checkpoint.py`; `docs/LEVEL_4.md`, `docs/LEVEL_4_RUN.md`, `STATUS.md` (Level 4 Checkpoint); `runs/sift-features-20261218-170559-065929/{summary.json, parameters.json, feature_manifest.csv}` ([R] per-ring figures computed from `feature_manifest.csv`); input manifest `runs/pairing-inputs-20261218-161151-801359/input_manifest.csv`; `defense/PROJECT_AUDIT.md` (Level 4); `defense/06_FIGURE_CATALOG.md` (F-05).
