# Level 5 — SuperPoint Feature Extraction (learned branch)

Status: **IMPLEMENTED — technical PASS (independent checkpoint); overlay visual approval PENDING; mask review PENDING.**
**Pretrained inference only. No model was trained, fine-tuned or modified in this project.** SuperPoint (DeTone, Malisiewicz, Rabinovich, 2018) and its weights are third-party; the project runs the pretrained network as packaged in the `lightglue` library (pinned revision `5a650c444718caffc2669dc0094cde908f42dd73`).
Evidence tags: **[R]** read from run files in this task, **[D]** documented in `docs/`/`STATUS.md`, **[C]** calculated here, **[I]** interpretation, **n/a** not recorded.

## 1. Objective and role in the pipeline
Provide the learned feature branch on the identical 96 images, masks and coordinate system used by Level 4, keeping SIFT and SuperPoint features separate. Outputs feed Level 6 (LightGlue matching), Level 8 and Level 10 (SuperPoint keypoints in the learned and hybrid COLMAP databases).

## 2. Input data and preceding dependencies
Same inputs as Level 4: 96 working PNGs, 96 provisional masks, pinned input manifest `runs/pairing-inputs-20261218-161151-801359/input_manifest.csv` (SHA-256 `d14ed105…2204`). Level 4 outputs are not consumed, but the verifier re-checks all 96 SIFT archives to ensure they were left unchanged. Environment: PyTorch 2.9.1+cu126, CUDA 12.6, RTX 4050 Laptop GPU.

## 3. Algorithmic foundations
### 3.1 Motivation (as documented/background)
Hand-crafted detectors such as SIFT depend on local contrast/blob structure and can fail on smooth, specular or low-texture surfaces; a learned detector/descriptor is trained to produce repeatable interest points and descriptors under photometric and geometric change. In this project the learned branch was added to test whether learned correspondences give stronger geometric support (Levels 6–7).

### 3.2 SuperPoint architecture (verified in the installed `lightglue/superpoint.py`)
- **Shared encoder.** A VGG-style stack: four blocks of two 3×3 convolutions with ReLU; max-pooling (2×2, stride 2) after blocks 1–3, so the feature map is 1/8 of the input resolution.
- **Detector head.** Two convolutions produce 65 channels: 64 = the 8×8 pixel positions inside each cell, 65th = "no interest point" (dustbin). After a channel-wise softmax the dustbin is dropped and the remaining 64 values are reshaped to a full-resolution score map \(s(x,y)\in[0,1]\).
- **Non-maximum suppression.** A \((2r+1)\times(2r+1)\) max-pooling window with \(r=\)`nms_radius` keeps local maxima only (\(r=4\) here).
- **Confidence filtering.** Keep locations with \(s>\)`detection_threshold` (0.0005) and discard a border of `remove_borders` = 4 px.
- **Descriptor head.** Two convolutions give a coarse \(C\times H/8\times W/8\) descriptor map (\(C=256\)), L2-normalised along channels.
- **Descriptor sampling.** Descriptors are sampled at the (sub-pixel) keypoint locations by **bilinear** interpolation (`grid_sample`, `align_corners=True`) and L2-normalised again; the original paper describes bicubic interpolation, the library uses bilinear. Output: keypoints \((x,y)\), scores, 256-d unit-norm descriptors.
- Input: a single grayscale channel in [0,1].

### 3.3 Training
Performed by the original authors/library maintainers (self-supervised on synthetic shapes then homographic adaptation). **Not part of this project.** The weights used: `superpoint_v1.pth`, SHA-256 `52b67086…c40E` (recorded as an observed local file, not a publisher signature).

## 4. Actual implementation workflow (`scripts/run_superpoint_features.py`, `--mode pilot|full`)
1. Verify pinned inputs and file hashes; set deterministic GPU options (seed 42, `cudnn.deterministic`, TF32 disabled); OpenCV 4 threads, OpenCL off.
2. Load the model: `SuperPoint(max_num_keypoints=None, detection_threshold=0.0005, nms_radius=4, remove_borders=4).eval().to("cuda:0")`.
3. For each image: BGR→gray (`cv2.cvtColor`), scale to [0,1], tensor on GPU, `model.extract(tensor, resize=None)` under `torch.inference_mode()` — **full resolution, no resizing**; time the call and record peak allocated GPU memory.
4. Validate shapes, finiteness, and that descriptors have unit norm.
5. **Foreground filtering after detection:** keep keypoints whose rounded centre lies where the mask is 255 (SuperPoint sees the whole image; unlike Level 4 the mask is not passed to the detector).
6. Sort eligible keypoints by descending detection score (stable) and keep the first **4,096**.
7. Compute diagnostics: distance to mask boundary (padded Euclidean distance transform), **boundary-risk** when distance ≤ **32 px**, 8×8 foreground-grid coverage, weak-image test (< 100 features).
8. Save NPZ (`xy`, `descriptors` (N,256) float32, `keypoint_scores`, `boundary_distance_px`, `boundary_risk`, `image_size_wh`), overlay JPG, manifest, parameters, summary.

## 5. Scripts and source modules
| File | Responsibility |
|---|---|
| `scripts/run_superpoint_features.py` | Pilot/full extraction (no `src/` module) |
| `scripts/verify_level5_checkpoint.py` | Independent audit: inputs, hashes, dimensions, descriptor norms, foreground membership, boundary/coverage recomputation, aggregates, pilot/full array equality; also re-hashes the 96 SIFT archives (verifier hard-codes the run paths) |
| `lightglue` package (third party) | SuperPoint network and weights loader |

## 6. Parameters and documented rationale
| Parameter | Value | Rationale in the repository |
|---|---|---|
| `descriptor_dim` | 256 | network property |
| `nms_radius` | 4 | equals the LightGlue-package default; no separate justification |
| `detection_threshold` | 0.0005 | equals the package default; no separate justification |
| `remove_borders` | 4 | package default |
| `max_num_keypoints` (network) | None; **cap applied afterwards: 4,096** | same value as the SIFT cap (`MAX_FEATURES`); the reason is not documented for this branch |
| `resize` | None | native working resolution (documented as a design choice) |
| Boundary-risk distance | 32 px | diagnostic; SIFT uses a different rule (5.3×size+1 px) so the two ratios are **not comparable**; origin of 32 px not documented |
| Grid | 8×8 | as SIFT |
| Weak threshold | < 100 | as SIFT |
| Determinism | seed 42, cuDNN deterministic, TF32 off | recorded in `parameters.json` |
| Device | `cuda:0` (RTX 4050 Laptop, 6141 MiB) | GPU for learned inference |

## 7. Experimental results (full run `superpoint-features-20261218-173738-896445`; pilot `superpoint-pilot-20261218-173521-788846`)
| Quantity | Value | Source |
|---|---|---|
| Images processed / failed | 96 / 0 | summary [R] |
| Detected (whole image) | 417,710 | [R] |
| Inside foreground | 376,396 | [R]; background removed 41,314 = 9.89 % of detected [C] |
| Removed by cap | 37,353 = 9.92 % of foreground keypoints [C = 37,353/376,396] | `docs/LEVEL_5.md` [D] |
| Retained | **339,043** | [R] |
| Retained per image min / median / max | 2,338 / 3,567.5 / 4,096 | [R] |
| Median grid coverage | 100 % | [R] |
| Boundary-risk features | 55,382 = 16.3348 % (32 px rule) | [R] |
| Weak / zero-feature images | 0 / 0 | [R] |
| Extraction time (sum) | 15.1914 s (≈0.158 s/image [C]) | [R] |
| Total elapsed | 91.9105 s | [R] |
| Peak allocated GPU memory | 1,553.3555 MiB | [R] |
| Pilot vs full | 3 images (BOTTOM-018, MID-017, TOP-015): exact array agreement 3/3 | [D] |
| Archive size | 311 MB for 96 NPZ | listing |

### Comparison with SIFT (Level 4)
| | SIFT | SuperPoint | Note |
|---|---:|---:|---|
| Retained keypoints | 371,946 | 339,043 | ratio 0.9115 [C] |
| Retained per image min/median/max | 2,034 / 4,096 / 4,096 | 2,338 / 3,567.5 / 4,096 | |
| Median grid coverage | 94.80 % | 100 % | |
| Boundary-risk share | 8.18 % | 16.33 % | different definitions — not comparable |
| Extraction time | 66.869 s (CPU) | 15.1914 s (GPU) | 4.40× [C]; not controlled benchmark |
| Where the mask acts | passed to the detector + centre check | centre check after whole-image detection | |
| Descriptor | 128-d float32 | 256-d float32 (unit norm) | |

## 8. Observations and research findings
- **[O]** SuperPoint keypoint counts are less saturated than SIFT's (median 3,567.5 vs 4,096), and its minimum (2,338) is higher than SIFT's (2,034).
- **[O]** About 10 % of detections fall in the background and are removed; a further ~10 % of in-foreground detections are dropped by the cap.
- **[O, one image]** In the viewed full-resolution overlay of MID-017, SuperPoint keypoints appear spread more evenly over the body, pedestal and smooth gold areas than SIFT's, including the garment and base; they also run along the silhouette (visual inspection of one image only; no spatial-statistics comparison was run).
- **[I]** The higher boundary-risk share (16.3 %) partly reflects the larger distance threshold (32 px vs ~5×size), so it cannot be used to claim SuperPoint is more affected by background.
- **[O]** Feature counts say nothing about matchability; the learned branch's value is judged at Levels 6–7 and 11–12.

## 9. Output artifacts and downstream dependencies
| Artifact | Location | Use |
|---|---|---|
| Feature archives (96) | `runs/superpoint-features-20261218-173738-896445/features/<ID>.npz` | L6 LightGlue input (keypoints `xy`, descriptors, image size), L8, L10 |
| Manifest | `feature_manifest.csv` (input-manifest columns + extraction fields: detected, foreground, retained, background_removed, cap_removed, extraction_seconds, peak_gpu_mib, grid_coverage, boundary_risk_count/ratio, mean/median detection score, weak_features, feature_path, feature_sha256, overlay_sha256, status) | path + hash checks |
| Comparison table | `sift_comparison.csv` (96 rows) | documentation |
| Overlays | `overlays/*.jpg` (96) | visual review |
| Pilot | `runs/superpoint-pilot-…/` (3 images) | pilot/full agreement |
| Parameters/summary | `parameters.json` (SHA-256 `5ab9e99e…0533`), `summary.json` | audit |

## 10. Verification and checkpoint status
- Independent audit **PASS**: 96 SuperPoint and 96 SIFT archives, 96 overlays decoded, descriptor dimension/normalisation, foreground membership, boundary distances and grid coverage recomputed, pilot/full exact agreement 3/3 (`docs/LEVEL_5.md`, `checkpoint.json` in the run).
- Hashes recorded: manifest `6b16a043…b037`, parameters `5ab9e99e…0533`, extractor `ba8959dc…9787`; weights SHA-256 as above.
- Overlay visual approval PENDING; mask review PENDING; geometric verification NOT_RUN at this level.
- **History:** the first audit wrongly assumed identical SIFT/SuperPoint manifest schemas; the verifier was corrected and passed without re-extraction.

## 11. Challenges and limitations
1. Pretrained weights were trained on natural/synthetic data unrelated to cultural artefacts; behaviour on the shiny gold surface was not separately evaluated.
2. Mask provisional; SuperPoint also detects on background and the filter is applied afterwards (descriptor receptive fields near the boundary may include background).
3. The cap at 4,096 ranks by detection score, ignoring spatial distribution.
4. Boundary-risk statistics differ in definition between detectors.
5. Repeatability tested only on 3 pilot images (array equality, same machine).
6. GPU/CPU timing comparison is not hardware-controlled; peak-allocated memory is PyTorch's measure.
7. The installed library uses bilinear (not bicubic) descriptor sampling relative to the original paper — a library property, not a project choice.
8. No separate audit run directory (verification recorded in `checkpoint.json` and docs).

## 12. Viva questions
1. **Did you train SuperPoint?** No. Pretrained SuperPoint (`superpoint_v1.pth`) is used for inference only; training was done by its authors.
2. **How does SuperPoint produce keypoints?** A shared convolutional encoder reduces the image to 1/8 resolution; the detector head predicts, per 8×8 cell, a 65-way softmax (64 pixel positions + no-point); dropping the dustbin and reshaping gives a full-resolution heat map, then NMS and a threshold.
3. **How are descriptors computed?** A second head outputs a 256-d map at 1/8 resolution; descriptors are interpolated at keypoint locations (bilinear in this implementation) and L2-normalised.
4. **What do NMS radius 4 and threshold 0.0005 control?** NMS removes non-maximal neighbours within 4 px; the very low threshold keeps weak detections, so the project's 4,096 cap (by score) limits the count in the images that exceed it (the maximum is 4,096, the median 3,567.5, so it is not reached in every image). Both are library defaults.
5. **Why is the mask applied after detection here, and before in SIFT?** SuperPoint is run on the whole image (network input), then keypoints are filtered by their centre; SIFT accepts a mask argument in OpenCV so detection is restricted at source.
6. **Why not resize the images?** Resizing was disabled so that keypoint coordinates remain in working-image pixels for matching and COLMAP; the network handled the 1536×2048 input directly (peak GPU 1.55 GiB).
7. **Is SuperPoint's higher boundary-risk percentage a worse result?** Not necessarily; the thresholds differ (32 px vs 5.3×size+1 px) so the numbers are not comparable.
8. **What does matching 'learned vs classical' require beyond this level?** Matching (L6), geometric verification (L7), and reconstruction (L11); feature count/coverage alone do not decide quality.
9. **Is the extraction deterministic?** Seeds and deterministic cuDNN were set and pilot/full arrays matched exactly on 3 images on the same GPU; cross-hardware reproducibility was not tested.
10. **What is the key caveat of the 4.4× speed-up over SIFT?** SIFT ran on CPU (4 threads) and SuperPoint on GPU; it is not a controlled benchmark.

## 13. Evidence references
`scripts/run_superpoint_features.py`, `scripts/verify_level5_checkpoint.py`; `.venv/Lib/site-packages/lightglue/superpoint.py` (architecture, defaults); `docs/LEVEL_5.md`, `docs/LEVEL_5_RUN.md`, `STATUS.md` (Level 5 Checkpoint); `runs/superpoint-features-20261218-173738-896445/{summary.json, parameters.json, feature_manifest.csv, sift_comparison.csv}`; `runs/superpoint-pilot-20261218-173521-788846`; `docs/ENVIRONMENT.md` (weights hashes); `defense/PROJECT_AUDIT.md` (Level 5); `defense/06_FIGURE_CATALOG.md` (F-05).
