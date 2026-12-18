# Aakriti — Level 2: Background segmentation and masking

**Date:** 18 December 2026
**Object:** Buddha, session Buddha-S01
**Checkpoint:** Full dataset masking generated; provisionally usable for the prototype. Individual mask approval remains pending.

## 1. Objective and rationale

The statue was rotated against a mostly stationary red backdrop. Standard structure-from-motion assumes a static scene; matches on the stationary backdrop can describe motion inconsistent with the statue. We therefore restrict feature matching to visible Buddha pixels. The masks must have the same orientation and pixel dimensions as the 96 verified Level 1 working PNGs. Original photographs and working RGB images are not overwritten.

Inputs: 35 bottom, 33 mid and 28 top images (maximum working dimension 2048 px); verified Level 1 SQLite catalog. Exact camera angles, calibration and capture times are unavailable. Some source images may be cropped.

## 2. Method development

| Method | What was implemented and observed | Decision |
|---|---|---|
| GrabCut | Twelve-view pilot, operator-drawn boxes, foreground/background segmentation with recorded prompts. Corrected pilot used for comparisons. | Retain as classical comparison; not selected for full dataset. |
| SAM ViT-B | Same twelve views and stored boxes. Several box-only results retained backdrop or excluded parts of Buddha in visual comparison. | Not selected for this dataset configuration. |
| SAM with box and point prompts | Prepared automatic positive/negative point hypothesis code. No verified output supplied. | Unevaluated; do not report performance. |
| Rembg U²-Net | Same twelve pilot images, automatic learned segmentation. Visual review showed promising object preservation, including challenging box-only SAM examples. | Selected provisionally for the full Buddha dataset, not proven generally superior. |
| Full Rembg run | Independently processed all 96 views, including the 12 pilot views; saved diagnostic scores, masks, overlays and quality records. | Proceed with provisional masks; keep all review flags. |

No ground-truth annotation set or quantitative accuracy comparison was available; these are qualitative model-selection observations.

## 3. Final configuration and reproducibility

- Selected model: pretrained U²-Net via Rembg; source baseline pins Rembg 2.0.77 with CPU ONNX Runtime, in a separate environment at `C:\FINAL_YEAR_PROJECT\Tools\rembg-venv`.
- Source implementation explicitly passes `providers=["CPUExecutionProvider"]` and checks the active provider. This explains CPU usage; it is not evidence of RTX 4050 malfunction.
- Pilot source default threshold is 128 on uint8 grayscale scores. The full runner requires the same pilot configuration, checkpoint and package versions. Confirm exact run settings in local `run.json` and `worker_run.json`.
- Binary mask: M(x,y) = 255 if score(x,y) >= threshold; otherwise 0. White = object; black = excluded background.
- No alpha matting, artificial background replacement, automatic erosion, component removal or hole filling. Scores are not calibrated probabilities.
- Full runner validates catalog/image hashes, source IDs, exact pixel grid, score-to-binary threshold consistency and pilot reproducibility. It records run provenance rather than changing the Level 1 catalog.
- Foreground quality metrics use masked interior pixels (including Laplacian variance for sharpness), avoiding artificial background edges. They remain provisional if a mask changes.

### Implementation files

| File | Responsibility |
|---|---|
| `src/aakriti/segmentation_grabcut.py` | Classical segmentation, mask diagnostics, overlays |
| `scripts/run_grabcut_pilot.py` | Twelve-view GrabCut experiment |
| `src/aakriti/segmentation_sam.py` | SAM predictor and box interface |
| `scripts/run_sam_pilot.py` | Paired box-only SAM experiment |
| `src/aakriti/segmentation_prompts.py` | Automatic point hypotheses |
| `scripts/run_sam_refinement.py` | Prepared box-plus-point SAM experiment |
| `src/aakriti/segmentation_rembg.py` | Isolated CPU Rembg inference and thresholding |
| `scripts/run_rembg_worker.py` | Inference subprocess and checkpoint/package provenance |
| `scripts/run_rembg_pilot.py` | Matched twelve-input Rembg pilot |
| `src/aakriti/mask_dataset.py` | Catalog-linked inputs and foreground QA |
| `scripts/run_rembg_dataset.py` | Full 96-image run and review reports |

## 4. Observed full-dataset results

Source: user-supplied full-run `summary.json` and bottom/mid/top mask overview sheets, 18 December 2026. No individual masks or full-run manifest were transferred for this documentation.

| Metric | Observed result |
|---|---:|
| Masks generated | 96 / 96 |
| Bottom / mid / top | 35 / 33 / 28 |
| Degenerate masks | 0 |
| Foreground quality records | 96 |
| Images flagged for review | 46 / 96 (47.9%) |
| Foreground touches image border | 38 |
| Multiple components | 12 |
| Coverage outside observed pilot range | 3 |
| Foreground coverage min / median / max (%) | 22.85 / 37.29 / 52.63 |
| Foreground Laplacian variance min / median / max | 56.49 / 215.38 / 689.57 |
| Pilot masks regenerated pixel-identically | 12 / 12 |
| Minimum repeated-pilot mask IoU | 1.000 |
| Mean model inference seconds per image | 0.93746 |
| Approximate combined model inference | 90.0 s (excludes model loading and other pipeline work) |
| Automatically rejected | 0 |
| Run-reported visual approval status | PENDING |

Flags are not disjoint; 38 + 12 + 3 = 53 flag occurrences across 46 images. IoU(A,B) = |A ∩ B| / |A ∪ B|. Here A and B are repeat predictions, not ground truth. Perfect repeat IoU therefore establishes agreement on repeated inputs, not segmentation accuracy.

## 5. Visual review and limitations

All three overview sheets were examined. The head ornament, torso, hands and pedestal appear largely retained across the sampled viewpoints at contact-sheet scale. Red overlays on the red original backdrop make subtle leakage or missing edges harder to judge. Several views are tightly framed; a mask cannot reconstruct content outside the captured frame. Inspect border contacts and multiple components at full resolution when needed, especially BOTTOM-003 to 005, BOTTOM-007 to 011, BOTTOM-017, BOTTOM-018, MID-006 and MID-015. The 12 multi-component masks are not necessarily faulty. The reflective gold material and smooth areas may complicate later correspondence and MVS.

**Decision:** Retain all 96 views and provisionally use the generated masks for candidate-pair generation / a first reconstruction attempt, given the defense deadline. Do not mark individual masks as approved or rewrite the original run's PENDING status. A final targeted neutral-background/full-resolution review and production mask acceptance remain outstanding. If geometry reveals leakage or missing features, fix the relevant masks in a new versioned run and repeat dependent stages. This is not proof that SfM or MVS will succeed.

## 6. Output artifacts and checkpoint

The full run resides under `runs/masking-full-u2net-<timestamp>/`:

- `run.json`, `summary.json`, `input_manifest.csv`, `mask_manifest.csv`, `review_queue.csv`
- `worker_request.json`, `worker_run.json`, `worker_results.csv`, `rembg_requirements_snapshot.txt`
- `scores/`, `masks/`, `overlays/`, `review/`, `foreground_quality.jsonl`

Masks mirror the working image paths relative to the configured processed root, with an appended .png extension (e.g. image.png.png). When using COLMAP with a different image root, verify its corresponding mask naming against that root. For SIFT and SuperPoint use the identical frozen foreground support; ensure feature locations lie inside it at the scale of their actual image coordinates. Do not introduce artificial black-background edge features. Apply and verify appropriate masking during dense reconstruction as well.

Run `scripts/verify_level2_checkpoint.py` locally to recheck catalog and run provenance, image/mask identity and grid, binary values and recorded hashes, and produce `docs/LEVEL_2_RUN.md`. This report pins the provisional run for subsequent experiments. Preserve old results; do not commit raw photographs, masks, weights, environments, or databases.

## 7. Viva questions

- Why does our rotating-object capture require background masks? Because static background matches can conflict with the object's relative motion.
- Why use segmentation masks instead of painting out backgrounds? Masks preserve source image geometry and let us constrain feature support explicitly.
- Why choose U²-Net rather than SAM for this run? It was qualitatively more promising on the fixed pilot set and automatic; this does not prove superiority on all objects.
- Why is the mask IoU 1.0 not accuracy? Both masks are outputs of the same model on the same input; no reference ground truth was used.
- Why are 46 flagged images retained? The flags indicate review conditions rather than demonstrated invalidity.
- Why does Rembg run on CPU while SuperPoint uses GPU? The Rembg wrapper explicitly selects CPU ONNX Runtime; SuperPoint uses CUDA-enabled PyTorch.
- Why keep original score maps? They support reproducibility, threshold sensitivity analysis and later review.

## 8. Next module

Level 3: candidate image-pair generation using stable catalog IDs, verified image and provisional mask manifests, ring/order cues, local neighbours, short-range sequences, candidate loop closure and cross-ring retrieval. For 96 views there are 4,560 unordered possibilities; selection aims to retain overlap and graph connectivity. File order is only a hypothesis about capture order. Whole-image dHash is not sufficient evidence of object overlap. Preserve identical candidate manifests for baseline and hybrid branches and evaluate geometric matches later.

## References

- Aakriti project specification, Module 2 and Module 3; mid-term report, sections 4.4.4 and 5.3.
- Rother, Kolmogorov & Blake (2004), GrabCut, DOI: 10.1145/1015706.1015720.
- Kirillov et al. (2023), Segment Anything, arXiv:2304.02643.
- Qin et al. (2020), U²-Net, Pattern Recognition 106, 107404.
- Aakriti Level 2 pilot and full-masking source archives and user-supplied result summary and overview sheets.
