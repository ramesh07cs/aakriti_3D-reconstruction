# Level 2 — Background Segmentation and Masking

Status: **IMPLEMENTED — full 96-mask run generated and technically checked; visual/individual approval PENDING; masks used provisionally.**
Object/session: Buddha-S01 (35 bottom / 33 mid / 28 top).
Evidence tags: **[R]** read from a run file in this task, **[D]** from `docs/`/`STATUS.md`, **[C]** calculated here (formula/source given), **[I]** interpretation, **n/a** not recorded.
**Not claimed:** that any mask was individually approved, or that segmentation accuracy was measured against ground truth — no ground-truth masks exist. Pilot comparisons are qualitative.

## 1. Objective and role in the pipeline
Produce one binary foreground mask per working photograph so that feature extraction, pair similarity, pair-quality statistics and (later) dense reconstruction can be restricted to the statue. Masks feed Level 3 (foreground similarity), Levels 4–5 (keypoint filtering), Level 8 (mask-context features), Level 9 (foreground-occupancy gates) and the Level 14 workspace audit. Original photographs and working PNGs are never altered.

## 2. Problem being addressed
- **Rotating object, static background.** The statue was turned by hand in front of a mostly fixed camera and backdrop. Structure-from-motion assumes a static scene: matches on the backdrop/cloth describe the camera as stationary, i.e. a motion inconsistent with the statue's, and can be geometrically consistent yet wrong (`docs/LEVEL_2.md`, `docs/Aakriti-Handoff.md`).
- **Contamination effects.** Background features also enter pair similarity and dense fusion. Hence the project needs foreground support for both feature branches and, later, for dense reconstruction.
- **No annotation resource.** There is no ground-truth segmentation, so model choice had to rely on a visual pilot.
- **Scene specifics.** The viewed photographs show a gold, reflective statue on a dark-green backdrop and light cloth, with tight framing in many views. (`LEVEL_2.md` calls the backdrop "red"; the viewed contact sheet shows dark green; the red in review sheets is the overlay colour for excluded pixels.)

## 3. Input requirements and dependencies
| Input | Detail |
|---|---|
| Working images | 96 PNG (≤2048 px long edge) from Level 1, validated by catalog SHA-256 |
| Catalog | `data/metadata/catalog-20261218-111125-674518/aakriti.sqlite` (SHA-256 `bbe8447b…a8955`) |
| Weights | `weights/rembg/u2net.onnx` (175,997,641 B; SHA-256 `8d10d2f3…b491`); `weights/sam_vit_b_01ec64.pth` (375,042,383 B; SHA-256 `ec2df627…c912`) |
| Environment | main `.venv` for GrabCut/SAM; **separate** Rembg venv `C:\FINAL_YEAR_PROJECT\Tools\rembg-venv` (Rembg 2.0.77, ONNX Runtime 1.32.0, CPU provider) |
| Hardware | RTX 4050 for SAM; Rembg deliberately on CPU (4 threads) |

## 4. Algorithms and mathematical foundations
### 4.1 GrabCut (Rother, Kolmogorov & Blake, 2004) — classical baseline
Energy \(E(\alpha,k,\theta,z)=U(\alpha,k,\theta,z)+V(\alpha,z)\) over a labelling \(\alpha_n\in\{0,1\}\) (background/foreground). The data term \(U=-\sum_n\log\big(\pi(\alpha_n,k_n)\,p(z_n\mid\alpha_n,k_n,\theta)\big)\) uses a Gaussian mixture (OpenCV: 5 components per class) over pixel colours \(z_n\); the smoothness term \(V=\gamma\sum_{(m,n)\in C}[\alpha_m\ne\alpha_n]\exp(-\beta\|z_m-z_n\|^2)\) penalises label changes between similar neighbours. Iterate: assign each pixel its mixture component, re-estimate the mixtures, minimise \(E\) by graph cut. **Implemented** with `cv2.grabCut(..., GC_INIT_WITH_RECT)`: pixels outside the operator's box are fixed background; the foreground mask = definite + probable foreground; 3 iterations, seed 42. Requires a **hand-drawn box** per image.

### 4.2 Segment Anything (SAM, Kirillov et al., 2023) — promptable model
A ViT image encoder (here ViT-B) produces an image embedding once; a prompt encoder embeds boxes/points; a light mask decoder returns mask(s) and a predicted-IoU score. **Implemented:** box-only prompting (single-mask output) and box + automatic point prompts. Pretrained; no training in the project.

### 4.3 U²-Net (Qin et al., 2020) via Rembg — the selected model
A salient-object-detection network with a **nested U-structure**: each stage is itself a small U-Net ("Residual U-block", RSU), arranged in a six-stage encoder / five-stage decoder with side outputs fused into a final saliency map. Output is a per-pixel foreground probability-like map; Rembg returns it as an 8-bit grayscale **score map**. The project calls `remove(image, only_mask=True, alpha_matting=False, post_process_mask=False)` on the full working image and requires the returned map to match the image grid. Pretrained `u2net.onnx`; no training/fine-tuning. Internal resizing is handled by Rembg and was not recorded.

### 4.4 Mask representation and quality measures
- **Binary mask:** \(M(x,y)=255\) if score \(\ge\) 128, else 0 (white = object); saved as an 8-bit PNG with exactly the working image's width and height. No alpha matting, erosion, component removal or hole filling; scores are **not** calibrated probabilities.
- **Foreground coverage** \(=100\,N_{fg}/(WH)\) %.
- **Connected components:** 8-connectivity (`cv2.connectedComponentsWithStats`); also the share of the largest component.
- **Border contact:** foreground touches the top/bottom/left/right pixel row/column.
- **Near-threshold band:** share of pixels with score in [96, 160] (diagnostic only).
- **Foreground quality:** Laplacian variance, brightness, saturation and contrast computed on the foreground **interior** (so mask edges do not create artificial gradients).
- **IoU (agreement):** \(\mathrm{IoU}(A,B)=|A\cap B|/|A\cup B|\). Here it compares one method with another, or a repeat with its original — **not** with ground truth. Repeat IoU = 1.0 therefore shows determinism only.

## 5. Actual implementation workflow
1. **Pilot set:** 12 views — BOTTOM-005, -015, -020, -027; MID-006, -011, -018, -022; TOP-001, -008, -014, -028 (`runs/segmentation-pilot-20261218-125543-311255/pilot_manifest.csv`). The procedure used to choose them is **not documented** in the repository.
2. **GrabCut pilot** (`run_grabcut_pilot.py`): the operator draws a box on a 760-px preview; boxes are mapped to the full grid and stored in `prompts.json`. Two runs exist: the first box set (`segmentation-grabcut-20261218-130919-589317`) was superseded after a prompt revision (`segmentation-prompt-revision-20261218-133833-2031257`, prompts only), and the corrected boxes were replayed (`segmentation-grabcut-20261218-133834-010358`, used by later comparisons).
3. **SAM pilot** (`run_sam_pilot.py`): the stored boxes prompt SAM ViT-B on GPU, single-mask output (`segmentation-sam-20261218-141035-179166`).
4. **SAM + points** (`run_sam_refinement.py`, `segmentation_prompts.py`): automatic positive/negative point hypotheses from Lab-colour novelty against pixels outside the box (512-px preview, ≤10,000 sampled pixels, 0.4 lightness weight, 5th-nearest-colour distance; one positive point per vertical third, ≤4 negative points) added to the box prompt (`segmentation-sam-points-20261218-142248-854950`).
5. **Rembg pilot** (`run_rembg_pilot.py` + isolated `run_rembg_worker.py`): U²-Net on the same 12 views on CPU (`segmentation-rembg-u2net-20261218-144255-359788`); four-column comparison sheets (original / GrabCut / box-only SAM / Rembg).
6. **Selection:** U²-Net chosen provisionally by qualitative review of the three ring comparison sheets.
7. **Full run** (`run_rembg_dataset.py`): checks catalog/image hashes, requires the pilot's model, threshold and thread settings, runs the worker on all 96 images (including the 12 pilot views, re-tested for pixel-identity), validates that each binary mask equals "score ≥ threshold", computes QA metrics and flags, writes review sheets (`masking-full-u2net-20261218-145549-645721`).
8. **Checkpoint** (`verify_level2_checkpoint.py`): re-validates provenance, image/mask identity, grid, binary values and recorded hashes, and writes `docs/LEVEL_2_RUN.md`.

## 6. Scripts and source modules
| File | Responsibility |
|---|---|
| `src/aakriti/segmentation_grabcut.py` | box validation, preview→full mapping, GrabCut, `describe_mask`, red-tint overlay |
| `scripts/run_grabcut_pilot.py` | 12-view GrabCut pilot, prompt storage/replay (`--prompts`), review sheets |
| `src/aakriti/segmentation_sam.py` | SAM ViT-B predictor wrapper, mask agreement IoU |
| `scripts/run_sam_pilot.py` | box-only SAM pilot |
| `src/aakriti/segmentation_prompts.py` | colour-novelty point generation, prompt-consistency |
| `scripts/run_sam_refinement.py` | box + point SAM experiment |
| `src/aakriti/segmentation_rembg.py` | CPU-only Rembg inference, thresholding (models other than `u2net` — `isnet-general-use`, `birefnet-general(-lite)` — are admitted by the code but **no run of them exists**) |
| `scripts/run_rembg_worker.py` | inference subprocess in the isolated environment, records provenance |
| `scripts/run_rembg_pilot.py` | matched 12-input Rembg pilot and comparison sheets |
| `src/aakriti/mask_dataset.py` | catalog-linked inputs, mask QA flags, foreground quality metrics (`review_status` always PENDING) |
| `scripts/run_rembg_dataset.py` | full 96-image run, reports, review queue |
| `scripts/verify_level2_checkpoint.py` | independent technical checkpoint → `docs/LEVEL_2_RUN.md` |

## 7. Parameters and documented rationale
| Parameter | Value | Rationale in the repository |
|---|---|---|
| GrabCut | rectangle init, 3 iterations, seed 42, preview edge 760 | defaults/recorded; not justified |
| SAM | ViT-B (`sam_vit_b_01ec64.pth`), single-mask output, GPU | "box-only results retained backdrop or excluded parts of Buddha" motivated the point refinement |
| SAM + points | parameters in §5 item 4 | "initial heuristics; no generalisation or pixel-level accuracy claim" (`LEVEL_2_SAM_POINT_REFINEMENT.md`) |
| U²-Net threshold | 128 on uint8 scores | "pilot source default"; no calibration |
| Rembg flags | `only_mask`, no alpha matting, no post-processing | keep raw model output |
| Threads / provider | 4 threads, `CPUExecutionProvider` (explicit) | CPU choice stated; "not evidence of GPU malfunction" |
| Coverage QA bounds | 22.85–49.14 % | min/max foreground % of the **12 Rembg pilot masks** |
| Near-threshold band | scores 96–160 | diagnostic |
| Selection basis | qualitative visual review | no quantitative criterion |
Model choice thus rests on a 12-view visual pilot; the documents state it "does not prove superiority on all objects".

## 8. Experimental results
### 8.1 Pilot (12 views) [R: `segmentation-rembg-u2net-…/results.csv`; D]
| Quantity | Value |
|---|---|
| Rembg pilot | 12/12 complete, 0 degenerate; mean inference 1.004 s/image (CPU) |
| Rembg foreground coverage range | 22.85 % (MID-011) – 49.14 % (TOP-028) |
| IoU Rembg vs GrabCut (per view) | 0.520 (MID-022) … 0.994 (TOP-028); e.g. BOTTOM-015 0.704, MID-011 0.818, TOP-001 0.983 |
| IoU Rembg vs box-only SAM | ≈0.99 on BOTTOM-005, -015, -027, MID-006, -011, TOP-014; 0.763 BOTTOM-020; **≈0** on MID-018 (0.0), MID-022 (0.0), TOP-001 (1.8e-4), TOP-008 (8.4e-5), TOP-028 (1.6e-3) |
| SAM + points (executed) | 12/12 masks generated, status `generated_pending_review`; prompt disagreements 1; some highly fragmented masks (e.g. BOTTOM-015 395 components, 61.5 % coverage; MID-018 6 components) [D]; **no accepted evaluation and not documented as run** |
| GrabCut | 12/12 generated, 0 degenerate; quantitative per-view agreement vs others: see IoU above; two prompt sets |

### 8.2 Full masking (`masking-full-u2net-20261218-145549-645721/summary.json`) [R]
| Quantity | Value |
|---|---|
| Masks generated | 96 (35/33/28); degenerate 0; foreground-quality records 96 |
| Review-flagged | **46 / 96 (47.9 %)** — `review_queue.csv` 46 rows; automatically rejected **0** |
| Flag counts (not disjoint) | border contact 38; multiple components 12; coverage outside pilot range 3 (53 occurrences) |
| Flag combinations [C from `review_queue.csv`] | border only 31; multi-component only 7; multi + border 5; border + coverage 2; coverage only 1 (= 46) |
| Flagged per ring [C] | bottom 25/35 (71 %), mid 16/33 (48 %), top 5/28 (18 %) |
| Foreground coverage min / median / max | 22.85 / 37.29 / 52.63 % |
| Mean coverage per ring [C from `mask_manifest.csv`] | bottom 38.2 %, mid 29.7 %, top 43.9 % |
| Foreground Laplacian variance min / median / max | 56.49 / 215.38 / 689.57 |
| Pilot re-test | 12/12 pixel-identical, minimum repeat IoU 1.000 |
| Mean inference | 0.93746 s/image (≈90 s total [D], excluding model load) |
| `visual_review` | **PENDING** |
Pinned record (`docs/LEVEL_2_RUN.md`): run status `generated_pending_review`; run JSON SHA-256 `4c0969de…6c99`; summary `96cbfc3e…1496`; mask manifest `44b17ff4…5417`; 96 image/mask pairs with matching hashes, dimensions and valid binary values; Rembg 2.0.77, ORT 1.32.0, active provider CPUExecutionProvider.

## 9. Important observations and research findings
- **[O]** The three methods disagree strongly on some views. Rembg and box-only SAM agree (IoU ≈0.99) on most views but are near 0 on five.
- **[O, viewing the four-column sheet for MID-018 and MID-022]** the box-only SAM column appears to tint the *statue* as excluded and leave the backdrop untinted, i.e. SAM's foreground mask looks like the backdrop, which would explain IoU ≈ 0; GrabCut leaves a dark backdrop patch beside the head unexcluded; Rembg excludes the backdrop in all four displayed views. (Visual impression of one ring sheet; no quantitative error analysis.)
- **[O]** Flag rates differ by ring: bottom 71 % vs top 18 %; bottom views are most often tightly framed (border contact). **[I]** The border flag means the statue touches the frame, so a mask cannot recover cut-off parts; it is not by itself an error.
- **[O]** The 12 multi-component masks are "not necessarily faulty"; secondary components may be real details or leakage (unresolved).
- **[O]** Repeatability: 12/12 identical masks — U²-Net CPU inference is deterministic on this setup; this is not accuracy.
- **[O, viewing `overview_mid.jpg`]** at contact-sheet scale the statue is retained in the mid-ring tiles; subtle leakage or missing edges cannot be judged at that scale (documented).
- **[I]** Because masks are only qualitatively checked, errors that are small relative to the contact-sheet scale (edge leakage, lost thin parts, shadow/cloth regions near the base) may still exist; their effect on downstream levels was not measured.
- **Effect on downstream stages:** masks decide which keypoints exist (L4–L5), enter the foreground descriptors for pairing (L3), enter foreground-occupancy gates and boundary-risk features (L8–L9), but were **not applied during dense fusion** (L14), where background contamination around the base is recorded. No ablation with different masks exists.

## 10. Output artifacts and downstream dependencies
| Artifact | Location | Used by |
|---|---|---|
| Masks (96, 8-bit 0/255, same grid as working PNGs; named `<image>.png.png`) | `runs/masking-full-…/masks/preprocessing-…/Buddha/{bottom,mid,top}/` | L3–L5, L8, L14 |
| Score maps (96) | `…/scores/…` | threshold-sensitivity work (not performed) |
| Overlays (96) and review sheets | `…/overlays/`, `…/review/{overview_*, <ring>_01..03}.jpg` | visual review |
| Manifests | `mask_manifest.csv`, `review_queue.csv`, `foreground_quality.jsonl`, `input_manifest.csv` | L3.1 verifier (hash-pinned) |
| Provenance | `run.json`, `summary.json`, `worker_request.json`, `worker_run.json`, `worker_results.csv`, `rembg_requirements_snapshot.txt` | audit |
| Pilot runs | `runs/segmentation-{pilot,grabcut,prompt-revision,sam,sam-points,rembg-u2net}-…` | model-selection evidence |
`data/masks/` is empty: masks live under `runs/` although `config.json` names `data/masks`.

## 11. Verification procedures and checkpoint status
- Technical (`verify_level2_checkpoint.py` → `docs/LEVEL_2_RUN.md`): **PASS** — 96 images/masks with matching hashes, dimensions, valid binary values; flag counts 46 (38/12/3).
- Run-level: `visual_review: PENDING`; **no individual mask approval**; the run's PENDING status is deliberately not rewritten. A neutral-background / full-resolution review and "production" mask acceptance are outstanding.
- Contact sheets were examined qualitatively; the documents suggest inspecting BOTTOM-003 to 005, BOTTOM-007 to 011, BOTTOM-017/018, MID-006, MID-015 at full resolution.
- **Doc inconsistencies:** `docs/LEVEL_2.md`, `LEVEL_2_FULL_MASKING.md` and `STATUS.md` §11 say SAM point refinement "has no verified run result", but its run directory exists with 12 masks and sheets; `LEVEL_2.md` §4 says no individual masks were transferred although they are now local; the "red backdrop" wording conflicts with the viewed photographs; the two GrabCut runs and the prompt-revision run are not distinguished in the docs; `STATUS.md` header is stale.

## 12. Challenges and limitations
1. No ground-truth masks; model choice is visual, on 12 of 96 views, with a pilot selection procedure that is not documented.
2. 46/96 masks flagged, none individually approved; 0 excluded; downstream results are conditional on them.
3. Background leakage and foreground loss were not quantified; the red overlay on a reddish region and contact-sheet scale make subtle errors hard to see.
4. Tight framing/border contact (38 views) limits what any mask can recover.
5. U²-Net is a general salient-object model, not trained for gold statues; reflective, smooth surfaces and shadows were not analysed.
6. Box-based methods (GrabCut, SAM) depend on hand-drawn prompts, so they are not automatic; the SAM-points heuristics assume outside-box pixels are background.
7. SAM point refinement and other Rembg models were not evaluated/run; no accuracy comparison across methods exists.
8. Coverage QA bounds come from only 12 masks (22.85–49.14 %).
9. Rembg runs in an environment outside the repository and outside the lock file.
10. Mask errors propagate silently to similarity (L3), feature selection (L4–L5), selector gates (L9) and possibly the dense cloud; no sensitivity study exists.

## 13. Viva questions
1. **Why do multi-view reconstructions of a rotating object need masks?** A fixed backdrop makes background features consistent with a stationary camera, contradicting the statue's motion; wrong-motion matches would corrupt pose estimation.
2. **Why masks rather than painting the background black?** Masks preserve the original pixel geometry and let feature support be constrained explicitly; blackened backgrounds create artificial edges that generate spurious features.
3. **Explain GrabCut.** It minimises an energy combining a colour Gaussian-mixture data term and an edge-aware smoothness term with iterated graph cuts, initialised from a user box; here 3 iterations and a hand-drawn box.
4. **How does SAM differ, and what did the pilot show?** SAM is a pretrained promptable ViT model returning masks from boxes/points; with box-only prompts it agreed with U²-Net on most views but failed on five (IoU ≈ 0), apparently segmenting the backdrop in some.
5. **Why U²-Net/Rembg?** It is automatic and was qualitatively more promising on the 12-view pilot, including views where box-SAM failed; this does not prove it is better in general.
6. **How is a mask stored?** An 8-bit PNG (0/255) on the same pixel grid as the working image, obtained by thresholding the 8-bit score map at 128; scores are not probabilities.
7. **Does repeat IoU = 1.0 show accuracy?** No; it shows the same model reproduces identical output on identical input.
8. **What are the review flags?** Border contact (38), multiple components (12), coverage outside the pilot range (3); 46 images flagged, none rejected — flags request review, not invalidity.
9. **Are the masks approved?** No. They are provisional; visual approval is pending and the original run status `PENDING` was preserved.
10. **How could mask errors affect later levels?** They change which features exist, the foreground descriptors used for pairing, the occupancy-based selector gates and the dense cloud; the project did not measure this sensitivity.

## 14. Evidence references
`src/aakriti/{segmentation_grabcut,segmentation_sam,segmentation_prompts,segmentation_rembg,mask_dataset}.py`; `scripts/{run_grabcut_pilot,run_sam_pilot,run_sam_refinement,run_rembg_pilot,run_rembg_worker,run_rembg_dataset,verify_level2_checkpoint}.py`; `docs/LEVEL_2.md`, `LEVEL_2_PILOT_GRABCUT.md`, `LEVEL_2_PILOT_SAM.md`, `LEVEL_2_SAM_POINT_REFINEMENT.md`, `LEVEL_2_REMBG_PILOT.md`, `LEVEL_2_FULL_MASKING.md`, `LEVEL_2_RUN.md`, `STATUS.md` §11; `runs/{segmentation-pilot-20261218-125543-311255, segmentation-grabcut-20261218-130919-589317, segmentation-prompt-revision-20261218-133833-2031257, segmentation-grabcut-20261218-133834-010358, segmentation-sam-20261218-141035-179166, segmentation-sam-points-20261218-142248-854950, segmentation-rembg-u2net-20261218-144255-359788, masking-full-u2net-20261218-145549-645721}` (`results.csv`, `summary.json`, `review_queue.csv`, `mask_manifest.csv` read); `defense/PROJECT_AUDIT.md`; `defense/06_FIGURE_CATALOG.md` (F-02, F-03, F-19, F-26).
