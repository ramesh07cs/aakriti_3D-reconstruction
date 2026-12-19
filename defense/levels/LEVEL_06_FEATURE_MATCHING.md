# Level 6 — Classical and Learned Feature Matching

Status: **IMPLEMENTED — technical PASS (independent audit).** Raw correspondences only; no geometric verification at this level.
Evidence tags: **[R]** read from run files in this task, **[D]** from `docs/`/`STATUS.md`, **[C]** calculated here (formula given), **[I]** interpretation, **n/a** not recorded.
Two independent branches run on the **same 934 candidate pairs**: classical (SIFT + brute-force + ratio test) and learned (SuperPoint + LightGlue). Both use third-party algorithms; project code orchestrates inputs, resolves duplicates, validates and archives outputs.

## 1. Objective and role in the pipeline
Establish raw feature correspondences between candidate image pairs for both branches, preserving original feature indices, coordinates and scores, so Level 7 can verify them geometrically and Level 8/9 can analyse and select per pair. Recovery pairs (3,626) are preserved but not matched.

## 2. Input data and preceding dependencies
| Input | Detail |
|---|---|
| Candidate / recovery pairs | `runs/candidate-pairs-20261218-162353-574359/{candidate_pairs.csv (934), recovery_pairs.csv (3626)}` (Level 3) |
| SIFT features | `runs/sift-features-20261218-170559-065929` (371,946 keypoints, 128-d float32) (Level 4) |
| SuperPoint features | `runs/superpoint-features-20261218-173738-896445` (339,043 keypoints, 256-d) (Level 5) |
| Input audit | `runs/matching-inputs-20261218-181030-166443` (pinned hashes, API smoke tests, weight hash) |
| Hardware | RTX 4050 Laptop GPU for LightGlue; CPU for brute-force matching |

## 3. Algorithmic and mathematical foundations
### 3.1 The correspondence problem
Given descriptor sets \(\{d_i^A\}\) and \(\{d_j^B\}\), find index pairs \((i,j)\) that view the same 3D point. Descriptor similarity alone is ambiguous (repeated structure, specularities), so matches are filtered afterwards by geometry (Level 7).

### 3.2 Brute-force matching and Lowe ratio test (classical branch, as implemented)
- Euclidean (L2) distance: \(\|d_i^A-d_j^B\|_2\); `cv2.BFMatcher(cv2.NORM_L2).knnMatch(A, B, k=2)` returns, for each query descriptor in A, its two nearest neighbours in B with distances \(d_1\le d_2\).
- **Lowe ratio test**: accept the nearest neighbour if \(\rho=d_1/d_2<0.75\). The rationale (Lowe 2004): for a correct match \(d_1\) is much smaller than the distance to the closest incorrect match, whereas false matches have \(d_1\approx d_2\).
- Implemented extras: queries whose second distance is 0 are rejected; if several queries select the same target index, only the one with the lowest \(\rho\) (then lowest \(d_1\), then lowest query index) is kept — a **one-to-one enforcement on the target side**. The ratio test is **one-directional** (A→B); there is **no mutual (cross-check) test**.
- Stored score = \(1-\rho\) ("not a probability").

### 3.3 SuperPoint–LightGlue (learned branch, third-party)
LightGlue (Lindenberger, Sarlin, Pollefeys, 2023) takes two sets of keypoints (positions normalised by image size) with SuperPoint descriptors and:
- processes them with a stack of **L = 9** transformer layers, each with **self-attention** (within an image) and **cross-attention** (between images), using rotary positional encoding of keypoint positions; **4 heads**;
- after each layer, a lightweight head predicts a per-point **confidence**; if enough points are confident (`depth_confidence = 0.95`), inference stops early (**adaptive depth**); points that are confidently unmatchable are removed (`width_confidence = 0.99`, **adaptive width / pruning**, only activated when there are enough keypoints, e.g. ≥1,024 on CUDA);
- computes a soft assignment matrix (pairwise similarity combined with a learned per-point **matchability**), and returns pairs that are **mutual nearest neighbours** whose assignment score exceeds `filter_threshold` = 0.10 (verified in the installed `filter_matches`).
- The returned score in [0,1] is an assignment confidence, **not comparable** to \(1-\rho\).
Weights: the pretrained `superpoint_lightglue` checkpoint (SHA-256 `6ff7040d…c551a`); no training or fine-tuning in this project.

## 4. Implementation workflow (`scripts/run_level6_matching.py`, `--mode pilot|full`)
1. Verify the input audit (all pinned hashes), pair counts (934 / 3,626), CUDA availability, LightGlue weight hash.
2. **Pilot (12 pairs):** for each of the six ring-pair groups take the pair with the **lowest** and the **highest** combined similarity — a similarity-extreme stress test, not a random sample.
3. For each pair and branch: load the two feature archives (hash-checked), run the matcher, record seconds, and (LightGlue) peak allocated GPU memory.
4. **Validate** the output: shapes, scores finite and in [0,1], indices in bounds, **no repeated feature index** on either side.
5. Save one compressed NPZ per pair per branch (`matches` (M,2), `scores`, `xy_a`, `xy_b`, image IDs, plus branch-specific arrays: SIFT distance, second distance, ratio, kNN indices/distances; LightGlue `matches0/1`, `matching_scores0/1`, `stop`), named by `pair_id = SHA-256(image_id_a|image_id_b)`.
6. Write `match_manifest.csv` per branch (status, match count, features per image, seconds, peak GPU, score mean/median, archive path and hash); failed pairs are recorded with their error. Pilot mode also writes overlay JPGs.
7. Write `summary.json` with `geometry_verified: false`.

## 5. Scripts and source modules
| File | Responsibility |
|---|---|
| `scripts/verify_level6_inputs.py` | Pre-run gate: dependency versions, GPU compatibility, feature archive integrity, candidate/recovery partition, matcher API smoke tests, LightGlue weight hash |
| `scripts/run_level6_matching.py` | Classical and learned matching for the pilot/full sets (no `src/` module) |
| `scripts/verify_level6_checkpoint.py` | Independent audit of archives, numerical consistency, provenance and pilot/full reproducibility (no matching, no GPU) |

## 6. Parameters and documented rationale
| Parameter | Value | Rationale in the repository |
|---|---|---|
| BF norm | L2 | descriptor type (SIFT float) |
| Ratio threshold | 0.75 | not justified in the project docs; "thresholds are provisional" (`LEVEL_6.md`) |
| SIFT target uniqueness | lowest ratio → distance → query index | deterministic tie-breaking (documented in `parameters.json`) |
| LightGlue `features` | `superpoint` | matches Level 5 |
| `filter_threshold` | 0.10 | package default; provisional |
| `n_layers` / `num_heads` | 9 / 4 | package defaults |
| `depth_confidence` / `width_confidence` | 0.95 / 0.99 | package defaults |
| `flash` / `mp` | True / False (mixed precision disabled) | recorded in `parameters.json` |
| Weights | `superpoint_lightglue` SHA `6ff7040d…551a`; revision `5a650c44…2dd73` | reproducibility pin |
| Pilot selection | min/max combined similarity per ring-pair group | stress test across all six ring combinations |
No parameter was tuned on these results, and no sensitivity analysis of the ratio or LightGlue threshold was run.

## 7. Experimental results
Full matching `matching-full-20261218-181657-630627`; audit `matching-audit-20261218-182853-742808`; pilot `matching-pilot-20261218-181425-267561`.
| Metric | SIFT (BF + ratio 0.75) | SuperPoint–LightGlue |
|---|---:|---:|
| Pairs succeeded / failed | 934 / 0 | 934 / 0 |
| Total raw matches | 34,608 | 717,917 |
| Per pair min / median / max | 4 / 21 / 1,431 | 0 / 619 / 2,654 |
| Zero-match pairs | 0 | 1 (BOTTOM-030/MID-019) |
| Mean matches per pair [C] | 37.1 | 768.6 |
| Matching time (sum) | 73.8114 s | 78.7243 s |
| Time per pair [C = total/934] | 0.079 s | 0.084 s |
| Peak allocated GPU memory | n/a (CPU) | 531.568 MiB |
| Pilot/full exact indices; exact scores | 12/12; 12/12 | 12/12; 12/12 |
Ratio of totals: 717,917/34,608 = 20.74 [C] (stated in `LEVEL_6.md`). Audit coverage: 192 feature archives, 1,868 full matching archives, 24 pilot archives, 24 pilot overlays decoded, 3,626 recovery pairs preserved.

## 8. Observations and research findings
- **[O]** LightGlue returned about 21× more raw matches than the ratio-test pipeline at comparable wall time, with no failures; the only zero-match pair for LightGlue is also unsuccessful for SIFT at Level 7.
- **[O]** SIFT match counts are small for many pairs (median 21; minimum 4); LightGlue's median is 619.
- **[O, one pair]** For the sequential pair MID-014/MID-013 (pilot): SIFT raw 125 matches, LightGlue raw 1,480 (from the Level 7 pilot manifest). The pilot overlays draw **at most 100 evenly sampled lines** (`np.linspace(..., min(100, M))`), so both overlays show roughly the same number of lines; the visual density of the overlays therefore does **not** reflect the 12× difference in match count. Visually, a few SIFT lines cross at steep angles, whereas the LightGlue lines look near-parallel — an impression from one pair.
- **[I]** Why count alone is not quality: a raw match is only a descriptor-level hypothesis. SIFT ratio-test matches are few but filtered by distinctiveness; LightGlue matches are produced by a model that also sees geometric context, so many more survive. Whether they are correct is decided only by geometry (Level 7: inlier share of raw matches 57.9 % SIFT vs 69.6 % LightGlue [C = 20,041/34,608; 499,644/717,917]), and even geometric consistency does not guarantee correctness (L7). Count also grows with texture, image overlap and feature caps, not only with matching quality.
- **[O]** Strengths/limits: the ratio test is cheap and needs no GPU or training but rejects ambiguous but correct matches on repeated/smooth surfaces and is one-directional; LightGlue is far denser but is a learned black box (confidence scores are not calibrated probabilities), needs CUDA, and may produce confident but wrong matches (e.g. 64 pairs later show near-zero residuals at L7).

## 9. Output artifacts and downstream dependencies
| Artifact | Location | Content | Used by |
|---|---|---|---|
| Match archives | `runs/matching-full-…/{sift,lightglue}/<pair_id>.npz` (934 each) | indices, scores, coordinates, branch arrays | L7 geometry, L8, L9, L10 (via L9) |
| Manifests | `…/sift/match_manifest.csv`, `…/lightglue/match_manifest.csv`, `selected_pairs.csv` | per-pair status, counts, hashes (SHA-256 `17213bb6…fee4`, `c27d893d…5ae1`) | L7 (pinned) |
| Pilot overlays | `runs/matching-pilot-…/{sift,lightglue}/*.jpg` (12 each) | ≤100 sampled lines | review only; **no overlays for the full run** |
| Parameters/summary | `parameters.json`, `summary.json` | settings, `geometry_verified:false` | audit |

## 10. Verification and checkpoint status
- Input audit PASS (pinned hashes, API tests); full run PASS (no failures); independent audit PASS (`docs/LEVEL_6_RUN.md`): 192 + 1,868 + 24 archives, 24 overlays decoded; pilot/full exact index and score agreement 12/12 per branch.
- Provenance hashes: runner `e01fd071…ca6f`, verifier `eca650c3…d4ecd21`, LightGlue weights `6ff7040d…c551a`.
- "Geometry verified: false"; mask review PENDING.
- Note: `matching-full-…/summary.json` lacks totals and GPU memory; these appear only in the audit summary.

## 11. Challenges and limitations
1. Raw counts are not accuracy; no ground-truth correspondences exist.
2. Ratio threshold 0.75 and LightGlue threshold 0.10 are provisional and untested for sensitivity.
3. SIFT matching is one-directional with target de-duplication; no mutual check, so some many-to-one ambiguities are resolved heuristically.
4. Scores are not comparable across branches (1−ratio vs assignment confidence).
5. Pilot is a similarity-extreme stress test, not random; overlays exist only for 12 pairs.
6. CPU vs GPU timings are not controlled; LightGlue memory/time depend on pruning/early exit.
7. Camera calibration is unavailable; masks provisional (matches are filtered via feature masks upstream, not here).
8. 3,626 recovery pairs were never matched, so correspondences lost by the 79.5 % pair reduction are unknown.

## 12. Viva questions
1. **What is the descriptor correspondence problem?** Finding, for each feature in image A, the feature in image B that depicts the same 3D point, using only descriptor similarity — which is ambiguous and must be validated geometrically.
2. **State the ratio test and why it works.** Accept a match if \(d_1/d_2<0.75\), where \(d_1,d_2\) are distances to the nearest and second-nearest descriptors; correct matches typically have a much closer nearest neighbour than any alternative, while false matches have similar distances to several candidates.
3. **Is your classical matching mutual?** No. It is a one-directional ratio test (A→B) with target-index de-duplication; mutuality is not enforced.
4. **How does LightGlue differ from nearest-neighbour matching?** It uses attention across both images to refine descriptors with context, predicts per-point matchability and a soft assignment, keeps mutual matches above a score threshold, and can stop early or prune points for speed.
5. **Did you train LightGlue?** No; the pretrained SuperPoint–LightGlue weights are used with library defaults (9 layers, 4 heads, depth 0.95, width 0.99, threshold 0.1).
6. **Why did LightGlue produce 20× more matches?** Recorded fact: 717,917 vs 34,608 raw correspondences; the reason (learned contextual matching vs strict ratio filtering) is an interpretation — the number says nothing about correctness.
7. **Why can't raw match count establish reconstruction quality?** Because matches may be wrong, may be geometrically consistent but incorrect, and may cluster in small image regions; quality is judged after RANSAC (L7), pair-quality features (L8) and registration/reprojection (L11–L12).
8. **Why was the pilot designed as min/max similarity per ring pair?** To stress all six ring combinations with the easiest and hardest candidates; it is not a statistical sample.
9. **What does a zero-match LightGlue pair mean?** BOTTOM-030/MID-019 yielded no mutual matches above 0.10; SIFT matched it (but L7 found no valid model in either branch), so it is a genuinely hard pair.
10. **Why do the pilot overlays look similarly dense for both branches?** Both are capped at 100 evenly sampled lines; they cannot show the true match-count difference.

## 13. Evidence references
`scripts/run_level6_matching.py`, `verify_level6_inputs.py`, `verify_level6_checkpoint.py`; `.venv/Lib/site-packages/lightglue/lightglue.py` (defaults, `filter_matches`); `docs/LEVEL_6.md`, `docs/LEVEL_6_RUN.md`, `STATUS.md` (Level 6 Checkpoint); `runs/matching-{inputs-20261218-181030-166443, pilot-20261218-181425-267561, full-20261218-181657-630627, audit-20261218-182853-742808}`; `runs/geometry-pilot-20261218-185645-073572/geometry_manifest.csv` (pair `ade17d46…` counts); `defense/PROJECT_AUDIT.md`; `defense/06_FIGURE_CATALOG.md` (F-06 — see correction note in the delivery report regarding overlay density).
