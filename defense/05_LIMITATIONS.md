# 05 — Limitations and Research Boundaries (Buddha-S01, Levels 0–16)

Scope: an honest assessment of what the current implementation and the Buddha-S01 experiments **cannot** support. It builds on `defense/PROJECT_AUDIT.md`, `03_EXPERIMENT_RESULTS.md` (**03**), `04_RESEARCH_FINDINGS.md` (**04**), `STATUS.md`, `docs/LEVEL_*_RUN.md`, `docs/Aakriti-Handoff.md` (original scope and constraints), and a small number of run files opened for verification. Nothing was executed or modified. Successful functionality is not downplayed: every level through 16 completed with recorded technical PASS and independent audit; the limits below concern what those passes do and do not prove.

## 0. How to read this document

| Tag | Meaning |
|---|---|
| **OBSERVED** | Recorded in a run file or checkpoint doc (source cited) |
| **DERIVED** | Calculated here from recorded values (formula given) |
| **RISK** | Theoretical or standard concern; **no experiment in this project observed it** |
| **UNTESTED** | A plausible effect no experiment has examined |

Severity scale used in §13: **Critical** (can invalidate a central claim), **High** (materially limits interpretation), **Medium** (limits scope or reproducibility), **Low** (minor or cosmetic).

## 1. Dataset and capture limitations

| Limitation | Status | Evidence | Why it matters |
|---|---|---|---|
| One fully evaluated object and one capture session | OBSERVED | Only Buddha-S01 processed through any level (`STATUS.md` §10); four other objects collected but unprocessed | Every comparative result (learned vs SIFT, hybrid vs learned, mesh settings) is a sample size of one; no variance across objects or sessions |
| No calibration data | OBSERVED | EXIF camera model, lens, focal length and capture time missing on all 96 (`data/reports/metadata-20261217-205012-964416`) | Intrinsics are guessed (f = 1.2·max(w,h), SIMPLE_RADIAL, one camera per image; `run_level10_database_*.py`) and only partly corrected by the mapper's focal refinement |
| Heterogeneous image sizes and possible crops | OBSERVED / unresolved | 68 images 9000×12000, others 1153×2048 and further sizes; eleven size combinations (`docs/LEVEL_10.md`); "possible crops remain unresolved" (`STATUS.md` §10) | One focal prior across differently framed/cropped images may be inconsistent. 17 radial-distortion flags appear in both learned and hybrid models (16 shared) (L12) — **consistent with** but not proof of a calibration mismatch (UNTESTED) |
| Ring/viewpoint labels from capture account, not measured | OBSERVED | Rings assigned from folders; capture "handheld, uneven steps, different starting views" (`STATUS.md` §10); loop closure from filename order (`docs/LEVEL_3.md`: "hypotheses") | Pair generation (L3) and the up-axis (L13) rest on assumed order/elevation; the physical vertical axis is NOT_ESTABLISHED (L13) |
| Rotating-object capture against a stationary background | OBSERVED (design) | Handoff: object moves relative to the static background, so background matches can be consistent with the wrong motion (`docs/Aakriti-Handoff.md`) | Mitigated for features (masks applied at L4/L5), but **not** at dense fusion (L14) — background contamination around the base is recorded (`docs/LEVEL_14_RUN.md`) |
| Lighting, reflection, occlusion | **No measurements** | Image-quality statistics exist (e.g. bottom-ring median intensity 89.0 vs 102.2 global, contrast 47.5 vs 58.0), but no specularity, shadow or occlusion analysis was run | Cannot attribute downstream failures to lighting or reflection; the bottom-ring difficulty (0/35 SIFT registrations, 82 % of selector rejects) is an association only (04 §11) |
| Unseen surfaces | OBSERVED | "Underside geometry remains incomplete" (`docs/LEVEL_16_RUN.md`); dense pilot references covered mainly the rear (`LEVEL_14_RUN.md`); surface completeness NOT_ESTABLISHED at L14–L16 | A closed Poisson mesh can fill unseen regions; completeness cannot be claimed |
| Handheld capture gives non-uniform viewpoint spacing | OBSERVED | `STATUS.md` §10 | 15° step in `config.json` is nominal only |

## 2. Image preprocessing and segmentation limitations

### 2.1 Resizing
- **DERIVED:** the 68 images of 9000×12000 (108 MP) were reduced to 1536×2048 (3.15 MP), i.e. a linear factor 0.171 and **2.9 % of the pixels** (C = 1536·2048/(9000·12000)); 89 of 96 images were resized (`preprocessing-20261218-100156-108340`). Fine texture that the original resolution carried cannot be recovered.
- **UNTESTED:** whether feature counts, matches or dense-surface detail would improve at higher resolution; no experiment varied resolution. The "facial features remain rough" observation (`LEVEL_16_RUN.md`) may relate to this and to dense `max_image_size 1024`, but neither was tested.
- **OBSERVED:** dense stereo used images undistorted to a maximum of 1024 px (`configs/level14_dense_v1.json`, executed arguments): an additional 2× reduction relative to the 2048 working images, chosen under a 6 GB VRAM budget.

### 2.2 Segmentation
| Limitation | Status | Evidence |
|---|---|---|
| Model choice by qualitative review of 12 pilot views | OBSERVED | `docs/LEVEL_2.md` ("does not prove superiority on all objects") |
| No ground-truth masks; no IoU against reference | OBSERVED | all L2 docs; repeat IoU 1.0 shows reproducibility only |
| 46/96 masks review-flagged (38 border contact, 12 multiple components, 3 coverage outliers); 0 excluded | OBSERVED | `masking-full-u2net-…/summary.json` |
| **Individual mask approval pending** for all 96 | OBSERVED | `visual_review: PENDING` in every summary; masks used "provisionally given the defense deadline" |
| Subtle leakage hard to see because overlay is red on a red backdrop | OBSERVED | `docs/LEVEL_2.md` §5 |
| Alternative methods disagreed on some views (box-SAM IoU ≈0 vs U²-Net on 5 of 12) | OBSERVED | `segmentation-rembg-u2net-…/results.csv` |
| SAM point refinement executed but documented as unrun | OBSERVED (documentation conflict) | `runs/segmentation-sam-points-20261218-142248-854950` vs `docs/LEVEL_2*.md`, `STATUS.md` §11 |
| Mask threshold 128 on uncalibrated score; no matting, erosion or hole filling | OBSERVED | `docs/LEVEL_2.md` |
| Mask QA bounds (coverage 22.85–49.14 %) calibrated on 12 Buddha views | OBSERVED | `mask_dataset.py` args / L2 run |

### 2.3 Effect on downstream geometry
- **OBSERVED:** masks gate L3 similarity, L4/L5 keypoint retention, L8 features and L9 gates (foreground occupancy ≥ 0.10); 4 LightGlue pairs carry a native/common mask disagreement warning; background points persist in the dense cloud and the meshes.
- **UNTESTED:** the sensitivity of any level to mask changes. No ablation with a different or approved mask set exists. Foreground loss (clipped parts) would silently remove features and surface; background leakage would admit wrong-motion matches. Neither magnitude is known.

## 3. Feature extraction and matching limitations

| Limitation | Status | Evidence / reasoning |
|---|---|---|
| Per-image cap of 4,096 keypoints for both detectors | OBSERVED | SIFT median 4,096 (cap reached in the median image); SuperPoint max 4,096 (`sift-features-…`, `superpoint-features-…`). Surplus features were discarded by response/score ranking, not by spatial balance |
| Boundary-risk diagnostics not comparable between detectors | OBSERVED | 8.18 % (5.3·size+1 rule) vs 16.33 % (32 px) |
| SIFT fails on a large share of pairs | OBSERVED | 257/934 pairs no valid model; 0/35 bottom-ring registrations (03 §2 L7, L12) |
| Learned matcher produces some wrong-geometry or degenerate pairs | OBSERVED (diagnostic) | 64 near-zero pair-median residual pairs; 5 native/common mask disagreements; 1 zero-match pair (BOTTOM-030/MID-019, also unsuccessful in SIFT) |
| Pair-selection risk: retrieval pairs depend on provisional appearance weights | OBSERVED | `docs/LEVEL_3.md`: weights/top-k provisional; reject rate 38 % for bottom-top, 24 % bottom-mid vs 1 % mid-mid (DERIVED from L3/L9 counts, 04 §3) |
| 3,626 recovery pairs never matched | OBSERVED | `STATUS.md` L3–L6 | Unknown correspondence coverage lost by the 79.5 % reduction |
| Reflective, symmetric, repetitive and texture-poor surfaces | **RISK for Buddha; untested elsewhere** | No analysis of specular or repetitive regions was run. The handoff lists symmetry/low texture for the pot, cup and Shivlinga as expected difficulties; none were processed |
| Confidence scores not comparable | OBSERVED | SIFT score = 1 − ratio ("not a probability"); LightGlue score is a different quantity (`docs/LEVEL_6.md`) |
| Geometrically consistent but wrong matches | **RISK; not measured** | RANSAC cannot flag matches that agree with an incorrect epipolar geometry (e.g. repeated structure, static background). No ground-truth correspondences exist to quantify this |
| Duplicate coordinates in SIFT output | OBSERVED | 415 SIFT pairs affected; raw 34,608 → unique 33,228 (L7 inputs) |

Why it matters: raw match counts cannot be treated as reliability; with no correspondence labels, the project cannot say what fraction of the 499,644 learned inliers are physically correct.

## 4. Geometric verification limitations

| Limitation | Status | Evidence |
|---|---|---|
| Fundamental-matrix verification with fixed 2.0 px threshold; pilot sweep (1/1.5/2/3 px, FM_RANSAC vs USAC_MAGSAC) covered only 13 pairs and was **not** a full-dataset sensitivity study | OBSERVED | `geometry-pilot-20261218-185645-073572`; full run used USAC_MAGSAC 2 px only |
| Pilot and full used different runner versions | OBSERVED | script hashes `e1fffb20…` vs `cc602a57…`; no pilot-vs-full geometry comparison |
| Degeneracy not fully diagnosed | OBSERVED / partial | Homography-dominant flags 0 in both branches (as tested), but 64 near-zero residual pairs and 4,783/689 non-finite residual entries exist |
| Dependence on camera geometry and overlap | RISK + partial observation | Weak-baseline pairs (high-overlap sequential neighbours) can make F estimation ill-conditioned; no baseline/overlap analysis against outcome was run. SIFT median best triangulation angle 16.8° vs 42.3° for learned (L12) is observed, but its cause is not isolated |
| Inlier count/ratio as reliability indicators | OBSERVED limitation | SIFT inliers have *lower* median residual (0.221 px) than LightGlue (0.765 px) while having far fewer inliers; the metrics rank the branches in opposite directions (03 §3.2). Neither is validated against truth |
| 15-inlier cut-off is exploratory, not an acceptance rule | OBSERVED | `docs/LEVEL_7.md` |
| Pair acceptance NOT_ASSESSED; camera pose verification NOT_RUN at L7 | OBSERVED | `STATUS.md` L7 |
| Two different "median residual" statistics are recorded | OBSERVED (conflict) | pooled 0.2214/0.7654 px vs median-of-pair-medians 0.00145/0.7758 px in `geometry-full-…/summary.json` |

## 5. Hybrid selector limitations

| Limitation | Status | Evidence |
|---|---|---|
| Rule-based, not trained | OBSERVED (by design) | `configs/level9_selector_v1.json`; "ML selector training: POSTPONED" |
| No validated labels | OBSERVED | `correspondence_ground_truth: UNAVAILABLE`; no reference poses |
| Thresholds and weights are provisional engineering choices from one object | OBSERVED | Gates 15 inliers, ratio 0.25, occupancy 0.10, p90 ≤ 2 px; Q = 0.35·S + 0.25·C + 0.40·E, saturation 200 |
| **No sensitivity analysis or ablation** | OBSERVED | `LEVEL_9_RULES.md` proposes it; `LEVEL_9_4_FULL.md` says no tuning; `STATUS.md`: "sensitivity pending". Only a pre-selector graph sweep exists (`selector-analysis-…/graph_sensitivity.csv`, 48 rows) |
| **Learned and hybrid graphs identical** | OBSERVED (confirmed) | `graph_metrics.csv`: both 779 edges, 1 component, 96 largest, 0 isolated, 502 cross-ring, degrees 6/16/26. SIFT-only-eligible pairs = 0 (`eligibility_overlap.json`); hybrid accepted set equals learned set |
| SIFT chosen in 29 pairs where LightGlue had 6.5× more inliers | DERIVED | 8,128 vs 52,774 unique inliers; the substitutions account exactly for the 44,646 inlier gap (04 §6.3). Whether this helped or hurt is UNTESTED |
| Union/intersection (spec options C, D) not implemented | OBSERVED | `LEVEL_9.md`: deferred; spec listed A–E (`docs/Aakriti-Handoff.md` §6) |
| No cross-detector track association | OBSERVED | stacked layout (710,989 = 371,946 + 339,043); "track fragmentation possible" is a risk, not a measured effect |
| **Hybrid superiority not established** | OBSERVED | L12: "general hybrid superiority: NOT_ESTABLISHED"; sparse differences small, mixed in sign (03 §3.3) |
| Generalization to unseen objects unknown | OBSERVED | one object |
| Spatial tolerance/agreement analysis of the spec not implemented | OBSERVED | no union/intersection requires none |

Why it matters: the selector is the project's central contribution. At present it is demonstrably functional, deterministic and auditable, but no experiment shows it improves reconstruction over learned-only.

## 6. Sparse reconstruction limitations

| Limitation | Status | Evidence |
|---|---|---|
| Provisional intrinsics and calibration uncertainty | OBSERVED | §1; `LEVEL_10.md`, `LEVEL_12_RUN.md` ("provisional camera calibration and possible image cropping") |
| One camera per image (no shared calibration group) | OBSERVED (design) | 96 cameras per database (`colmap-db-full-…`) — avoids forcing one model on cropped images, but weakens constraints |
| Track fragmentation risk in hybrid | RISK; indirect signals only | hybrid distinct-view support −2.84 % vs learned; repeated-image tracks 2,413 vs 2,692; fragmentation not directly measured |
| Repeated-image tracks in all branches | OBSERVED | 3 / 2,692 / 2,413 (`comparison.csv`) |
| Reprojection error is internal consistency only | OBSERVED limitation | 0.634 / 1.340 / 1.318 px; SIFT lowest because only 20/96 images registered; on the 20 common images SIFT 0.675 vs learned 1.644 vs hybrid 1.572 px (`comparison.csv`) — the metric ranks branches opposite to completeness |
| Unknown absolute geometric accuracy and metric scale | OBSERVED | NOT_ESTABLISHED at L11–L16; normalization is similarity, unit-diagonal |
| Single run per branch; no variance estimate | OBSERVED | one mapper execution each; seed 0 |
| Mapper not scripted in the repo | OBSERVED | `scripts/verify_level11_inputs.py` is help-gate only |
| Normalization uses assumed ring structure | OBSERVED | up-axis from top−bottom camera centroids; SIFT orientation UNRESOLVED (no bottom cameras) |
| Alignment agreement is relative | OBSERVED | learned→hybrid camera RMSE 0.1266 → 0.0078 shows the two models are close solutions, not that either is accurate (both share intrinsics and masks) |

## 7. Dense reconstruction limitations

| Limitation | Status | Evidence |
|---|---|---|
| Background contamination, isolated points | OBSERVED | `LEVEL_14_RUN.md` visual findings (text only); L15 raw extent 1.106×0.526×0.905 vs cleaned 0.392×0.336×0.690 (DERIVED: ≈2–3× larger) |
| Masks not applied in fusion | OBSERVED | `apply_mask_during_fusion` deferred (`configs/level14_dense_v1.json`) |
| Uneven density, surface noise, missing regions | OBSERVED (text) / unmeasured | geometric valid-depth 22.3–52.4 % per image, mean 36.2 %; bottom 35.95 %, mid 30.88 %, top 42.89 %. Valid-depth coverage is whole-image, not object-only, so it cannot be read as surface completeness |
| Weakly supported surfaces cannot be located | UNTESTED | no per-region support map was produced |
| Compute limits | OBSERVED | 6 GB VRAM → `max_image_size 1024`, `cache_size 1.0`; free RAM 3.23 GiB at preflight (below the 6 GiB provisional guard); PatchMatch 1,342.6 s (22.4 min); average GPU utilization 93.86 % |
| Config–execution mismatch | OBSERVED | config 8 source views; executed 12 (`patchmatch_arguments.txt`, `patch-match.cfg`) |
| **No dense baselines** | OBSERVED | no dense reconstruction for SIFT or learned; no dense comparison of hybrid vs learned |
| Pilot vs full not a controlled comparison | OBSERVED | source-view setup differs; 30.55 % → 35.19 % on 12 references |
| COLMAP PatchMatch/fusion not scripted in repo | OBSERVED | arguments recorded under `runs/dense-full-hybrid-…` |
| Orphan run | OBSERVED | `dense-full-hybrid-20261219-130744-880161` unexplained |

## 8. Point cloud processing limitations

| Limitation | Status | Evidence |
|---|---|---|
| Heuristic thresholds chosen after inspecting this cloud | OBSERVED | SOR k=20, σ 2.0; radius P99 (removal ≈1 % by construction); cluster ≤100 pts and 2-voxel separation; `docs/LEVEL_15.md` |
| No independent ground truth for cleaning quality | OBSERVED | retention (99.47 %) and extent changes are the only evidence |
| Noise removal vs valid geometry | RISK; partially observed | radius filter removed 3,735 points SOR kept; whether any were genuine detail is UNTESTED. SOR chosen because it removed fewer points, a conservative preference not a validated optimum |
| Clustering limits | OBSERVED | voxel connected components (26-connectivity), small clusters only; protected box; 47 of 68 components kept; contamination attached to the main body (e.g. near the pedestal base) cannot be removed by component analysis, and residual base contamination is recorded in L16 observations |
| Normal orientation uncertain | OBSERVED | only 13 sign flips applied; global outward orientation NOT_ESTABLISHED; negative-dot share 1.4714 % → 1.4679 % |
| Downsampling information loss | OBSERVED / partial | voxel cloud has 381,259 pts (60.2 %) and 3,279 fallback normals; never meshed, so the effect on meshes is unknown |
| Cleaned outputs larger on disk than raw (32 MB vs 17.2 MB) | OBSERVED, unexplained | PLY format difference suspected, unverified |
| No config file | OBSERVED | parameters only in code and `summary.json` |

## 9. Mesh generation and optimization limitations

| Limitation | Status | Evidence |
|---|---|---|
| Only one meshing algorithm (screened Poisson); no alternative compared | OBSERVED | `run_level16_poisson_*.py`; only depth 8 vs 9 |
| Unsupported/extrapolated surface in raw mesh | OBSERVED | M0 unsupported 11.892 %; mesh→cloud RMSE 0.0138 vs cloud→mesh 0.000857 (≈16× larger, DERIVED) |
| Topological defects remain | OBSERVED | M6A: non-manifold vertices 21, vertex-manifold false, orientable false, watertight false |
| Component fragmentation | OBSERVED | M6A 77 components (M0 69); M6B 1 component but RMSE +58.49 %, P95 +5.0107 % vs M5 |
| Repair opens the mesh | OBSERVED / DERIVED | boundary edges 78 → 1,474 (18.9×); area 87.66 % of M0 |
| **Artificial hole filling vs fidelity** | Interpretation | Poisson closes data gaps (low boundary count with 11.9 % unsupported surface suggests extrapolation, 04 §10.2); watertightness is therefore not evidence of fidelity. Trimming removes the extrapolation but opens holes. Which is closer to the true object is UNTESTED |
| Support metric is circular | DERIVED | removal rule distance > 8×0.000611 (0.004891) = the support threshold in the evaluation (0.004891), same cloud used to build the mesh; reported gains (mesh→cloud RMSE −94 %, unsupported −99.85 %) are partly by construction (04 §10.7) |
| Original area-retention gate failed | OBSERVED | M1–M4 fail 90 %; M6A 87.66 % (DERIVED, not recorded for M5–M6B); selection by documented exception |
| Source conflict on retention | OBSERVED | `STATUS.md` quotes 99.47 % supported-area; gate is total area |
| Component removal limits | OBSERVED | M6B removes 6,038 triangles; detached pieces cannot be classified as noise or real surface; config says `component_removal: false` |
| Oversmoothing / detail loss | **No measurement** | smoothing was disabled; Poisson depth 9 can smooth beyond the data resolution (RISK). Facial features "rough", robe folds visible (text) |
| Self-intersection incomplete | OBSERVED | depth 8 `true`; depth 9 candidates NOT_EVALUATED (deferred, expensive check) |
| Level 17 pending | OBSERVED | `docs/LEVEL_17_HANDOFF.md` only; no script/run |
| Computational constraints | OBSERVED | depth-9 self-intersection check was avoided by a "fast" variant; depth-8 diagnostic took 140.97 s; two empty depth-9 diagnostic runs (cause unrecorded); RAM 3.41 GiB at input check |
| No mesh renders saved | OBSERVED | no image in any `runs/mesh-*`; viewer scripts are interactive only |
| Vertex colors only; no UV texture | OBSERVED | `mesh-selection-…/summary.json`: `uv_texture_mapping: false` |

## 10. Experimental evaluation limitations

| Limitation | Status | Evidence |
|---|---|---|
| No reference 3D scan or equivalent geometry ground truth | OBSERVED | all levels |
| No GT camera poses, masks or correspondences | OBSERVED | `correspondence_ground_truth: UNAVAILABLE`; mask truth absent |
| No independent physical scale | OBSERVED (and out of scope by design) | handoff: the specification's metric-scale recovery was removed in the revised scope; normalization is relative |
| Repeatability: limited | OBSERVED | pilot/full exact agreement for L5 (3/3), L6 (12/12 both branches), L9 (16 decisions); L2 12/12 identical repeats. **No repeat runs for SfM, PatchMatch, Poisson**; L7 pilot/full not compared |
| Baselines incomplete beyond sparse | OBSERVED | SIFT incomplete; dense/mesh only for hybrid |
| No statistical evidence | OBSERVED | single object, single run, no confidence intervals or significance tests |
| Technical verification ≠ scientific validation | OBSERVED (key point) | Audits verify hashes, counts, recomputed metrics and internal invariants (e.g. projection discrepancy 6.8e-13 px, 2.0e-12 px). They do not test correspondence to the physical object |
| Visual approvals are text records | OBSERVED | L14–L16 "CONDITIONAL PASS"; no saved renders |
| Visual vs numerical measures disagree | OBSERVED | rough face, detached fragments, incomplete underside and pedestal contamination are invisible to cloud-RMSE metrics (04 §11) |
| Evaluation of the cleaned/meshed object uses the reconstruction itself as reference | OBSERVED | L15/L16 RMSE and coverage are against the same cloud |

## 11. Implementation and reproducibility limitations

Detail in `project_audit.md` and `02_IMPLEMENTATION_MAP.md`; summarized here.

| Limitation | Status | Evidence |
|---|---|---|
| Buddha-specific hardcoding | OBSERVED | `Buddha`/`Buddha-S01` in ≈47 tracked files; 96/35/33/28/934/3626/4560/1868 asserted in ≈25 scripts; expected-result tables inside `run_level10_database_full.py:24-25`, `run_level13_alignment.py:33-34`; BOTTOM-030/MID-019 special case in L7 |
| Pinned run IDs and hashes in code | OBSERVED | ≈63 run-directory constants across ≈45 scripts; verifiers fail for any other run |
| Three-ring capture model | OBSERVED | `candidate_pairs.py` `RING_LEVEL`; `run_level13_normalization.py` |
| Manually executed reconstruction commands | OBSERVED | L11 mapper; L14 undistort/PatchMatch/fusion; L11 audit script absent |
| Incomplete parameter externalization | OBSERVED | no configs for L3–L8, L10–L12, L15; L14 config disagrees with executed settings |
| Evidence in Git-ignored directories | OBSERVED | `/data/`, `/runs/`, `/weights/`, `/reference/` ignored; a fresh clone contains no results |
| Missing historical outputs/scripts | OBSERVED | Level 0 scripts deleted (commit `2389023`); raw L0 outputs absent; two empty L16 run dirs; duplicate/orphan runs (`selector-design-…` twins, `coordinate-alignment-plots-…` twins, `dense-full-hybrid-…130744`) |
| Limited automated tests | OBSERVED | `tests/` empty; `scripts/test_level9_selector.py` (50 synthetic checks) only |
| Incomplete saved visual evidence | OBSERVED | Level 15 has 6 diagnostic PNGs; none for sparse models, dense cloud, cleaned cloud or meshes |
| Environment restoration verified only on the same laptop | OBSERVED | `STATUS.md` §8 |
| `STATUS.md` header stale and several docs say "pending" | OBSERVED | header "Next: Level 7"; `LEVEL_4.md`, `LEVEL_9_3_PILOT.md`, `LEVEL_9_4_FULL.md`, `LEVEL_2.md` §4 |
| Dependencies outside the repo | OBSERVED | `Tools\COLMAP`, `Tools\rembg-venv`, source dataset, level PDFs |

## 12. Proposed scope versus current implementation

Original scope taken from `docs/Aakriti-Handoff.md` (stages 0–9, §6 selector research design) and the project title. The "original project specification" and "mid-term report" referenced there were **not found in the repository**; only the handoff's description of them was available.

| Item (proposed) | Status | Notes |
|---|---|---|
| Environment, ingestion, QC, masking (Stage 0–1) | **Completed** (masks provisionally approved) | L0–L2 |
| Candidate pair generation | **Completed** | L3 (loop closure assumed from filenames) |
| SIFT and SuperPoint extraction | **Completed** | L4–L5 |
| BF + ratio and LightGlue matching | **Completed** | L6 (FLANN not used) |
| RANSAC verification per branch | **Completed** | L7 (fundamental matrix only; no essential-matrix/pose verification) |
| Pair-quality features saved for future ML | **Completed** | L8 (no labels) |
| Interpretable rule-based selector, strategies A (SIFT), B (learned), E (reject) | **Implemented but insufficiently validated** | no ablation; hybrid = learned graph |
| Verified union (C) / intersection (D) with spatial tolerance | **Deferred** | not implemented |
| COLMAP custom correspondence import | **Completed** | L10 (read-back and audit PASS) |
| Incremental SfM for baseline, learned, hybrid | **Completed** (technical) | L11; SIFT incomplete; mapper manual |
| Sparse quality assessment | **Completed** | L12; internal metrics only |
| Canonical orientation, centering, relative scale | **Completed** | L13; physical axis unverified |
| Dense baseline early | **Partially implemented** | dense for hybrid only; no SIFT/learned dense baseline |
| Dense reconstruction (PatchMatch + fusion) | **Completed** (hybrid only, conditional visual) | L14 |
| Outlier filtering, normal check/orientation | **Partially implemented** | filtering done; orientation only conservative sign repair |
| Poisson mesh and defect measurement | **Completed** | L16 |
| Quality-constrained mesh optimization / limited local repairs | **Implemented but insufficiently validated** | original constraint failed; exception; circular support metric |
| Self-intersection check, silhouette comparison | **Deferred / not done** | self-intersection deferred; silhouette comparison not found |
| Formal mesh quality assessment (Level 17) | **Deferred** | handoff only |
| Lightweight ML selector (logistic regression, trees, forests, boosting) | **Deferred** | postponed: no labels, one object (spec calls for object-level splits across five objects) |
| Metric scale recovery | **Not in scope** (removed by the revised specification, per handoff) | normalization relative; any metric claim unsupported |
| Photographic texture / UV mapping | **Not implemented** | vertex colors only; marked deferred in the handoff |
| Mesh optimization (decimation, smoothing, hole filling) | **Not implemented** | disabled in config |
| GLB publication, web viewing, deployment (Stage 9) | **Not implemented** | no code or run found; handoff lists them as later goals |
| Evaluation on public benchmark with reference scans (e.g. Skoltech3D) | **Not performed** | listed as a later pilot in the handoff |
| Multi-object evaluation (five objects) | **Not performed** | one object |
| Mask-sensitivity / threshold-sensitivity studies | **Not performed** | — |

Unsupported research claims at present: hybrid superiority; absolute accuracy; scale; completeness; generalization; benefit of any selector threshold; ML selector performance.

## 13. Prioritized limitations register

Severity: C = Critical, H = High, M = Medium, L = Low. "Immediate" = affects how the work can be presented at the defense (21 December 2026); "Long-term" = research improvement.

### 13.1 Immediate defense concerns

| ID | Limitation | Levels | Evidence | Impact | Sev. | Possible future mitigation |
|---|---|---|---|---|---|---|
| D1 | Hybrid benefit over learned not demonstrated; hybrid graph = learned graph | 9–12 | `graph_metrics.csv`; L12 NOT_ESTABLISHED | Central contribution cannot be claimed as an improvement | C | Frame as a validated, auditable selector; run repeats and per-pair ablation (future) |
| D2 | Single object, single session, single run, no variance | all | §10 | No generalization or significance | C | Process remaining four objects; repeat SfM/dense runs |
| D3 | No ground truth or scale; accuracy undefined | 11–16 | §10 | "Accuracy" claims impossible; only internal consistency | C | Reference scan or public dataset with calibration (e.g. Skoltech3D, per handoff); measured dimension on one object |
| D4 | Level 16 primary mesh fails the original 90 % area gate; exception relies on a circular support criterion | 16 | `mesh-selection-…`; DERIVED 87.66 % | A reviewer can challenge the selection logic | H | Document both retention figures; add independent support evidence (silhouette comparison, alternative surfacing) |
| D5 | Masks provisional: 46/96 flagged, 0 approved | 2–16 | `summary.json` | All downstream results conditional | H | Approve or correct masks; run a mask-sensitivity check |
| D6 | No saved visual evidence of models; "CONDITIONAL PASS" is text | 11–16 | §11 | Cannot show or audit visual claims | H | Capture screenshots from existing PLYs (read-only viewing) |
| D7 | Mesh not watertight/orientable/manifold; self-intersection unevaluated; L17 pending | 16–17 | M6A flags | Mesh quality cannot be certified | H | Level 17 assessment; evaluate self-intersection at depth 9 |
| D8 | Provisional intrinsics; unresolved crops; 17 radial flags | 10–16 | §1 | Geometry may be biased; effect untested | H | Calibration reference or per-size calibration groups; intrinsics sensitivity test |
| D9 | Dense/mesh for hybrid only; no dense baseline | 14–16 | §7 | Cannot compare end products across branches | H | Densify learned (and optionally SIFT) models |
| D10 | Documentation inconsistencies (stale STATUS header; SAM points; L14 config; retention) | 2, 14, 16 | §14 below | Credibility | M | Reconcile docs (requires explicit approval to edit) |

### 13.2 Longer-term research improvements

| ID | Limitation | Levels | Evidence | Impact | Sev. | Possible future mitigation |
|---|---|---|---|---|---|---|
| R1 | Selector thresholds/weights unvalidated; no sensitivity analysis | 9 | §5 | Unknown robustness | H | Sensitivity/ablation per object; labels from independent reference poses |
| R2 | ML selector not trained; no labels | 8–9 | spec §6 | Lightweight ML aim unmet | M | Object-level split once labels exist |
| R3 | Union/intersection strategies and cross-detector track association absent | 9–10 | `LEVEL_9.md` | Hybrid cannot add edges beyond learned | M | Implement C/D with tolerance; evaluate fragmentation |
| R4 | Correspondence correctness unmeasured; consistent-but-wrong matches possible | 6–7 | §3 | Inlier counts overstated as quality | H | Reference correspondences or pose-based check |
| R5 | Resolution reduction (2.9 % pixels) and 1024-px dense limit | 1, 14 | §2.1 | Fine detail loss | M | Resolution ablation |
| R6 | Meshing limited to Poisson; fidelity of extrapolated vs trimmed surface unknown | 16 | §9 | Unclear which mesh is closer to truth | H | Alternative surfacing; reference geometry |
| R7 | Point-cloud cleaning parameters heuristic, unvalidated | 15 | §8 | Possible loss of detail or residual noise | M | Parameter study with an independent reference |
| R8 | Normal orientation not globally resolved | 15–16 | `LEVEL_15_RUN.md` | Poisson may mis-orient regions (RISK) | M | Global orientation check |
| R9 | Texture, scaling, deployment (Stage 9) absent | 16+ | §12 | Product incomplete | M | Later stages |
| R10 | Buddha-specific hardcoding and ring model | all | §11 | Not reusable on the other four objects | M | Parameterize object, counts, pins (see `project_audit.md`) |
| R11 | Manual COLMAP steps; evidence in ignored dirs; no tests | 11, 14, all | §11 | Weak reproducibility | M | Script commands; track a manifest of evidence; add tests |
| R12 | Illumination/reflection/occlusion not analysed | 1–7 | §1 | Failure causes unattributed | L–M | Per-image diagnostics linked to match failures |
| R13 | Capture ordering assumed (loop closure, up-axis) | 3, 13 | §1 | Pairs/frame could be misdefined | M | Verify order with poses |

## 14. Defensible claims and research boundaries

| Category | Claim | Basis |
|---|---|---|
| **Supported by experimental evidence** | A complete, hash-verified pipeline was implemented and run end-to-end through mesh generation for Buddha-S01, with independent audits at each stage | Levels 1–16 PASS; 03 §6 |
| Supported | On this dataset, SuperPoint–LightGlue yielded substantially more geometrically verified correspondences than SIFT (499,644 vs 19,030 unique inliers) and a connected 96-image graph; SIFT-only reconstruction registered 20/96 images and none from the bottom ring | 03 §2 L6–L7, L11 |
| Supported | The rule-based selector is deterministic, audited and rejects 155/934 pairs while keeping the accepted graph connected | L9 audit |
| Supported | Custom correspondences were integrated into COLMAP databases and produced complete sparse models for learned and hybrid | L10–L11 |
| Supported | Coordinate normalization/alignment preserves projections to ≈1e-12 px | L13 audit |
| Supported | Joint density-and-distance trimming (M4) removed unsupported surface (11.89 % → 0.011 %) without increasing cloud-to-mesh RMSE, and edge repair removed all non-manifold edges | L16 summaries (with the circularity qualification) |
| **Requires qualification** | "The hybrid selector improves reconstruction" | Only: hybrid and learned give near-identical sparse models with mixed small differences, one run, no ablation |
| Qualify | "Learned matching is better than classical matching" | For this object/capture only; SIFT's tighter residuals and the common-image error pattern are unexplained |
| Qualify | "The mesh is high quality / clean" | Passes technical audit; not watertight/orientable/manifold; self-intersection unevaluated; area gate failed with a documented exception; visual assessment is text only |
| Qualify | "The reconstruction is accurate" | Only internal agreement with its own point cloud and cameras |
| Qualify | "Masks are correct" | Provisional, unapproved; reproducible not accurate |
| Qualify | "Dense reconstruction is complete" | Hybrid only; valid-depth is whole-image; underside incomplete; contamination present |
| Qualify | "Point cloud cleaned" | 0.53 % removed; background not completely removed |
| **Cannot yet be made** | Hybrid superiority over learned or classical in any quality sense | D1 |
| Cannot | Absolute geometric accuracy, metric scale, surface completeness | D3 |
| Cannot | Generalization to other objects/sessions; statistical significance | D2 |
| Cannot | Benefit of any selector threshold or weight setting | R1 |
| Cannot | Trained ML selector performance | R2 |
| Cannot | Watertight, manifold, self-intersection-free mesh; Level 17 results | D7 |
| Cannot | Textured model, deployment or web viewing | §12 |
| Cannot | That the 12 % surface removed by trimming was non-physical (only that it was far from the input cloud) | §9 circularity |

## 15. Conflicting or inconsistent source evidence

| # | Conflict | Note |
|---|---|---|
| 1 | Level 16 retention: `STATUS.md` 99.47 % (supported area) vs gate defined on total area (87.66 %, DERIVED) | Both reported |
| 2 | SAM point refinement: docs "prepared" vs run executed | §2.2 |
| 3 | L14 config 8 vs executed 12 source views | §7 |
| 4 | L7 pilot/full runner hash; two median-residual definitions | §4 |
| 5 | `component_removal: false` vs M6B | §9 |
| 6 | `STATUS.md` header and several docs stale | §11 |
| 7 | Original project specification and mid-term report are referenced by `docs/Aakriti-Handoff.md` but are not in the repository; scope in §12 is taken from the handoff's summary | Treat §12 as a comparison to the handoff, not to the original documents |
| 8 | `defense/00_PROJECT_OVERVIEW.md` is referenced by earlier requests but absent | Not used |
