# Level 15 — Point Cloud Processing (hybrid branch only)

Status: **EXECUTED — technical PASS (independent audit); visual assessment CONDITIONAL PASS.** Complete background removal, global outward normal orientation, absolute accuracy and surface completeness are NOT_ESTABLISHED. Applies to the raw cloud of the hybrid branch only.
Object/session: Buddha-S01. Software: Open3D 0.19.0, NumPy, SciPy (`cKDTree`, `ndimage`), Matplotlib.
Evidence tags: **[R]** read from a run summary/CSV/script in this task, **[D]** from `docs/`/`STATUS.md`, **[C]** calculated here (formula given), **[I]** interpretation, **[3P]** standard theory (background), **[V]** direct visual inspection of a saved plot in this task, **n/a** not recorded.
All Level 15 scripts are project code; there is no `src/aakriti` module and no config file (parameters are constants in the scripts and recorded in each `summary.json`).

## 1. Objective and role in the pipeline
Prepare the raw dense cloud (636,440 points) for surface reconstruction by removing isolated and spatially detached points and by making the normals consistent, **without altering the surviving points' coordinates or colours**, and select the mesh input for Level 16.

## 2. Problem being addressed
- Poisson reconstruction fits a surface to *all* oriented points; stray background points create spurious surface pieces, and inconsistent normal signs create sheets or holes. The raw cloud contains far-field points (bounding-box diagonal 1.52 vs 1.0 for the sparse model; Level 14) and unvalidated normals.
- Cleaning risks **removing legitimate geometry** (fine details, thin structures, sparsely sampled but real surface): a filter cannot tell noise from valid low-density surface without a reference, so the procedure has to be conservative, documented and reversible (index mappings preserved).

## 3. Inputs and preceding dependencies
| Input | Detail |
|---|---|
| Raw dense cloud | `runs/dense-full-hybrid-20261219-131121-033119/fusion-geometric-20261219-134800-676818/fused.ply` (636,440 points, colours + normals; SHA-256 `6a98b2f6…1db8e86`) — Level 14 |
| Input verification | `runs/point-cloud-inputs-20261219-141605-363851` |
| Units | normalised, non-metric reconstruction units (Level 13) |
| Reference spacing | raw NN median 0.000612969 (full cloud, `summary.json`; 0.000611995 in the 50,000-sample Level 14 audit); cleaned-cloud NN median 0.000611413 (used as the reference spacing) |

## 4. Algorithmic and mathematical foundations
### 4.1 Neighbourhood analysis
For point \(p_i\) with \(k\) nearest neighbours \(N_k(p_i)\) (k-d tree, `scipy.spatial.cKDTree`, self excluded), the mean neighbour distance \(\bar d_i=\frac1k\sum_{q\in N_k(p_i)}\|p_i-q\|\) and the \(k\)-th neighbour distance \(d_i^{(k)}\) measure local sparsity; nearest-neighbour (NN) distance \(d_i^{(1)}\). Units are normalised units. Duplicates: points at zero NN distance (0 found).

### 4.2 Statistical outlier removal (SOR) — as implemented
With \(k=20\): global statistics \(\mu=\frac1N\sum\bar d_i\), \(\sigma=\mathrm{std}(\bar d_i)\); remove point \(i\) if
\[
\bar d_i>\mu+\alpha\sigma,\qquad \alpha=2.0 .
\]
The recorded threshold is \(\mu+2\sigma=0.005667848\). SOR assumes the distribution of \(\bar d_i\) is roughly Gaussian; heavy tails/variable density mean it removes sparsely sampled valid regions as well as noise, and only points that are *globally* unusually sparse.

### 4.3 Radius outlier removal — as implemented
Remove point \(i\) if it has fewer than \(m=8\) other points within radius \(r\): \(|\{q:0<\|p_i-q\|\le r\}|<8\). The radius was chosen empirically as the **99th percentile of the 8th-neighbour distance**, \(r=0.004007639\); by construction this flags about 1 % of points (observed 6,365/636,440 = 1.0 %). It therefore measures *local* sparsity relative to the cloud's own density, not absolute noise.

### 4.4 Spatial clustering / connected components — as implemented (not DBSCAN)
Occupied voxels (voxel edge \(v=0.0025448743\), grid 167×172×273) are connected with **26-connectivity** (`scipy.ndimage` labelling) and points inherit the component label. A component is **removable** only if all hold: ≤ 100 points; distance to the dominant component ≥ 2 voxel widths (0.005089749); and it lies outside a **protected region** (expanded robust bounding box). Other components are preserved even if small.

### 4.5 Normal estimation, covariance analysis and orientation [3P] vs implementation
- *Theory:* the local normal is the eigenvector of the smallest eigenvalue of the neighbourhood covariance \(C=\frac1k\sum(q-\bar q)(q-\bar q)^\top\); its **sign is ambiguous** (\(\pm n\)) and must be resolved by a global rule (viewpoint, minimum spanning tree propagation) for Poisson.
- *Implementation:* **no covariance/PCA estimation and no global orientation were performed.** The normals come from COLMAP's fusion (averaged from PatchMatch normals). Level 15 (i) normalises them to unit length and (ii) checks **local sign consistency** and corrects only strongly supported cases (§5 step 5).

### 4.6 Voxel downsampling
Points in each voxel (edge 0.001222826 \(=2\times\) the cleaned NN median) are replaced by their arithmetic **centroid**, mean colour and normalised mean normal (fallback when the mean normal's norm < 0.80): \(\tilde p_V=\frac1{|V|}\sum_{p\in V}p\). This changes coordinates (aggregation displacement recorded) and reduces point count.

## 5. Actual implementation workflow
1. **15.1 inputs** (`verify_level15_inputs.py`): raw cloud hash, count, finite values, colours/normals, NN reference (NN median in the verifier is hard-coded).
2. **15.2 diagnostics** (`run_level15_diagnostics.py`): full-cloud k-d tree (k=20; 8th-neighbour distance), distance distributions, a robust-bounding-box flag (P0.5–P99.5 per axis: 19,068 points, 2.996 %, diagnostic only), plots.
3. **15.3 outlier comparison** (`run_level15_outlier_removal.py`): candidates `sor_sigma2` and `radius_p99` generated independently from the raw cloud; **they were not combined** (`combined_filter_generated: false`); `selected_candidate` is null in the run (selection recorded in the documentation).
4. **15.4 clustering** (`run_level15_clustering.py`): applied to the SOR output; 68 components; 21 removed.
5. **15.5 normals and voxel** (`run_level15_normal_preparation.py`): unit-normalise; for each point, over its 12 nearest neighbours within r = 0.002497428, a neighbour is an *eligible tangent neighbour* if \(|n_i\!\cdot n_j|\ge0.85\) and both \(|n\cdot\hat u|\le0.35\) (the neighbour lies near the point's tangent plane); the point's sign is flagged if ≥ 6 eligible neighbours exist and ≥ 90 % have \(n_i\!\cdot n_j<0\); flips are capped at 1 % of points; 13 were applied. Then voxel downsampling (§4.6) for the fallback candidate.
6. **15.8 audit** (`verify_level15_checkpoint.py`): independent recomputation.
Seeds 42, 4 workers.

## 6. Scripts and source modules
| File | Responsibility |
|---|---|
| `scripts/verify_level15_inputs.py` | 15.1 gate (hard-coded Buddha NN median) |
| `scripts/run_level15_diagnostics.py` | 15.2 neighbourhood diagnostics and plots |
| `scripts/run_level15_outlier_removal.py` | 15.3 SOR and radius candidates |
| `scripts/run_level15_clustering.py` | 15.4 voxel connected components |
| `scripts/run_level15_normal_preparation.py` | 15.5 normals, flips, voxel candidate, plot |
| `scripts/verify_level15_checkpoint.py` | 15.8 independent audit |

## 7. Parameters and documented rationale
| Parameter | Value | Rationale in the repository |
|---|---|---|
| SOR neighbours / \(\alpha\) | 20 / 2.0 | "selected standard deviation multiplier 2.0"; no further justification; selected over radius as below |
| Radius | P99 of 8th-neighbour distance = 0.0040076391, min 8 neighbours | empirical percentile; removal fraction fixed by construction |
| SOR vs radius | SOR chosen | "removed fewer points, reduced maximum NN distance further, and showed better potential preservation of fine geometry" |
| Voxel size (clustering) | 0.0025448743 (≈ 4.2× NN median) | not justified |
| Max removable component | 100 points | not justified |
| Min gap to dominant | 2 voxel widths | not justified |
| Protected region | expanded robust bounding box [(−0.2251, −0.1730, −0.2912), (0.1573, 0.1467, 0.3506)] | preserve the object body |
| Normal neighbourhood | k=12, radius 0.0024974 | not justified |
| Eligibility / consensus | \(|\cos|\ge0.85\), tangent offset ≤ 0.35, ≥ 6 votes, ≥ 90 % opposite, max flips 1 % | conservative; not tuned |
| Voxel (downsampling) | 0.0012228 = 2 × 0.000611413 | multiple of cleaned NN median |
| Normal fallback | mean-normal norm < 0.80 | stated |
All thresholds are "provisional heuristics" (`LEVEL_15.md`) set after inspecting this cloud.

## 8. Experimental methodology
1. Characterise the raw cloud (§9.1) and its local sparsity.
2. Generate two alternative outlier filters from the same raw cloud and compare counts, overlap, extents and extreme NN distance (no ground truth).
3. Apply clustering conservatively to the chosen SOR output; keep a protected region and a dominant-component reference.
4. Prepare normals by local consistency (no re-estimation); generate a downsampled fallback.
5. Verify preservation: coordinates, colours and original indices of every retained point; raw cloud unchanged.
Evidence is internal (counts, NN statistics, plots); there is no reference geometry, so "noise" and "valid surface" cannot be distinguished objectively.

## 9. Quantitative results [R]
### 9.1 Raw cloud characteristics (`point-cloud-outliers-…/summary.json`)
| Property | Value |
|---|---|
| Points / exact duplicates | 636,440 / 0 |
| Extent (x, y, z) | 1.1059, 0.5264, 0.9055 |
| NN distance min / p01 / p05 / p25 / median / p75 / p95 / p99 / max | 5.7e-6 / 0.000135 / 0.000237 / 0.000442 / 0.000613 / 0.000818 / 0.001269 / 0.001939 / **0.4422** |
| NN mean / std | 0.000681 / 0.001143 |
| Robust-box flag (P0.5–P99.5 per axis) | 19,068 points (2.996 %), diagnostic only |
The NN maximum (0.442) is about 720× the median [C = 0.4422/0.000613], caused by a few far points.

### 9.2 Cleaning candidates (all recorded)
| Candidate | Method / parameters | Points kept | Removed | Retention vs raw | Extent (x, y, z) | NN p95 | NN max | Runtime | Status |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| Raw | — | 636,440 | — | 100 % | 1.106, 0.526, 0.905 | 0.001269 | 0.44218 | — | input |
| `sor_sigma2` | SOR k=20, α=2, thr 0.0056678 | 633,604 | 2,836 | 99.5544 % | 0.425, 0.437, 0.693 | 0.001249 | 0.026516 | 1.792 s | carried forward |
| `radius_p99` | radius 0.0040076, ≥8 nbrs | 630,075 | 6,365 | 98.9999 % | 0.430, 0.464, 0.700 | 0.001226 | 0.035631 | 1.828 s | not carried forward |
| SOR + clustering (**primary**) | + 21 components removed (545 pts) | **633,059** | 3,381 | **99.4688 %** | **0.392, 0.336, 0.690** | 0.001249 | **0.005254** | 8.796 s | **selected** (`full_resolution.ply`) |
| Voxel downsample (fallback) | edge 0.0012228, centroid | 381,259 | 251,800 [C = 633,059 − 381,259] from cleaned | 60.2249 % of cleaned; 59.90 % of raw [C] | — | — | — | within 19.43 s | fallback, never meshed |
Filter overlap: both 2,630; SOR-only 206; radius-only 3,735; union 6,571 (radius flags 2.2× more points than SOR [C = 6,365/2,836]). Maximum-NN reduction raw → primary: 98.81 % [C = 1 − 0.005254/0.44218; `LEVEL_15_RUN.md`].

### 9.3 Clustering (`point-cloud-clustering-…/clusters.csv`) [R]
68 components: dominant 632,167 points (99.77 % of the cleaned-SOR cloud [C = 632,167/633,604]); **21 `candidate_remove`** components with 1–78 points each (545 points total); **47 preserved** components holding 633,059 points (the dominant plus 46 others totalling 892 points [C = 633,059 − 632,167]); 44 preserved components have ≤ 100 points but lie in/at the protected region or within the gap limit, so they were kept. Clustering reduced the y-extent 0.437 → 0.336 and x-extent 0.425 → 0.392 while removing only 0.086 % of points [C = 545/633,604] — the removed specks sat at the periphery.

### 9.4 Normals (`point-cloud-normals-…`) [D, `LEVEL_15_RUN.md`]
| Metric | Before | After |
|---|---:|---:|
| Mean signed dot (near neighbour pairs) | 0.888303596 | 0.888371737 |
| Negative-dot pairs | 1.471437 % | 1.467853 % |
| Opposite tangent pairs (eligible) | 3,887 (0.106767 %) | 3,713 (0.101988 %) |
| Strong flip candidates | 13 | 0 |
Flips applied: 13 (0.0021 % of points [C = 13/633,059]); the 1 % cap would allow 6,330. Opposite tangent pairs fell 4.48 % [C = 1 − 3,713/3,887]. After normalisation the normals are unit length.

### 9.5 Voxel comparison [D]
Voxel edge 0.001222826; 381,259 points; aggregation displacement median 0.000286, P95 0.000668, max 0.001237 (normalised units); fallback normals 3,279 (0.86 % of voxel points [C = 3,279/381,259]).

### 9.6 Runtimes [R]
Input verification 1.406 s; diagnostics 9.484 s; outlier comparison 13.079 s (candidates 1.792 s and 1.828 s); clustering 8.796 s; normal preparation 19.430 s; independent audit 6.008 s (sum 58.2 s [C]); excludes development and review.

## 10. Significant observations and research findings
1. **[O]** A very small fraction of points determines the raw extent: removing 0.53 % of points (3,381) reduces the extent from (1.106, 0.526, 0.905) to (0.392, 0.336, 0.690) and the maximum NN distance by 98.8 %. **[V]** In the raw-cloud diagnostic plot the statue is a compact body surrounded by a sparse spray of stray points and low-density speckle around the base, with a few far points above the head.
2. **[O/V] Noise vs valid geometry.** SOR flagged 2,836 points; radius flagged 6,365 (2.2×) — of these, 3,735 are flagged by radius only. **[V]** In `outlier_comparison_full.png` the SOR removals (red) lie mostly outside the body (around the base and stray points above the head), whereas the radius removals additionally appear scattered on and inside the statue's silhouette and pedestal. **[I]** The radius-only points are locally sparse but not statistically extreme; some may be genuine fine-detail or edge samples, others noise. No reference exists to decide. This is why the project chose SOR (fewer removals, more conservative). The radius count is also partly an artefact of the P99 setting (≈1 % by construction).
3. **[O]** Clustering after SOR removed only 545 points in 21 tiny components (≤ 78 points each) far from the dominant body; 46 other small components (892 points) were *kept* by the protected-region and gap rules. **[V]** In the cluster figure the removed clusters are small and mostly at the periphery/below the pedestal, and the cleaned cloud looks nearly unchanged at plot scale.
4. **[O]** The normals were already mostly locally consistent (mean neighbour dot 0.888; 1.47 % opposite-sign pairs), so only 13 strong flips were justified; 3,713 opposite tangent pairs remain. **[I]** Remaining orientation noise and the lack of a global rule (no outward check) mean Poisson (Level 16) uses normals whose global sign has not been verified; its effect on the meshes was not isolated.
5. **[O]** Voxel downsampling would remove 40 % of points and displace survivors by up to 0.00124 (≈ 2 NN medians); because it moves coordinates and needs fallback normals for 0.86 % of voxels, the full-resolution cloud was chosen — **the downsampled cloud was never meshed, so the effect on meshes and on fine detail is unmeasured**.
6. **[O]** Colours, coordinates and original indices of every retained point are preserved (audit PASS); a mapping to the raw indices exists for every candidate.
7. **Selected mesh input:** the primary cloud `full_resolution.ply` (633,059 points): it keeps all retained measured coordinates, has the most conservative cleaning, and has the "favourable local normal consistency" recorded; the choice rests on these qualitative reasons, not on a numeric score.

## 11. Output artifacts and downstream dependencies
| Artifact | Location | Used by |
|---|---|---|
| **Primary mesh input** | `runs/point-cloud-normals-20261219-143948-701968/full_resolution.ply` (633,059 pts; SHA-256 `27948d08…ae8e6`) | **Level 16** (all meshes) |
| Fallback | `…/voxel_downsampled.ply` (381,259 pts; SHA-256 `b0f7ab9d…d2618`), `voxel_mapping.npz`, `full_resolution_indices.npz` | not used |
| Intermediate clouds | `point-cloud-outliers-…/{sor_sigma2,radius_p99}/cleaned.ply`; `point-cloud-clustering-…/cleaned.ply`, `clusters.csv`, `cluster_labels.npz` | comparison |
| Plots (6) | `point-cloud-diagnostics-…/{spatial_diagnostics,distance_distributions}.png`, `…outliers-…/{outlier_comparison_full,outlier_comparison_detail}.png`, `…clustering-…/cluster_comparison.png`, `…normals-…/normal_comparison.png` | documentation |
| Audit | `runs/point-cloud-audit-20261219-153605-290294/summary.json` (SHA-256 `7be429be…ffe`) | Level 16 pin |

## 12. Verification procedures and checkpoint status
Technical **PASS**: 5 experiment summaries and 21 recorded artifacts verified; 6 plots decoded (decoded, not interpreted); original coordinates and colours preserved; raw cloud SHA-256 unchanged; 13 normal flips verified; 633,059 voxel memberships verified; voxel centroid/colour/normal aggregation and displacement verified; recomputed NN metrics (`LEVEL_15_RUN.md`). Visual assessment CONDITIONAL PASS (text record; plots viewed in this task); visual review "PENDING" in every summary JSON.

## 13. Challenges and limitations
1. **No ground truth:** removal counts and NN statistics cannot tell noise from valid surface; radius-only removals may be legitimate detail (untested).
2. **Heuristic thresholds** (k, α, percentile, voxel/component sizes, protected region) chosen after inspecting this cloud; no sensitivity or ablation study; no config file.
3. **Incomplete background removal:** components attached to the statue (e.g. base contamination) cannot be removed by component analysis; contamination near the pedestal is recorded later (Level 16).
4. **Normals:** inherited from COLMAP; no PCA re-estimation, no global orientation; 3,713 opposite tangent pairs remain.
5. **Downsampling** displaces points and needs fallback normals; its mesh effect is unmeasured.
6. **Statistical filters assume homogeneous density;** density varies (Level 14).
7. **Selection is qualitative:** no numeric scoring of candidates; SOR and radius were not combined; the "selected" field is null in the run summary.
8. Distances are in normalised units; no metric meaning; no repeat runs (deterministic algorithms, seed 42).
9. Cleaned PLYs are 32 MB vs 17.2 MB for the raw cloud (format difference suspected, unverified).

## 14. Viva questions
1. **Why clean the dense cloud before meshing?** Stray and detached points produce spurious surface fragments in Poisson, and unreliable normals corrupt the implicit field; cleaning limits these while keeping measured geometry.
2. **Write the SOR rule.** For each point, take the mean distance to its 20 nearest neighbours \(\bar d_i\); remove if \(\bar d_i>\mu+2\sigma\) of all \(\bar d\) (threshold 0.005668 here); 2,836 points removed.
3. **How does radius outlier removal differ?** It removes points with fewer than 8 other points within radius \(r\) (P99 of 8th-neighbour distance = 0.004008); it is a local density test and by construction flags ≈1 %.
4. **Why choose SOR over radius?** SOR removed fewer points (2,836 vs 6,365), lowered the maximum NN distance more (0.0265 vs 0.0356), and appeared to preserve fine geometry better; the radius filter also flagged many points inside the body. The choice is qualitative.
5. **What clustering did you use and what did it remove?** Voxel connected components with 26-connectivity; only components ≤100 points, ≥2 voxel widths from the dominant component and outside a protected box were removable: 21 components, 545 points.
6. **What is the difference between noise removal and removing valid geometry?** A filter flags sparse or isolated points; valid fine-detail or edge samples can also be sparse, so without reference geometry removal counts cannot prove that only noise was removed — hence conservative parameters and preserved index maps.
7. **How are normals handled and what is unresolved?** COLMAP's normals are normalised; a neighbour-vote rule flipped 13 strongly inconsistent signs; there is no PCA re-estimation or global outward orientation, so 3,713 opposite tangent pairs remain and global orientation is NOT_ESTABLISHED.
8. **Explain PCA normal estimation and its sign ambiguity.** The normal is the eigenvector of the smallest eigenvalue of the local covariance; \(\pm n\) are equivalent, so a global orientation rule (viewpoint or propagation) is needed. This was not implemented.
9. **Why not use the voxel-downsampled cloud?** It removes 40 % of points, displaces survivors (up to 0.00124) and needs fallback normals; the full-resolution cloud preserves all retained measurements. The downsampled mesh was not evaluated.
10. **What evidence shows the raw data were preserved?** Raw SHA-256 unchanged, original coordinates/colours checked for every retained point, index mappings stored, audit PASS.
11. **What can you claim about cleaning quality?** Only that 0.53 % of points were removed, the extent and maximum NN distance shrank, and retained data are unaltered — not that all noise was removed or no valid surface lost.

## 15. Supporting evidence references
`scripts/{verify_level15_inputs,run_level15_diagnostics,run_level15_outlier_removal,run_level15_clustering,run_level15_normal_preparation,verify_level15_checkpoint}.py` (parameters and normal-flip logic read; no PCA code found); `docs/LEVEL_15.md`, `LEVEL_15_RUN.md`, `LEVEL_15_HANDOFF.md`, `STATUS.md` (Level 15 Checkpoint); `runs/point-cloud-{inputs-20261219-141605-363851, diagnostics-20261219-141840-843831, outliers-20261219-142217-111185, clustering-20261219-142538-239731, normals-20261219-143948-701968, audit-20261219-153605-290294}` (`summary.json`, `clusters.csv` read); plots viewed: `spatial_diagnostics.png`, `outlier_comparison_full.png`, `cluster_comparison.png`, `normal_comparison.png`; `defense/03_EXPERIMENT_RESULTS.md`, `defense/04_RESEARCH_FINDINGS.md` §9, `defense/06_FIGURE_CATALOG.md`.
