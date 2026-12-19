# Level 16 — Mesh Generation and Quality-Guided Optimization (hybrid branch only)

Status: **EXECUTED — technical PASS; independent audit PASS; visual assessment CONDITIONAL_PASS; the original total-area retention constraint FAILED for the selected mesh and a selection exception is documented.** Primary research mesh **M6A_edge_repair**; secondary demonstration mesh **M6B_dominant_component**. Meshing was performed **only for the hybrid branch and only for the full-resolution cleaned cloud**. Level 17 (formal mesh quality assessment) is **PENDING**; Level 16 provides diagnostics only. Absolute accuracy, scale, completeness, watertightness and self-intersection-freedom are NOT established.
Object/session: Buddha-S01. Software: Open3D 0.19.0 (screened Poisson, mesh utilities, ray casting), NumPy/SciPy.
Evidence tags: **[R]** read from a run summary/CSV/config/script in this task, **[D]** from `docs/`/`STATUS.md`, **[C]** calculated here (formula/source given), **[I]** interpretation, **[3P]** standard theory (background), **n/a** not recorded. No image of any mesh exists in the repository (`defense/06_FIGURE_CATALOG.md`); every visual statement below is a documented text record, not an inspected observation.
**Responsibility split:** Poisson reconstruction and basic mesh queries are Open3D's; the experimental workflow — candidate definitions (M0–M6B), density/support trimming rules, exact cleanup, edge repair, component isolation, the geometric agreement metrics, constraint evaluation, selection record and audit — is Aakriti's (`src/aakriti/mesh_optimization.py`, `scripts/run_level16_*.py`).

## 1. Objective and role in the pipeline
Convert the cleaned, oriented point cloud into a coloured triangle mesh and reduce *unsupported* (extrapolated) surface while measuring what each operation preserves or destroys, then select a primary research mesh with documented constraints. Output: the meshes consumed by the pending Level 17 assessment.

## 2. Problem being addressed
- Poisson reconstruction always produces a smooth, usually closed implicit surface: where data are missing it **extrapolates**. The resulting mesh contains surface far from any measurement, plus topological defects (non-manifold edges, fragments).
- Removing the extrapolated part opens holes and may remove genuine but sparsely sampled surface; repairs may change topology. Without reference geometry, quality can only be judged by agreement with the input cloud and by topology statistics — which has limits (§10, §13).

## 3. Inputs and preceding dependencies
| Input | Detail |
|---|---|
| Primary cloud | `runs/point-cloud-normals-20261219-143948-701968/full_resolution.ply` (633,059 points, colours, unit normals; SHA-256 `27948d08…ae8e6`) — Level 15 |
| Fallback cloud | `voxel_downsampled.ply` (381,259 points) — **never meshed** |
| Reference spacing | 0.000611412884 (cleaned NN median) — a constant measured on this cloud |
| Configuration | `configs/level16_mesh_optimization_v1.json` |
| Input verification | `runs/mesh-inputs-20261219-155104-084769` (hashes, coordinates, colours, normal lengths, NN spacing, resources; available RAM 3.41 of 15.26 GiB, below the provisional 6 GiB guard) |
| Units | normalised, non-metric |

## 4. Theoretical foundations
### 4.1 Point cloud vs polygonal mesh; topology
A **point cloud** is an unordered set \(P=\{p_i\}\) with attributes (no connectivity). A **triangle mesh** \(M=(V,E,F)\) stores vertices, edges and triangular faces; it approximates a surface and supports area, normals, topology and rendering. Euler characteristic \(\chi=|V|-|E|+|F|\) (2 for a closed genus-0 surface). Edge types by incident faces \(n_e\): **boundary** \(n_e=1\); **manifold** \(n_e=2\); **non-manifold** \(n_e>2\). A vertex is manifold if its incident faces form a single fan/disc. A mesh is **watertight** if it has no boundary edges and is edge-manifold (Open3D additionally requires vertex-manifold and orientable), **orientable** if a consistent face-winding exists. Degenerate faces have zero (or near-zero, \(\le10^{-12}\) here) area; duplicate vertices/faces coincide. Triangle area \(A_f=\tfrac12\|(b-a)\times(c-a)\|\), mesh area \(A(M)=\sum_fA_f\). **Connected components:** sets of triangles connected through shared vertices (`cluster_connected_triangles`).

### 4.2 Poisson and screened Poisson surface reconstruction [3P; Kazhdan–Bolitho–Hoppe 2006, Kazhdan–Hoppe 2013]
Given oriented samples \((p_s,n_s)\), the oriented normals are interpreted as samples of the gradient of an **indicator function** \(\chi\) (1 inside, 0 outside). A smoothed vector field \(\vec V(x)=\sum_s\!\sum_{o\in N(s)}\alpha_{o,s}F_o(x)\,n_s\) is built with kernel \(F\) on an adaptive octree, and \(\chi\) solves the Poisson equation
\[
\Delta\chi=\nabla\!\cdot\!\vec V ,\quad\text{equivalently}\ \min_\chi\int\|\nabla\chi-\vec V\|^2 .
\]
The **screened** variant adds a data term, \(\min_\chi\int\|\nabla\chi-\vec V\|^2+\alpha\sum_s\chi(p_s)^2\), so the surface is pulled toward the samples. The mesh is the iso-surface at the average value of \(\chi\) on the samples. Open3D returns a per-vertex **density** (sample-weight estimate); *low density marks surface supported by few samples (typically extrapolation).* Because the method is global, it **closes holes** and will invent surface across missing data. It requires consistent normal orientation: wrong signs create artefacts. Open3D parameters: `depth` (octree depth), `width` (0 = use depth), `scale` (ratio of the reconstruction cube to the bounding cube; 1.1), `linear_fit` (false).
**Octree depth and resolution:** depth \(d\) subdivides the reconstruction cube into \(2^d\) cells per axis; cell edge \(\approx\mathrm{scale}\cdot L/2^d\) with \(L\) the largest bounding-box side (0.690 for the cleaned cloud). Under that assumption (octree root cube = 1.1·L) depth 8 gives ≈ 0.00297 (4.9× reference spacing) and depth 9 ≈ 0.00148 (2.4×) [C; assumption not verified in Open3D internals]. Higher depth follows data more closely, increases vertices (≈ ×4 per +1 depth in this project), runtime and memory, and amplifies noise into surface detail and fragments.

### 4.3 Other algorithms
**Ball Pivoting, Delaunay/Alpha shapes and TSDF fusion were not evaluated.** The only COLMAP mention (Poisson/Delaunay mesher lines in the generated `run-colmap-*.sh`) is a COLMAP template that was never executed. All meshes here are Open3D screened Poisson at depth 8 or 9.

### 4.4 Implemented geometric agreement metrics (`mesh_optimization.py`) [R]
Let \(P\) be the 633,059 cloud points and \(M\) a mesh.
- **Cloud-to-mesh distance** \(d_{c\to m}(p)=\min_{x\in M}\|p-x\|\) (exact point-to-triangle distance by Open3D `RaycastingScene`), statistics: mean, median, RMSE \(=\sqrt{\overline{d^2}}\), P95, P99, max. Measures how well the mesh *covers* the data.
- **Mesh-to-cloud distance** from \(N=100{,}000\) area-weighted random surface samples \(s_k\) (seed 42): \(d_{m\to c}(s)=\min_i\|s-p_i\|\) — the distance to the **nearest cloud point** (not to a surface). Measures how well the cloud *supports* the mesh.
- **Coverage** \(=100\cdot\#\{p:d_{c\to m}(p)\le5\rho\}/|P|\) with \(\rho=0.000611412884\) (threshold 0.00305706).
- **Estimated unsupported surface** \(u=100\cdot\#\{k:d_{m\to c}(s_k)>8\rho\}/N\) (support threshold \(8\rho=0.004891303\)).
- **Surface-area retention** \(R_{total}=100\,A(M)/A(M_0)\).
- **Supported-area retention** (exploratory): \(A_{sup}(M)=A(M)\,(1-u/100)\), \(R_{sup}=100\,A_{sup}(M)/A_{sup}(M_0)\).
- **Vertex support distance:** for each vertex, the KD-tree distance to the nearest cloud point (used by M4).
**Limits:** the unsupported fraction is a count of samples (e.g. 0.018 % = 18 of 100,000 samples [C]); small values have resolution 0.001 % and large relative sampling uncertainty (≈ ±24 % for a count of 18 under Poisson noise [C]). The support threshold and the cloud are the same ones used to *build* the mesh and to *select* vertices (M4) — a circularity discussed in §10.

## 5. Actual implementation workflow (chronological, from run timestamps)
1. **16.1 input verification** — `mesh-inputs-20261219-155104-084769`.
2. **16.2 depth-8 Poisson pilot** — `mesh-poisson-pilot-…155905-799081`; **16.3 depth-8 diagnostics** — `mesh-diagnostics-…160141-199541` (full diagnostic incl. self-intersection, 140.965 s).
3. **16.4 depth-9 Poisson** — `mesh-poisson-depth9-…161137-938825`; depth-9 diagnostics attempted twice (`mesh-depth9-diagnostics-…161430-897416`, `…163045-761753`: **both directories empty**, cause not recorded) and then run as the "fast" variant (`…163400-837843`, 14.160 s) with self-intersection **deferred** (the original script calls `is_self_intersecting`; [I] the empty runs were probably aborted by that expensive step — inferred, not documented).
4. **16.5.1–16.5.3 trimming** — `mesh-optimization-…164231-398766`: M0 reference, M1–M3 density trimming, M4 joint density + support trimming; evaluation against the constraints.
5. **16.5.4 exact cleanup (M5)** — `mesh-topology-repair-…165345-601015` (parent M4).
6. **16.5.5 edge repair and component isolation (M6A, M6B)** — `mesh-component-repair-…165606-393971` (parent M5).
7. **16.7 selection** — `mesh-selection-…170653-030185`; **16.8 independent audit** — `mesh-audit-…170839-336986`.
Operations: `trim_mesh` removes **every triangle incident to a flagged vertex** and compacts the vertices (so a flagged vertex removes its whole fan, opening the boundary); exact cleanup merges coincident vertices, removes zero-area and duplicate faces; **edge repair** keeps, for every edge with more than two incident faces, the two largest-area faces and rejects the rest; **dominant-component isolation** keeps only the component with the most triangles.

## 6. Scripts and source modules
| File | Responsibility |
|---|---|
| `src/aakriti/mesh_optimization.py` | `build_removal_masks`, `trim_mesh`, `topology_metrics`, `sample_surface`, `evaluate_geometry`, `distance_statistics` |
| `scripts/verify_level16_inputs.py` | 16.1 |
| `scripts/run_level16_poisson_pilot.py`, `run_level16_poisson_depth9.py` | Poisson at depth 8 / 9 (saves mesh and per-vertex densities) |
| `scripts/run_level16_mesh_diagnostics.py` | depth-8 full diagnostics |
| `scripts/run_level16_depth9_diagnostics.py` (superseded), `…_fast.py` | depth-9 diagnostics (fast variant defers self-intersection) |
| `scripts/run_level16_density_trimming.py` | M0–M4 |
| `scripts/run_level16_topology_repair.py` | M5 |
| `scripts/run_level16_component_repair.py` | M6A, M6B |
| `scripts/select_level16_mesh.py` | selection record |
| `scripts/verify_level16_checkpoint.py` | independent audit |
| `scripts/view_level16_{raw_mesh,depth9_mesh,optimized_candidates}.py` | interactive viewers (save nothing) |

## 7. Parameters and documented rationale (`configs/level16_mesh_optimization_v1.json`)
| Parameter | Value | Rationale in the repository |
|---|---|---|
| Poisson depth | 8 (pilot), **9** (optimized) | "Depth 9 improves point-cloud agreement but increases triangle count, computational complexity and topology defects"; selected for optimization |
| Width / scale / linear fit / threads | 0 / 1.1 / false / 4 | Open3D defaults used; not justified further |
| Density percentiles | 1, 2, 5 (thresholds 7.3558, 8.0805, 8.5558) | exploratory trimming levels |
| Joint rule | density < P5 **AND** vertex distance > 8 × spacing (0.004891) | "AND reduces the risk of removing legitimate low-density geometry that remains close to observations" |
| Reference spacing | 0.000611412884 | cleaned NN median of this cloud (absolute constant) |
| Coverage / support multipliers | 5× / 8× | not justified |
| Surface samples / seed / threads | 100,000 / 42 / 4 | — |
| Near-zero area | 1e-12 | — |
| Constraints | cloud RMSE increase ≤ 5 %; cloud P95 increase ≤ 5 %; **total area retention ≥ 90 %** | "original optimization constraints"; the 90 % value is not justified |
| `component_removal` | **false** | applies to M1–M4; **M6B removes components** anyway (config/practice inconsistency) |
| Smoothing / hole filling / decimation | false | not performed |
| `self_intersection_check` | deferred | cost |

## 8. Experimental methodology
1. **Fixed input:** one cleaned cloud for all candidates.
2. **Reference:** M0 = raw depth-9 Poisson mesh; every candidate is evaluated with the same metrics (same samples, seed, thresholds) against the **same cloud**.
3. **Candidate chain:** each later candidate derives from a parent (M0→M1/M2/M3/M4→M5→M6A/M6B), with changes recorded as removed triangles, area retention relative to the parent and to M0, change in cloud RMSE/P95/coverage.
4. **Constraint evaluation** (RMSE, P95, total-area) was implemented for M0–M4 only; M5, M6A, M6B have no constraint block.
5. **Selection:** a recorded decision (primary/secondary) with rationale and an explicit exception, followed by an independent audit of hashes, geometry, colours, edge incidence and input preservation.
Evidence is internal consistency with the *same cloud*; there is no reference surface.

## 9. Quantitative results and comparative tables [R unless noted]
### 9.1 Meshing algorithm and depth comparison (same input cloud)
| Metric | Depth 8 (`mesh-poisson-pilot`, `mesh-diagnostics`) | Depth 9 = M0 (`mesh-poisson-depth9`, `…diagnostics-fast`) | Ratio / change [C] |
|---|---:|---:|---|
| Algorithm | Open3D screened Poisson | same | — |
| Vertices / triangles | 85,604 / 171,099 | 351,691 / 703,162 | ×4.11 / ×4.11 |
| Surface area | 0.5701701 | 0.5935867 | +4.1 % |
| Poisson runtime | 2.258 s (total 2.711 s) | 7.664 s (total 8.449 s) | ×3.39 |
| Peak process memory | 0.204 GiB | 0.393 GiB | ×1.93 |
| Cloud→mesh RMSE | 0.001060197 | 0.000857319 | −19.1 % |
| Mesh→cloud RMSE | 0.014397341 | 0.013818133 | −4.0 % |
| Boundary / non-manifold edges | 79 / 5 | 78 / 31 | — |
| Connected components (largest triangle share) | 11 (99.34 %) | 69 (99.17 %) | — |
| Duplicate / zero-area / near-zero-area | 0 vertices, 2 triangles / 0 / 18 | 2 vertices, 12 triangles / 4 / 110 | — |
| Vertex-manifold / orientable / watertight | true / false / false | true / false / false | — |
| Self-intersecting | **true** | NOT_EVALUATED (deferred) | — |
| Diagnostic runtime | 140.965 s (with self-intersection) | 14.160 s (without; not comparable) | — |
Depth 8 was **not optimized**.

### 9.2 Candidate experiments (complete list)
Columns: V vertices, T triangles, Comp components, Bnd boundary edges, NM non-manifold edges, A area, \(R_{M0}\)=100·A/A(M0) [C for M5–M6B], C2M RMSE (change vs M0 [C]), M2C RMSE, Cov coverage %, \(u\) unsupported %.
| ID | Algorithm / parameters | Input | Motivation | V | T | Comp | Bnd | NM | A | \(R_{M0}\) % | C2M RMSE (Δ) | C2M P95 (Δ) | M2C RMSE | Cov % | \(u\) % | Runtime | Constraints | Decision |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---|---|
| M0 | Poisson d9 raw | cloud | reference | 351,691 | 703,162 | 69 | 78 | 31 | 0.593587 | 100 | 0.000857319 | 0.001580 | 0.013818 | 98.3212 | 11.892 | 7.510 s | pass (ref) | reference |
| M1 | remove vertices with density < P1 (7.3558; 3,517 flagged) | M0 | mild trimming | 348,172 | 695,282 | 72 | 930 | 31 | 0.521573 | 87.868 | 0.000858123 (+0.09 %) | 0.001581 (+0.03 %) | 0.000877 | 98.3199 | 0.201 | 8.383 s | **FAIL** (area) | rejected |
| M2 | density < P2 (8.0805; 7,034) | M0 | stronger | 344,656 | 687,523 | 66 | 1,707 | 31 | 0.513836 | 86.565 | 0.001037736 (**+21.04 %**) | 0.001593 (+0.83 %) | 0.000777 | 98.2760 | 0.020 | 8.930 s | **FAIL** (RMSE, area) | rejected |
| M3 | density < P5 (8.5558; 17,585) | M0 | aggressive | 334,099 | 664,228 | 61 | 3,996 | 31 | 0.496180 | 83.590 | 0.001349848 (**+57.45 %**) | 0.001681 (**+6.40 %**) | 0.000706 | 97.9970 | 0.003 | 8.918 s | **FAIL** (RMSE, P95, area) | rejected |
| **M4** | density < P5 **AND** vertex dist > 0.004891 (3,708 flagged) | M0 | remove only low-density **and** unsupported vertices | 347,981 | 694,456 | 74 | 1,400 | 31 | 0.520337 | 87.660 | 0.000857320 (+0.0001 %) | 0.001580 (0.00 %) | 0.000824 | 98.3212 | 0.011 | 9.125 s | **FAIL** (area only) | best trimming; carried forward |
| M5 | M4 + merge 2 coincident vertices (2 colour conflicts), remove 4 zero-area and 12 duplicate faces | M4 | exact defect cleanup | 347,979 | 694,440 | 74 | 1,412 | 25 | 0.520331 | 87.659 | 0.000857320 | 0.001580 | 0.000823 | 98.3212 | 0.012 | 13.784 s | not evaluated | carried forward |
| **M6A** | M5 + edge repair: keep 2 largest-area faces per over-shared edge (38 triangles removed) | M5 | remove non-manifold edges | 347,979 | 694,402 | 77 | 1,474 | **0** | 0.520317 | 87.656 | 0.000857320 | 0.001580 | 0.000821 | 98.3212 | 0.018 | 30.573 s (M6A+M6B) | not evaluated; **total-area gate would fail** | **selected primary** (exception) |
| **M6B** | M6A + keep only the largest component (6,038 triangles removed from M5) | M6A | cleaner single-piece model | 344,687 | 688,402 | **1** | 1,140 | 0 | 0.515470 | 86.840 | 0.001358761 (**+58.49 %**) | 0.001659 (**+5.01 %**) | 0.000808 | 97.9365 | 0.017 | (above) | not evaluated; fails RMSE/P95 vs M5 | **demonstration only** |
Selected additional properties [R]: M0–M3 near-zero-area triangles: M0 110, M5 104, M6A 104, M6B 102; M6A: largest component 99.136 % of triangles, supported-area retention 99.4695 %, estimated unsupported area 9.366e-5; M6B: 98.5440 %, 8.763e-5. Vertex-manifold: M0 **true**; M6A and M6B **false** (21 and 14 non-manifold vertices; audit). Orientable and watertight: false for all. Self-intersection: NOT_EVALUATED for every depth-9 candidate. Triangles removed relative to parent [C]: M6A 38/694,440 = 0.0055 %; M6B 6,038/694,440 = 0.87 %; area lost M5→M6B 0.934 % [R: retention 99.066 %].

### 9.3 Decisive derived quantities [C]
| Quantity | Formula | Value |
|---|---|---|
| Flagged vertices removed by M4 vs density-only P5 | 3,708 / 17,585 | 21.1 % (78.9 % of the P5 low-density vertices lie within 8ρ of the cloud) |
| Area removed by M4 | A(M0) − A(M4) | 0.073249 (12.34 % of M0) |
| Estimated unsupported area of M0 | A(M0)·0.11892 | 0.070589 |
| Share of M4-removed area that is "unsupported" | 0.070589 / 0.073249 | 96.4 % |
| Supported area removed | 0.073249 − 0.070589 | ≈ 0.0027 = 0.51 % of the supported area (R_sup(M4) ≈ 99.5 %) |
| Supported retention M6A | A(M6A)(1−0.00018)/(A(M0)(1−0.11892)) | 99.470 % (matches the recorded 99.4695 %) |
| Mesh→cloud RMSE reduction M0→M6A | 1 − 0.000821197/0.013818133 | 94.06 % (recorded) |
| Unsupported reduction M0→M6A | 1 − 0.018/11.892 | 99.85 % (recorded) |
| Boundary growth M0→M4 / M0→M6A | 1,400/78 ; 1,474/78 | ×17.9 ; ×18.9 |
| Components M0→M5→M6A | 69 → 74 → 77 | trimming and repair create fragments |

## 10. Significant observations and optimization findings
1. **Effect of depth [O]:** increasing depth 8→9 lowers cloud→mesh RMSE by 19 % but multiplies vertices by 4.1, raises components from 11 to 69 and non-manifold edges from 5 to 31, and costs 3.4× time. Depth 8 was the only evaluated self-intersecting mesh (true); depth 9's self-intersection is unknown. The trade-off is fidelity versus fragments/defects; no depth-10 or intermediate depth was tried.
2. **Raw Poisson mesh is far from the data in places [O]:** M0's mesh→cloud RMSE (0.0138) is 16× its cloud→mesh RMSE (0.000857), and 11.89 % of sampled surface lies > 8ρ from any cloud point. [I] This is the signature of hole-closing extrapolation; it coexists with a small boundary count (78 edges), i.e. watertightness here is **not** evidence of fidelity.
3. **Density-only trimming (M1→M3) is monotone but harmful [O]:** more removal lowers mesh→cloud RMSE (0.000877→0.000706) and unsupported fraction, but raises cloud→mesh RMSE (+0.09 %, +21.0 %, +57.5 %), lowers coverage (98.320→97.997 %), opens boundary edges (930→3,996) and fails the area gate. Low-density vertices include genuine but sparsely sampled surface, so density alone cannot separate extrapolation from real detail. M2 and M3 are **rejected** for RMSE (and P95 for M3).
4. **Joint rule M4 [O]:** requiring low density **and** distance > 8ρ flags 3,708 vertices (21 % of the P5 set) and leaves cloud→mesh RMSE, P95 and coverage **identical to M0** to 7 significant figures while dropping the unsupported fraction to 0.011 %. It fails only the total-area gate (87.66 % < 90 %).
5. **Circularity caveat [I, derived from the code]:** M4 removes vertices whose nearest-cloud-point distance exceeds 8ρ, and the evaluation counts surface samples whose nearest-cloud-point distance exceeds the same 8ρ against the same cloud. Hence the near-elimination of the unsupported fraction (11.892 %→0.011 %), the 94 % mesh→cloud RMSE reduction and "unchanged" cloud→mesh RMSE are **largely guaranteed by construction** (removed triangles are, by selection, far from every cloud point, so they cannot affect cloud→mesh distances). These numbers demonstrate that the rule does what it was designed to do, **not** that the result is closer to the true object. The data show no independent evidence regarding the true surface.
6. **Exact cleanup M5 [O]:** removes 2 duplicate vertices, 4 zero-area and 12 duplicate faces; non-manifold edges 31→25; no geometric change (cloud RMSE change from M4 recorded as 0.0 %).
7. **Edge repair M6A [O]:** eliminates the remaining 25 non-manifold edges by deleting 38 triangles (0.0055 %), with geometric agreement unchanged. **New defects:** boundary edges rise 1,412→1,474, components 74→77, and the mesh is **not vertex-manifold** (21 non-manifold vertices; M0 was vertex-manifold). Repairs therefore trade one defect class for another.
8. **Component isolation M6B [O]:** one component (cleaner silhouette per the text record), fewer boundary edges (1,140) and fewer near-zero faces (102), but cloud→mesh RMSE **+58.49 %** and P95 **+5.01 %** versus M5 and coverage −0.38 pp: some removed components were supported by cloud points. **[I]** Detached fragments (near the ears and base per the text record) may be real surface, contamination or both; the metrics cannot tell. M6B's removal was *not* covered by the `component_removal: false` config flag.
9. **Selection [D]:** **M6A primary** — preserves cloud agreement, removes all non-manifold edges, reduces unsupported surface, avoids indiscriminate component removal. **M6B demonstration** — cleaner visual appearance, but it fails the geometric-preservation criterion relative to M5, so it cannot be the research mesh. M6A/M6B were selected *separately* because the roles (research vs display) have conflicting criteria.
10. **Exception to the selection criteria (not omitted):** the original constraint set (cloud RMSE ≤ +5 %, P95 ≤ +5 %, total area ≥ 90 %) was met only by M0 (the reference). Every trimmed candidate fails the **area** gate (83.6–87.9 %), including the selected lineage: M6A's total area is **87.656 % of M0** [C; not recorded for M5/M6A/M6B]. `mesh-selection-…/summary.json` records `original_area_retention_constraint: FAIL`, `selection_exception: DOCUMENTED`, reason "Removed surface was predominantly poorly supported by the reconstructed point cloud." The supporting numbers: removed area 12.3 % of which ≈ 96 % is estimated unsupported (§9.3); supported-area retention 99.47 %, an *exploratory alternative* that "does not retroactively make the original experiment pass" (`LEVEL_16.md`).
11. **Two retention figures, two meanings:** total-area retention (87.66 %) measures how much *surface* remains relative to the raw mesh (including extrapolated surface); supported-area retention (99.47 %) measures how much *data-supported* surface remains. `STATUS.md` quotes the latter only; the unmet 90 % criterion concerns the former.
12. **Resolution of the unsupported estimate [C]:** 0.018 % = 18 samples, 0.011 % = 11, 0.003 % = 3; differences among M4 (0.011), M5 (0.012), M6A (0.018) and M6B (0.017) are 1–7 samples and not meaningful.
13. **Visual record [D]:** recognisable statue shape and proportions; robe folds, pedestal ornaments and major hand structures visible; facial features rough; M6A keeps detached fragments near the ears and base; M6B has a cleaner silhouette; residual contamination near the pedestal; underside incomplete; valid vertex colours (RGB 0.039–1.0). No mesh image was inspected for this document.

## 11. Output artifacts and downstream dependencies
| Artifact | Location | Role |
|---|---|---|
| **M6A_edge_repair.ply** (+ `_mapping.npz`, `.json`) | `runs/mesh-component-repair-20261219-165606-393971/` (SHA-256 `f4512aa1…79ac`) | **primary research mesh** → Level 17 |
| **M6B_dominant_component.ply** | same run (SHA-256 `3a3bc69b…72e`) | demonstration mesh |
| M5 | `mesh-topology-repair-…165345-601015/M5_exact_repair.ply` (SHA-256 `9732200f…25ef9`) | parent |
| M0 raw depth 9; depth 8 | `mesh-poisson-depth9-…/raw_mesh.ply`; `mesh-poisson-pilot-…/raw_mesh.ply` (+ `vertex_densities.npy`) | reference |
| M1–M4 | `mesh-optimization-…164231-398766/candidates/M*.ply`, `comparison.csv`, `summary.json` | evidence |
| Selection / audit | `mesh-selection-…170653-030185/summary.json` (SHA-256 `e871f31b…`), `mesh-audit-…170839-336986/summary.json` (SHA-256 `4d54dbb3…`) | records |
| Empty runs | `mesh-depth9-diagnostics-…161430-897416`, `…163045-761753` | undocumented, no outputs |
Meshes carry vertex colours (no UV texture).

## 12. Verification procedures and checkpoint status
- Input verification PASS; Poisson and diagnostics runs PASS; M5 `input_preservation: PASS`; selection PASS.
- **Independent audit PASS** (`mesh-audit-…170839-336986`, 11.754 s): 9 experiment summaries, 14 pinned files, 2 selected meshes (hashes, geometry, colours, duplicate geometry, edge incidence, connectivity, input preservation). It does not reproduce distance measurements.
- Visual assessment CONDITIONAL_PASS (text); `visual_assessment: PENDING` in the repair summary.
- Unmet or deferred: original total-area constraint FAIL (documented exception); watertight/orientable/vertex-manifold false; self-intersection deferred to Level 17; absolute accuracy, scale, completeness NOT_ESTABLISHED; UV texture NOT_IMPLEMENTED; baseline (dense/mesh) comparison NOT_PERFORMED.

## 13. Challenges and limitations
1. **Self-referential evaluation:** all geometry metrics compare the mesh with the cloud that built it; M4's removal rule and the unsupported metric share the same threshold and cloud (§10 item 5). No independent reference exists.
2. **Unmet criterion:** the 90 % total-area gate fails for every trimmed candidate; the selected mesh relies on a documented exception whose justification is the circular "unsupported" notion.
3. **Topology defects remain:** 1,474 boundary edges, 77 components, 21 non-manifold vertices, 104 near-zero-area faces; not watertight or orientable.
4. **Repairs create new defects** (vertex non-manifoldness, extra components, boundary growth); valid geometry may be lost by trimming/component removal (M6B +58 % RMSE).
5. **Artificial hole filling/extrapolation** by Poisson in the raw mesh (11.9 % unsupported); trimming opens holes; neither is confirmed against the object (underside incomplete).
6. **Limited candidate space:** one algorithm (Poisson), two depths, no alternatives (Ball Pivoting/Delaunay), no downsampled-input mesh, no smoothing/decimation/hole filling, depth 8 never optimized.
7. **Self-intersection** unevaluated at depth 9 (evaluated only at depth 8: true); two diagnostic runs failed silently.
8. **Hard-coded, cloud-specific constants** (reference spacing, thresholds) and a 3.4 GiB RAM guard warning; config key `component_removal: false` contradicts M6B.
9. **No images** of any mesh; visual claims are text records; vertex colours are not photographic textures.
10. **Single object/run; no repeat runs;** Poisson is deterministic given inputs but alternative parameters were not explored; depth effect on fine detail (e.g. face) unmeasured.
11. **Level 16 diagnostics are not the Level 17 assessment**, which is pending.

## 14. Research contribution assessment
| Aspect | Classification |
|---|---|
| Screened Poisson, Open3D mesh primitives | **standard third-party algorithms** (not contributions) |
| M0–M6B candidate workflow; density/support trimming rule (M4); exact cleanup; edge repair; dominant-component isolation; metric definitions; constraint evaluation; selection record; audit | **project-specific experimental workflow — implemented** |
| M4 behaves as designed (removes low-density, cloud-unsupported vertices; cloud→mesh error unchanged) | **verified** (internal, partly by construction) |
| M6A removes all non-manifold edges with negligible geometric change | **verified** |
| M6A is closer to the true object / more accurate / more complete | **not established** (no reference) |
| Improvements visible in renders, cleaner silhouette of M6B | **documented text only; unverified** (no image) |
| Watertight, manifold, self-intersection-free mesh; Level 17 assessment | **not achieved / pending** |
| Quality-guided *selection* with constraints | **implemented, with an unmet constraint and a documented exception** |
| Comparison against baseline (SIFT/learned) meshes or a downsampled-input mesh | **not performed** |
Internal geometric consistency (agreement with its own cloud) must not be reported as reconstruction accuracy.

## 15. Viva questions
1. **Explain Poisson surface reconstruction.** Oriented normals define a vector field \(\vec V\); the indicator function \(\chi\) satisfies \(\Delta\chi=\nabla\cdot\vec V\) (least-squares match of \(\nabla\chi\) to \(\vec V\)); the mesh is an iso-surface. The screened version adds a term pulling \(\chi\) to the samples.
2. **What does octree depth control, and what happened from depth 8 to 9?** Resolution (\(2^d\) cells per axis): vertices ×4.1, cloud→mesh RMSE −19 %, but components 11→69, non-manifold edges 5→31, runtime ×3.4.
3. **Why does Poisson create unsupported surface?** It solves a global problem and closes holes, extrapolating over missing data; M0 has 11.89 % of sampled surface farther than 8× spacing from any cloud point.
4. **Define cloud-to-mesh and mesh-to-cloud distances.** Cloud→mesh: exact distance from each cloud point to the nearest mesh triangle (coverage); mesh→cloud: distance from 100,000 area-weighted surface samples to the nearest cloud *point* (support). RMSE \(=\sqrt{\overline{d^2}}\).
5. **What are boundary, non-manifold edges, and watertightness?** Edges with 1, >2 incident faces; watertight means no boundary and manifold (Open3D also needs vertex-manifold and orientable). M6A has 1,474 boundary edges, 0 non-manifold edges, 21 non-manifold vertices; not watertight.
6. **Why did density-only trimming fail?** Low-density vertices include genuine sparsely sampled surface: M3 raised cloud→mesh RMSE by 57 %, lowered coverage and opened 3,996 boundary edges; M2 (+21 %) and M3 were rejected.
7. **How does M4 differ and what does it remove?** It requires low density **and** distance > 8× spacing: 3,708 vertices (21 % of the P5 set); cloud→mesh error unchanged, unsupported 11.89→0.011 %, but 12.3 % of the area is removed.
8. **Is M4's improvement independent evidence of fidelity?** No. The removal criterion and the unsupported metric use the same cloud and the same 8× threshold, so the reduction is largely by construction; it shows rule behaviour, not agreement with the true surface.
9. **Why did you also try M5 and M6A?** Exact duplicates/degenerate faces and non-manifold edges break meshing tools and quality assessment; M5 merged 2 vertices and removed 16 faces; M6A deleted 38 triangles to remove all non-manifold edges (and introduced vertex non-manifoldness, more boundary and components).
10. **Why did M6B fail as a research mesh?** Keeping only the largest component raised cloud→mesh RMSE by 58.49 % and P95 by 5.01 % (>5 %) relative to M5 and lowered coverage; some removed pieces were supported by data. It is retained for visual demonstration.
11. **Which quality constraints were specified and which were met?** RMSE ≤ +5 %, P95 ≤ +5 %, area ≥ 90 %. Only M0 passes; M1–M4 fail the area gate (83.6–87.9 %); M2, M3 also RMSE; the selected M6A has area 87.66 % and was chosen by a documented exception.
12. **Explain the exception honestly.** Removed surface (12.3 % of area) is estimated to be ≈ 96 % unsupported by the cloud, and supported-area retention is 99.47 %, so the failed total-area gate mostly reflects removal of extrapolated surface — but "unsupported" is defined from the same cloud, so this does not prove the removed surface was non-physical.
13. **Total-area vs supported-area retention?** Total: A(M)/A(M0) = 87.66 %; supported: A(M)(1−u)/[A(M0)(1−u₀)] = 99.47 %; the former answers the original criterion, the latter is an exploratory alternative that does not make it pass.
14. **Which meshing algorithms were evaluated?** Only Open3D screened Poisson (depths 8 and 9). Ball Pivoting, Delaunay and TSDF were not evaluated; a downsampled cloud was never meshed.
15. **What remains unresolved and what is Level 17?** Not watertight/orientable, depth-9 self-intersection unknown, no accuracy/scale/completeness, no images; Level 17 (formal mesh quality assessment) is pending and not implemented.

## 16. Supporting evidence references
`src/aakriti/mesh_optimization.py`; `scripts/{verify_level16_inputs,run_level16_poisson_pilot,run_level16_poisson_depth9,run_level16_mesh_diagnostics,run_level16_depth9_diagnostics,run_level16_depth9_diagnostics_fast,run_level16_density_trimming,run_level16_topology_repair,run_level16_component_repair,select_level16_mesh,verify_level16_checkpoint}.py`; `configs/level16_mesh_optimization_v1.json`; `docs/LEVEL_16.md`, `LEVEL_16_RUN.md`, `LEVEL_16_HANDOFF.md`, `LEVEL_17_HANDOFF.md` (future), `STATUS.md` (Level 16 Checkpoint); `runs/mesh-{inputs-20261219-155104-084769, poisson-pilot-20261219-155905-799081, diagnostics-20261219-160141-199541, poisson-depth9-20261219-161137-938825, depth9-diagnostics-20261219-161430-897416 (empty), depth9-diagnostics-20261219-163045-761753 (empty), depth9-diagnostics-fast-20261219-163400-837843, optimization-20261219-164231-398766, topology-repair-20261219-165345-601015, component-repair-20261219-165606-393971, selection-20261219-170653-030185, audit-20261219-170839-336986}` (`summary.json`, `comparison.csv` read); Kazhdan, Bolitho, Hoppe (2006) Poisson Surface Reconstruction; Kazhdan & Hoppe (2013) Screened Poisson Surface Reconstruction; `defense/03_EXPERIMENT_RESULTS.md` §2 L16, `defense/04_RESEARCH_FINDINGS.md` §10, `defense/05_LIMITATIONS.md` §9, `defense/06_FIGURE_CATALOG.md`.
