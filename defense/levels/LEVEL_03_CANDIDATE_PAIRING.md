# Level 3 — Candidate Image-Pair Generation

Status: **IMPLEMENTED — technical PASS (stages 3.1–3.4); mask approval PENDING; geometric verification not part of this level.**
Object/session: Buddha-S01, 96 images (35 bottom / 33 mid / 28 top), 46 review-flagged masks, 0 excluded.
Evidence tags: **[R]** read from a run file in this task, **[D]** from `docs/`/`STATUS.md`, **[C]** calculated here (formula given), **[I]** interpretation, **n/a** not recorded.
The measurements (HOG, histograms, dHash) use OpenCV/NumPy primitives; the weighting, pair policy and verification are project-specific.

## 1. Objective and role in the pipeline
Reduce the 4,560 possible image pairs to a **deterministic set of candidate pairs** that should contain the overlapping views needed for matching, while preserving every other pair as a **recovery set**. The candidate manifest is the shared pair list for the classical and learned branches (Levels 6–10), so both are compared on identical pairs.

## 2. Problem being addressed
- Matching, RANSAC and pair-quality extraction scale linearly with the number of pairs; matching all 4,560 pairs is mostly wasteful because most pairs of a rotating-object sequence do not overlap.
- Camera poses and angles are unknown, so overlap cannot be computed geometrically; pairing must use proxies: sequence order within a ring and appearance similarity of the foreground.
- The reduction must keep the image graph **connected**, including links across the three height rings, otherwise the reconstruction would split into separate models.

## 3. Input requirements and dependencies
| Input | Detail |
|---|---|
| Working images (96) and catalog | Level 1 (`data/processed/…`, `aakriti.sqlite`) |
| Foreground masks (96) | Level 2 `masking-full-u2net-20261218-145549-645721` (provisional; 46 flagged) |
| Preview IDs / ring / `filename_order` | Level 1 contact-sheet order (ascending filename within ring) |
| Pinned input verification | `runs/pairing-inputs-20261218-161151-801359` (`input_manifest.csv` SHA-256 `d14ed105…2204`) |
| Libraries | OpenCV 4.11.0, NumPy 1.26.4, NetworkX 3.6.1 (graph check), Matplotlib |

## 4. Algorithms and mathematical foundations
### 4.1 Exhaustive pairs
Each of the \(N\) images can pair with \(N-1\) others, and every unordered pair is counted twice, so
\[
\binom{N}{2}=\frac{N(N-1)}{2},\qquad N=96:\ \frac{96\cdot 95}{2}=4{,}560 .
\]
By ring (counted in the similarity run): bottom–bottom \(\binom{35}{2}=595\), mid–mid \(\binom{33}{2}=528\), top–top \(\binom{28}{2}=378\), bottom–mid \(35\cdot33=1{,}155\), bottom–top \(35\cdot28=980\), mid–top \(33\cdot28=924\); sum 4,560 [C, matches the recorded ring-pair counts]. Downstream matching/verification work is proportional to the pair count, so keeping 934 pairs corresponds to \(4{,}560/934=4.88\times\) fewer pairs [C]; this is a pair-count ratio, **not a measured speed-up**.

### 4.2 Foreground similarity (`foreground_similarity.py`)
For each image, the foreground bounding box is cropped (mask applied) and four descriptors are computed:
| Descriptor | Computation | Similarity \(s\in[0,1]\) | Weight |
|---|---|---|---:|
| HOG | grayscale crop (background pixels set to the foreground median), resized to 128×128 (area interpolation); `HOGDescriptor` window 128, block 16, stride 8, cell 8, 9 bins → \(15^2\cdot36=8{,}100\) dimensions, L2-normalised | cosine \(h_a\cdot h_b\) | 0.40 |
| Foreground dHash | same neutralised crop resized to 17×16, bit \(=[p_{x+1}>p_x]\) → 256 bits | fraction of equal bits \(=1-d_H/256\) | 0.30 |
| HSV histogram | 12×8×8 = 768 bins over **foreground pixels only**, normalised to sum 1 | histogram intersection \(\sum_i\min(h_a^i,h_b^i)\) | 0.20 |
| Aspect ratio | foreground bbox width/height | \(\min(r_a,r_b)/\max(r_a,r_b)\) | 0.10 |
\[
S_{ab}=0.40\,s_{\mathrm{HOG}}+0.30\,s_{\mathrm{dHash}}+0.20\,s_{\mathrm{HSV}}+0.10\,s_{\mathrm{aspect}} .
\]
Each component is clipped to [0,1]. This is **appearance retrieval**, not geometric verification; none of these descriptors is pose-invariant.

### 4.3 Candidate selection policy (`candidate_pairs.py`)
Let images in a ring be ordered by `filename_order` \(0,\dots,n-1\).
1. **Sequential neighbours (window \(w=3\)):** pairs \((i,i+k)\), \(k=1..3\). Count per ring \((n-1)+(n-2)+(n-3)\).
2. **Proposed loop closure:** indices beyond the end wrap modulo \(n\), joining the last and first views: \(1+2+3=6\) pairs per ring. It assumes the ring is a closed full turn in filename order — **a hypothesis, not verified**.
3. **Ring retrieval (adjacent rings, top-6):** for every image and each *other* ring at ring-level distance 1 (bottom↔mid, mid↔top), take the 6 targets with the highest \(S\).
4. **Ring retrieval (non-adjacent, top-3):** for bottom↔top, take the top 3 targets.
5. The **union of both query directions** is kept; ties in rank broken by target ID; there is **no minimum similarity threshold**.
6. **Recovery set** = all remaining pairs, labelled `exhaustive_fallback`; the code asserts candidate ∩ recovery = ∅ and candidate ∪ recovery = all 4,560.
Ring levels are fixed in code (`bottom=0, mid=1, top=2`).

### 4.4 Graph representation and connectivity
The candidate pairs form an undirected graph \(G=(V,E)\), \(|V|=96\), \(|E|=934\). Checked quantities: connected components, isolated nodes, **bridges** (edges whose removal disconnects the graph), **articulation points**, degree distribution, density \(2|E|/(N(N-1))\), diameter, average shortest-path length, per-ring connectivity, images without cross-ring links, and missing target-ring links. Density check: \(2\cdot934/(96\cdot95)=0.20482\) [C]; mean degree \(2|E|/N=19.458\) [C].

## 5. Actual implementation workflow
1. **3.1 Inputs** (`verify_level3_inputs.py`): pin the Level 2 files and catalog, verify 96 images/masks, ring counts, 4,560 pairs and the 46 review flags; write `pairing-inputs-…`.
2. **3.2 Similarity** (`compute_foreground_similarity.py`): for all 4,560 pairs compute the four similarities and the combined score; verify exactly 96 images and 4,560 results (14.97 s).
3. **3.3 Candidates** (`generate_candidate_pairs.py`): apply §4.3; write `candidate_pairs.csv` (selection reasons, per-component similarities, retrieval rank evidence) and `recovery_pairs.csv`; assert partition and per-ring counts.
4. **3.4 Graph** (`verify_candidate_graph.py`): build the NetworkX graph, compute §4.4 metrics, and draw the graph, adjacency matrix and degree histogram.

## 6. Scripts and source modules
| File | Responsibility |
|---|---|
| `src/aakriti/foreground_similarity.py` | descriptors and weighted similarity (`WEIGHTS`) |
| `src/aakriti/candidate_pairs.py` | deterministic selection (`PARAMETERS`, `RING_LEVEL`, `generate_candidates`) |
| `scripts/verify_level3_inputs.py` | stage 3.1 pinned-input verification (imports the Level 2 verifier) |
| `scripts/compute_foreground_similarity.py` | stage 3.2 all-pairs similarity |
| `scripts/generate_candidate_pairs.py` | stage 3.3 candidate/recovery manifests |
| `scripts/verify_candidate_graph.py` | stage 3.4 graph metrics and plots |

## 7. Parameters and documented rationale
| Parameter | Value | Rationale in the repository |
|---|---|---|
| Similarity weights (HOG/dHash/HSV/aspect) | 0.40 / 0.30 / 0.20 / 0.10 | "provisional" (`LEVEL_3.md`); no tuning or justification recorded |
| Sequence window | 3 | provisional; not justified |
| Loop closure | enabled | "proposed"; hypothesis from filename order |
| Adjacent-ring top-k | 6 | provisional |
| Non-adjacent-ring top-k | 3 | provisional |
| Similarity threshold | none | stated ("no minimum similarity threshold") |
| HOG geometry | 128×128, 16/8/8, 9 bins | not justified |
| HSV bins | 12×8×8 | not justified |
No sensitivity analysis of any value was run; the reduction level (934 pairs) is an outcome of these choices, not an optimised target.

## 8. Experimental results [R] (`candidate-pairs-20261218-162353-574359`, `foreground-similarity-20261218-162021-272932`, `candidate-graph-20261218-162638-872551`)
| Quantity | Value |
|---|---|
| Exhaustive / candidate / recovery pairs | 4,560 / **934** / **3,626** |
| Pair-count reduction | 79.5175 % \(=1-934/4560\) |
| Similarity (all 4,560 pairs) min / median / max | 0.5172 / 0.6457 / 0.9467 |
| Strategy counts | sequential 270; adjacent-ring retrieval 504; non-adjacent retrieval 142; loop closure 18 (sum 934) |
| Within-ring / cross-ring candidates | 288 / 646 (cross-ring 69.2 % [C]) |
| Images covered | 96 / 96 |
| Automatic exclusions | 0 |

**Candidate retention per ring pair** (candidates from the run summary; exhaustive from the similarity summary; ratio [C]):
| Ring pair | Exhaustive | Candidates | Retained |
|---|---:|---:|---:|
| bottom–bottom | 595 | 105 | 17.6 % |
| mid–mid | 528 | 99 | 18.8 % |
| top–top | 378 | 84 | 22.2 % |
| bottom–mid | 1,155 | 278 | 24.1 % |
| mid–top | 924 | 226 | 24.5 % |
| bottom–top | 980 | 142 | 14.5 % |

**Reciprocity of retrieval** [C]: directional selections for adjacent rings \(=35\cdot6+33\cdot6+33\cdot6+28\cdot6=774\) but only 504 distinct pairs remain → 270 pairs (34.9 % of picks) were selected from both sides; non-adjacent \(35\cdot3+28\cdot3=189\) selections gave 142 pairs → 47 mutual.

**Graph diagnostics** (graph summary [R]): 96 nodes, 934 edges, **1 connected component**, 0 isolated images, **0 bridges, 0 articulation points**, degree min/median/mean/max 15 / 18 / 19.4583 / 29, density 0.204825, diameter 4, average shortest path 2.1171, 0 images without cross-ring links, 0 missing target-ring links; within-ring subgraphs each connected (mean total degree bottom 18.0, mid 21.27, top 19.14).
Top row of the candidate file: MID-014/MID-013, sequential neighbour, combined 0.8968 (HSV 0.910, dHash 0.871, HOG 0.893, aspect 0.964).

## 9. Important observations and research findings
- **[V]** The selection policy is deterministic and yields a graph that is connected, bridge-free and has no articulation points, with every image linked to every other ring and minimum degree 15 — i.e. no single pair loss can disconnect the **candidate** graph.
- **[O]** Cross-ring links dominate (646 of 934), because ring-to-ring retrieval supplies most of the edges; within-ring edges are fully determined by the window and wrap rule (288 = 270 + 18).
- **[O/I]** The similarity score has a narrow range (0.52–0.95; median 0.65): even the least similar pair scores above 0.5. A combined score with HSV (dominated by the gold colour) and aspect terms is likely to be uninformative for many cross-ring pairs; this was not tested, so the ranking quality of retrieval is unknown.
- **[O]** About 35 % of adjacent-ring picks are reciprocal, so the union keeps retrieval pairs that both views "agree" on and the rest are one-sided.
- **Later evidence (Levels 7–9, outside this level) that candidate connectivity ≠ geometric connectivity** [D, `03_EXPERIMENT_RESULTS.md`]: the candidate graph has 1 component, but after verification only 168 SIFT-accepted pairs remain with 7 components (80 images in the largest, 5 isolated), whereas the learned/hybrid accepted graphs (779 pairs) are connected (96/96, 502 cross-ring edges). In total 155 of the 934 candidate pairs (16.6 %) were rejected by the selector; 127 of those involve the bottom ring (reject rate 38 % bottom–top and 24 % bottom–mid versus 1 % mid–mid). Hence, candidate pairs are hypotheses about overlap; a connected candidate graph guarantees nothing about which pairs can be geometrically verified.
- **[I]** The 3,626 recovery pairs were never matched, so correspondences (and graph edges) they might have provided are unknown; no experiment tested the recovery path.

## 10. Output artifacts and downstream dependencies
| Artifact | Location | Used by |
|---|---|---|
| Input verification | `runs/pairing-inputs-20261218-161151-801359/input_manifest.csv` | L4–L5 (pinned image/mask list), L6 |
| All-pairs similarity | `runs/foreground-similarity-20261218-162021-272932/` (SHA-256 `3d567b05…c3ad`) | provenance; retrieval ranking |
| Candidate pairs | `runs/candidate-pairs-20261218-162353-574359/candidate_pairs.csv` (934 rows; SHA-256 `fd540e10…2ee`) | **L6 matching** and every later pair-based level |
| Recovery pairs | `…/recovery_pairs.csv` (3,626; SHA-256 `589044c5…c0f1`) | preserved; not matched |
| Graph outputs | `runs/candidate-graph-20261218-162638-872551/{candidate_graph.png, adjacency_matrix.png, degree_distribution.png, candidate_graph.graphml, node_diagnostics.csv}` | documentation/visual review |
Provenance hashes: generator `608b6832…867c`, module `d71c5970…a78d`, graph verifier `472f867b…7e50`, graph summary `f0e9635a…60fa`.

## 11. Verification procedures and checkpoint status
- 3.1 PASS (96 images, 4,560 pairs verified, 46 flags, 0 exclusions); 3.2 PASS; 3.3 PASS with assertions (partition, per-ring counts, strategy counts); 3.4 PASS (§8).
- The candidate-run `summary.json` still records `graph_connectivity_verified: false` and `geometry_verified: false` because the graph check is a separate later stage (the graph run reports `connected: true`); `visual_review: PENDING`.
- **No `LEVEL_3_RUN.md` or separate Level 3 checkpoint script exists**; verification is carried by the stage summaries (each with input/output SHA-256).
- Level 3 does not assess mask quality, geometric overlap, or reconstruction success (`LEVEL_3.md` limitations).

## 12. Challenges and limitations
1. **Filename-order assumption:** sequential neighbours and loop closure treat filename order as angular order; capture was handheld with uneven steps and different starting angles, so neighbours in filename order may not be neighbours in viewpoint, and wrap-around closure may join non-adjacent views.
2. **Similarity ≠ overlap:** HOG/dHash/HSV/aspect describe appearance, not shared surface; ring-to-ring retrieval relies on them, and no pose-invariance was engineered.
3. **Provisional parameters:** weights, window and top-k values were not tuned or justified; 934 is an outcome, not a target.
4. **Mask dependence:** descriptors use provisional masks (46 flagged); mask errors change crop, aspect and histogram.
5. **No similarity threshold:** weak candidates are kept by rank only.
6. **Candidate ≠ geometric connectivity** (§9); the 3,626 recovery pairs were never evaluated.
7. **Computational motivation not measured:** the reduction is in pair count (4.88×), not in recorded runtime.
8. **Camera poses and physical viewpoint distance/overlap are unknown (uncalibrated).**
9. **Single object/session:** ring counts (35/33/28), 4,560 pairs and `Buddha-S01` are asserted in the scripts; the three-ring model is hard-coded in `candidate_pairs.py`.

## 13. Viva questions
1. **How many pairs can be formed from 96 images and why?** \(N(N-1)/2=4{,}560\): each image pairs with 95 others and each pair is counted twice.
2. **Why reduce the pair set?** Matching, RANSAC and feature extraction per pair cost compute, and most pairs in a rotation sequence do not overlap; the reduction keeps work roughly proportional to the 934 selected pairs (4.88× fewer), though no runtime speed-up was measured.
3. **How is foreground similarity computed?** A weighted sum 0.40 HOG cosine + 0.30 foreground-dHash bit agreement + 0.20 HSV histogram intersection + 0.10 bounding-box aspect ratio, all on the masked foreground crop.
4. **How are candidate pairs chosen?** Sequential neighbours within each ring (window 3, with wrap-around loop closure), plus per-image top-6 similar images in each adjacent ring and top-3 in the non-adjacent ring, kept as the union of both directions.
5. **What is a loop closure here and is it verified?** The wrap-around pairing of the last and first images of a ring (6 per ring, 18 total); it assumes a closed full turn in filename order, which is a hypothesis.
6. **What are recovery pairs?** The remaining 3,626 pairs, stored as a fallback to expand the graph if the candidate set proves insufficient; they were never matched.
7. **How did you verify connectivity?** With NetworkX: one component, no isolated nodes, no bridges, no articulation points, degree 15–29, diameter 4, every image linked to every other ring.
8. **Does a connected candidate graph imply a connected reconstruction?** No. Candidate pairs only propose overlap; after RANSAC and selection, the SIFT graph fragmented into 7 components while the learned/hybrid graph stayed connected, and 155 candidates were rejected.
9. **What limits similarity-based pairing?** Appearance similarity is not geometric overlap, depends on masks, is dominated by colour on a gold object, and rests on filename order and unvalidated weights.
10. **Which design choices are unvalidated?** Weights, window, top-k values, absence of a similarity threshold and the loop-closure assumption — all recorded as provisional; no sensitivity analysis exists.

## 14. Evidence references
`src/aakriti/{foreground_similarity,candidate_pairs}.py`; `scripts/{verify_level3_inputs,compute_foreground_similarity,generate_candidate_pairs,verify_candidate_graph}.py`; `docs/LEVEL_3.md`, `docs/LEVEL_3_HANDOFF.md`, `STATUS.md` (Level 3 Checkpoint); `runs/{pairing-inputs-20261218-161151-801359, foreground-similarity-20261218-162021-272932, candidate-pairs-20261218-162353-574359, candidate-graph-20261218-162638-872551}` (`summary.json` files and the first row of `candidate_pairs.csv` read); `defense/03_EXPERIMENT_RESULTS.md` and `defense/04_RESEARCH_FINDINGS.md` (later-level rejection/connectivity numbers); `defense/PROJECT_AUDIT.md`; `defense/06_FIGURE_CATALOG.md` (F-04, F-20).
