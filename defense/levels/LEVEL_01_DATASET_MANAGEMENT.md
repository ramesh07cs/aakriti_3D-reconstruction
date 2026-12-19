# Level 1 — Dataset Management and Preprocessing

Status: **IMPLEMENTED — checks passed (no independent Level 1 checkpoint script; verification is by `verify_dataset.py` and the catalog's built-in cross-checks).**
Object/session: Buddha statue, Buddha-S01 (96 JPEG photographs: 35 bottom / 33 mid / 28 top).
Evidence tags: **[R]** read from a run file in this task, **[D]** from `docs/`/`STATUS.md`, **[C]** calculated here (formula given), **[I]** interpretation, **n/a** not recorded.
All Level 1 reports are under `data/reports/` (Git-ignored); the catalog is under `data/metadata/`.

## 1. Objective and role in the pipeline
Turn a folder of raw photographs into a **verified, identified, reproducible dataset**: copy originals without alteration, prove integrity by hashing and decoding, record metadata, create resolution-capped working PNGs with their coordinate transforms, measure image quality and similarity for review, and bind everything into one SQLite catalog. Every later level reads the working PNGs and catalog IDs; none touches the originals.

## 2. Problem being addressed
- Raw files are large (68 × 108 MP) and heterogeneous; reconstruction stages need a stable, cheaper working resolution with an exact record of how coordinates changed.
- Silent corruption, accidental overwrite, or re-ordering would invalidate all downstream comparisons, so hashes and identifiers must be fixed first.
- Camera calibration and capture order are not available (no usable EXIF), so the dataset's uncertainties must be recorded explicitly rather than assumed.

## 3. Input requirements and dependencies
| Item | Detail |
|---|---|
| Previous levels | Level 0 environment (Pillow 12.2.0, NumPy 1.26.4, OpenCV 4.11.0, pandas, tqdm) |
| Source | `C:\FINAL_YEAR_PROJECT\dataset\data_set\Statue(Buddha)` (outside the repository), subfolders by ring |
| Config | `config.json`: objects, rings `top/mid/bottom/extra`, `rotation_step_deg` 15, folder names, preprocessing settings |
| Capture (as reported) | The statue was rotated by hand in front of a mostly fixed camera, at three heights (top, centred/mid, bottom); handheld, uneven steps, different starting views; the plan assumed 24 views per ring, actual counts 35/33/28 (`docs/LEVEL_1.md`, `docs/Aakriti-Handoff.md`) |

## 4. Algorithms and mathematical foundations
### 4.1 Integrity: SHA-256
A cryptographic hash \(h=\mathrm{SHA256}(\text{bytes})\) identifies file content; equality of hashes before/after copying proves a bit-exact copy (collision probability negligible). Used for ingestion, working PNGs, the catalog and, later, every run's provenance.

### 4.2 Resizing and coordinate transforms
Target size: \(s=\min(1,\ L_{max}/\max(w,h))\) (no upscaling), \(w'=\mathrm{round}(sw)\), \(h'=\mathrm{round}(sh)\) with \(L_{max}=2048\). Resampling: **Lanczos** (windowed sinc, \(L(x)=\mathrm{sinc}(x)\,\mathrm{sinc}(x/a)\) for \(|x|<a\), \(a=3\) in Pillow). The code records, for each image, \(s_x=w'/w\), \(s_y=h'/h\), the corner-coordinate matrix \(\mathrm{diag}(s_x,s_y,1)\), the pixel-centre-index matrix with offsets \((s_x-1)/2,(s_y-1)/2\), and their inverses, so any later coordinate can be mapped back to the original photograph.

### 4.3 Orientation
EXIF orientation tag (274) values 1–8 are applied in memory by `ImageOps.exif_transpose` before resizing; invalid values raise an error. All 96 images carry orientation 1, so no rotation was needed.

### 4.4 Sharpness: variance of the Laplacian
For a grayscale image \(I\), the discrete Laplacian (OpenCV `ksize=1`, kernel \(\begin{smallmatrix}0&1&0\\1&-4&1\\0&1&0\end{smallmatrix}\)) approximates \(\nabla^2 I=\partial^2I/\partial x^2+\partial^2I/\partial y^2\); sharpness is \(\mathrm{Var}(\nabla^2 I)\) (population variance, `ddof=0`) over the evaluated pixels. Sharp images have strong second derivatives (edges); blur reduces them. The value depends on image content, noise and **resolution**, so it ranks images only within comparable conditions. The code also supports a foreground-mask variant (interior pixels), used in Level 2.

### 4.5 Brightness, contrast and saturation
On 8-bit grayscale pixels \(g\): mean intensity \(\bar g\); **RMS contrast** \(=\sqrt{\tfrac1N\sum(g-\bar g)^2}\) (standard deviation, `ddof=0`); near-black fraction \(P(g\le5)\); near-white fraction \(P(g\ge250)\); **saturation percentage** = percentage of pixels where **any** colour channel equals 255 (clipping), with per-channel variants; percentiles p01…p99 also stored.

### 4.6 Image similarity actually implemented: difference hash (dHash)
Resize the grayscale image to \(17\times16\) (Lanczos), then for each row set bit \(=1\) if \(p_{x+1}>p_x\): **256 bits**. Distance = Hamming distance \(d_H\) (differing bits); `differing_fraction` \(=d_H/256\). It is a coarse **whole-image** descriptor (background included) intended for **visual review of candidate near-duplicates, never for automatic exclusion** (`similarity.py` docstring). Other similarity measures (HOG, colour histograms, aspect) are Level 3, not Level 1.

## 5. Actual implementation workflow
1. **Metadata inspection** (`inspect_metadata.py`) → dimensions, format, orientation, camera/lens/focal/time fields (all missing), stored vs display resolution.
2. **Ingestion** (`ingest_dataset.py`) → copy by ring with SHA-256 verification; ring folder names are case-folded; a source folder named `centered` is aliased to `mid`; destination `data/raw/Buddha/{Bottom,Mid,Top}`.
3. **Integrity** (`verify_dataset.py`) → fully decode each JPEG with Pillow, capture warnings (large-image `DecompressionBombWarning` is a warning, not a failure), compare hashes/sizes.
4. **Contact sheets** (`generate_contact_sheets.py`) → per-ring sheets (320×400 thumbnails, 5 columns), files sorted by **filename ascending**; preview IDs `BOTTOM-001…` assigned in that order; marked "Visual inspection only".
5. **Preprocessing** (`preprocess_dataset.py`) → exif-transpose, convert to RGB, resize (Lanczos, ≤2048 px long edge), save lossless PNG (compress level 6) via a temporary file and re-decode to verify; write manifest and `transformations.jsonl`. A 1-image pilot run preceded the full run.
6. **Quality** (`assess_quality.py`) → global (whole-image) sharpness, exposure, contrast on the working PNGs; no automatic rejection.
7. **Similarity** (`review_pairs.py`) → dHash for every image, Hamming distance for all \(\binom{96}{2}=4{,}560\) pairs, review sheet of examples.
8. **Catalog** (`build_catalog.py`) → SQLite snapshot linking all of the above, with hash/dimension/provenance cross-checks.

## 6. Scripts and source modules
| Script | `src/aakriti` module | Responsibility |
|---|---|---|
| `scripts/inventory.py` | — | stdlib hash/count inventory used at project start (Level 0 era) |
| `scripts/inspect_metadata.py` | `image_metadata.py` | dimensions, orientation, missing camera fields |
| `scripts/ingest_dataset.py` | `ingestion.py` | SHA-256 copy with temp-file verification |
| `scripts/verify_dataset.py` | `image_integrity.py` | full decode, warning vs failure |
| `scripts/generate_contact_sheets.py` | — | ring contact sheets, preview IDs |
| `scripts/preprocess_dataset.py` | `preprocessing.py` | orientation, resize, PNG, transforms |
| `scripts/assess_quality.py` | `image_quality.py` | Laplacian variance, exposure, contrast |
| `scripts/review_pairs.py` | `similarity.py` | 256-bit dHash, Hamming distances |
| `scripts/build_catalog.py` | `catalog.py` | SQLite schema, cross-checks, `PRAGMA integrity_check` |

## 7. Parameters and documented rationale
| Parameter | Value | Rationale in the repository |
|---|---|---|
| `max_long_edge` | 2048 px | not specifically justified; the handoff recommends starting at reduced resolution with modest thread counts (6 GB VRAM, 16 GB RAM laptop) |
| `allow_upscale` | false | avoids inventing pixels |
| Resampling | LANCZOS | not justified |
| Output | PNG, compress level 6 | lossless working copy |
| `normalize_exif_orientation` | true | standard |
| Contact-sheet thumbnails | 320×400, 5 columns | review convenience |
| dHash | 16 rows × 16 comparisons = 256 bits | whole-image coarse similarity; hash size not justified |
| Quality thresholds | near-black ≤ 5, near-white ≥ 250 (function defaults) | not justified |
| Review policy | "three examples per metric and direction per ring"; **no automatic rejection** | `quality_summary.json` |
| Sharpness cutoff 100 | **not applied** — would discard 49/96 views | `LEVEL_1.md`; the cutoff value's origin is not documented |
| `rotation_step_deg` | 15 | nominal plan only; not true capture spacing |

## 8. Experimental results [R] unless noted
| Quantity | Value | Source |
|---|---|---|
| Files verified (SHA-256) | 96 (35/33/28), 611,850,421 B (583.506 MiB) | `ingestion-20261218-084900-194214` |
| Decode | 96/96 pass; 68 `decoded_with_warning` (all bottom 35 + mid 33), 28 `decoded` (top) | `integrity-20261218-090319-118708` |
| Pillow pixel limit | `MAX_IMAGE_PIXELS` 89,478,485; 108 MP images exceed it → warning (error only at 2×) | integrity summary [R]; 2× rule [I] |
| Formats | JPEG, RGB, orientation 1, EXIF "readable" for all 96 but **no camera model, lens, focal length or capture time** | `metadata-20261217-205012-964416` |
| Resolutions | 68 images 9000×12000; 28 top images, 28 distinct sizes from 1091×1937 to 1773×3149 | metadata summary |
| Aspect ratio [C] | 9000/12000 = 0.750; top e.g. 1091/1937 = 0.563 | top images differ in aspect from bottom/mid |
| Working PNGs | 96; 89 resized, 7 native (long edge ≤ 2048); 288,434,828 B | `preprocessing-20261218-100156-108340` |
| Bottom/mid working size | 1536 × 2048 (scale 0.1707 [C = 2048/12000]) | `docs/LEVEL_10.md` (11 distinct sizes) [D] |
| Pixel retention for 9000×12000 images [C] | 1536·2048/(9000·12000) = 2.9 % | formula |
| Large-image warnings at preprocessing | 68 | preprocessing summary |
| Pilot preprocessing | 1 image (`1784383808041.jpg`) PASS | `preprocessing-pilot-20261218-093001-649995` |

**Image quality (working PNGs, whole image), `quality-20261218-103946-358191/quality_summary.json`** [R]
| Metric | Global min / p25 / median / p75 / max | Median bottom | Median mid | Median top |
|---|---|---:|---:|---:|
| Laplacian variance | 40.89 / 78.48 / 98.26 / 125.21 / 291.30 | 83.18 | 136.68 | 79.89 |
| Mean intensity | 70.74 / 94.72 / 102.17 / 109.73 / 121.67 | 89.02 | 101.69 | 113.53 |
| RMS contrast | 36.62 / 50.19 / 58.01 / 61.44 / 65.22 | 47.53 | 61.99 | 58.54 |
| Any-channel saturation (%) | 0.271 / 0.410 / 0.563 / 0.740 / 1.286 | 0.778 | 0.404 | 0.535 |
Near-black ≤ 0.0006 %, near-white ≤ 0.038 % globally. Review candidates: 36 rows (`review_candidates.csv`). Automatic rejection: none.

**Similarity (`similarity-20261218-105757-771932`)** [R]: 96 images, 4,560 pairs (1,501 within-ring), 256-bit hashes, 9 review pairs, 0 automatic exclusions; the closest pair is MID-013/MID-014 at 19 differing bits (0.0742 = 19/256 [C]); ring closest pairs include BOTTOM-032/BOTTOM-033 at 36 bits.

**Catalog** `data/metadata/catalog-20261218-111125-674518/aakriti.sqlite` (SHA-256 `bbe8447b…a8955`) [D/R]: 96 images, 96 quality rows, 4,560 pairs, 7 recorded runs, 16 source records, 192 files hash-checked, integrity ok, 0 foreign-key violations.

## 9. Important observations and research findings
- **[O]** All three rings come from different capture conditions in file metadata: bottom/mid are full 9000×12000 (3:4) photographs; top images have 28 different sizes and a different aspect (~9:16). **[I]** The top ring probably comes from another capture mode or was cropped/exported differently; the documents state that possible crops are unresolved.
- **[O]** Median Laplacian variance differs by ring (bottom 83.2, mid 136.7, top 79.9), and bottom has the lowest brightness/contrast (89.0/47.5). **[I]** Because bottom/mid were downsampled by ≈5.9× while top images were reduced less or not at all, Laplacian variance is not strictly comparable across rings; the effect of resizing on sharpness was not tested. The sharpness cutoff of 100 would remove 49 views, mostly because global scores include backdrop and highlights, so all views were retained for post-masking reassessment (`LEVEL_1.md`).
- **[O]** Saturation clipping is small everywhere (max 1.29 %), so highlight clipping is not severe by this global measure; specular highlights on the gold statue may still matter locally.
- **[O]** The closest dHash pair (19/256 bits) is a sequential mid-ring pair, i.e. consecutive frames look most alike, as expected from a rotation sequence; hashes are whole-image and so partly describe the static background. Geometric overlap is **not** established by hashes (`LEVEL_1.md`).
- **[O]** Ordering is by **filename**; the contact sheets show the file-numbered sequence rotating monotonically in the mid ring (visual impression from the viewed mid-ring sheet), but true capture order/angles are unverified.
- **[O, viewing]** In the mid-ring contact sheet the statue is photographed against a dark-green backdrop on a light cloth surface, with changing framing and lighting between frames. (`LEVEL_2.md` describes a "red backdrop"; the viewed photographs show dark green — documentation inconsistency.)

## 10. Output artifacts and downstream dependencies
| Artifact | Location | Used by |
|---|---|---|
| Raw copies | `data/raw/Buddha/{Bottom,Mid,Top}` (96) | provenance only (never modified) |
| Working PNGs | `data/processed/preprocessing-20261218-100156-108340/Buddha/{bottom,mid,top}` (96) | Levels 2–16 |
| Manifests/transforms | `preprocessing_manifest.csv`, `transformations.jsonl`, `config_snapshot.json` | catalog; coordinate back-mapping |
| Quality / similarity tables | `quality-…/image_quality.csv`, `review_candidates.csv`; `similarity-…/all_pairs.csv`, `hashes.csv`, `review_pairs.csv` | L3 (dHash ideas), L8 (quality fields) |
| Contact sheets | `visual-20261218-090851-093212/buddha_{bottom,mid,top}.jpg`, `preview_index.csv` | visual review, preview IDs |
| **SQLite catalog** | `data/metadata/catalog-20261218-111125-674518/aakriti.sqlite` | L2–L3 (image identities, ring), L8 (quality) |
| Zips | `quality_reports.zip`, `similarity_reports.zip`, `sharpness-review-20261218-104540-303.zip` | contents not inspected; the sharpness zip is not described in `LEVEL_1.md` |

### 10.1 Catalog design (`src/aakriti/catalog.py`)
Tables: `objects`, `sessions` (basis: "Provisional grouping from capture account. Exact capture times unknown."), `runs` (one row per Level 1 stage), `sources` (SHA-256 of each source report), `images` (identity, ring, raw path/hash, dimensions, orientation, camera/focal/time fields (NULL here), metadata and integrity JSON), `processed` (PNG path/hash, size, scale factors, transform JSON, dHash), `quality` (sharpness, brightness, contrast, saturation + full metrics JSON), `pairs` (Hamming distance for all 4,560 unordered pairs, `image_a < image_b`), and the view `working_images`. Identifiers: `image_id = "IMG-" + SHA256(JSON[session, source path, raw SHA-256])`; `preview_id` = `RING-index` by ascending filename. The builder asserts cross-source consistency (hashes, dimensions, ring, pixel verification) and runs `PRAGMA foreign_key_check` and `integrity_check`. The builder pins six run IDs and picks the latest compatible similarity run; all seven should be pinned before repeating.

## 11. Verification procedures and checkpoint status
- Ingestion: 96/96 verified by hash; integrity: 96/96 decodable, hashes and sizes match; preprocessing: 96/96 PNGs re-decoded and pixel-verified; catalog: cross-checks, 4,560 pair rows, `PRAGMA integrity_check` = ok, 0 FK errors.
- Compilation passed (`LEVEL_1.md`). **No `LEVEL_1_RUN.md` and no Level 1 checkpoint script exist.**
- The checks do **not** establish camera poses, mask quality or reconstruction success (`LEVEL_1.md` "validation boundary").

## 12. Challenges and limitations
1. No camera model, focal length or capture time → intrinsics unknown (provisional focal prior at Level 10); calibration grouping left open.
2. Possible crops (especially top ring) and heterogeneous sizes/aspects are unresolved; the original capture protocol (24 views per ring) was not followed (35/33/28).
3. Starting angles vary; ring/order are inferred from folder names and filename order — hypotheses, later used for loop-closure and ring pairing.
4. Global quality metrics include the backdrop; resolution differences between rings limit sharpness comparability; the cut-off 100 is undocumented.
5. dHash is whole-image and background-dependent; not a measure of geometric overlap.
6. Only one session and object; the catalog builder hard-codes `Buddha-S01`, the ring counts and 4,560 pairs.
7. Lighting variation, reflections and occlusion were not analysed; only global exposure statistics exist.
8. Evidence is Git-ignored; sharpness-review zip undocumented; run IDs for the catalog are pinned in the builder.
9. Downsampling to ≤2048 px retains only 2.9 % of the pixels of the 108 MP photographs; the effect on feature/matching quality was not tested.

## 13. Viva questions
1. **Why hash and verify copies?** To prove the working dataset is bit-identical to the originals and to detect any later change; every downstream run pins these hashes.
2. **Why create 2048-px working PNGs?** Raw 108 MP files are too large for the laptop pipeline; a lossless PNG at ≤2048 px with recorded scale matrices gives a stable, reversible coordinate system. The specific 2048 value is not otherwise justified.
3. **What does the variance of the Laplacian measure?** The spread of second derivatives: strong edges give large variance, blur reduces it. It depends on content and resolution, so it is a relative indicator, not an absolute sharpness.
4. **Define RMS contrast and saturation percentage.** RMS contrast is the standard deviation of grayscale intensities; saturation percentage is the share of pixels with any channel at 255 (clipping).
5. **How does the dHash work and what is it used for?** A 17×16 grayscale thumbnail; each bit records whether a pixel is brighter than its right neighbour (256 bits); Hamming distance compares images. It supports visual near-duplicate review only.
6. **Why were no images removed despite a sharpness cut-off of 100 flagging 49?** The metric is global (includes backdrop and highlights) and resolution-dependent; the decision was to retain all views and reassess after masking.
7. **What do you know about the camera?** Nothing from EXIF: no model, lens, focal length or time; 68 images are 9000×12000 and 28 top images have varied sizes, so cropping is possible; intrinsics are therefore provisional.
8. **Why a SQLite catalog?** To bind identifiers, hashes, transforms, quality and similarity in one verifiable, queryable snapshot with foreign-key integrity, separate from the COLMAP database.
9. **How are images identified?** `IMG-` plus the SHA-256 of [session, source path, raw hash]; preview IDs like `MID-017` come from the ascending filename order within a ring.
10. **Does filename order equal capture angle?** No. It is a hypothesis; the capture was handheld with uneven steps and different starting views.

## 14. Evidence references
`config.json`; `scripts/{inventory,inspect_metadata,ingest_dataset,verify_dataset,generate_contact_sheets,preprocess_dataset,assess_quality,review_pairs,build_catalog}.py`; `src/aakriti/{image_metadata,ingestion,image_integrity,preprocessing,image_quality,similarity,catalog}.py`; `docs/LEVEL_1.md`, `docs/Aakriti-Handoff.md`, `STATUS.md` §10; `data/reports/{ingestion-20261218-084900-194214, integrity-20261218-090319-118708, metadata-20261217-205012-964416, visual-20261218-090851-093212, preprocessing-pilot-20261218-093001-649995, preprocessing-20261218-100156-108340, quality-20261218-103946-358191, similarity-20261218-105757-771932}`; `data/metadata/catalog-20261218-111125-674518`; `defense/PROJECT_AUDIT.md`; `defense/06_FIGURE_CATALOG.md` (F-01, F-21).
