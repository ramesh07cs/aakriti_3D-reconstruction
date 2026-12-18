# Level 4 — Masked SIFT detection and description

Date: 18 December 2026
Object/session: Buddha / Buddha-S01
Status: extraction PASS (reported); independent local checkpoint pending.

## Objective and inputs

Implement the classical feature branch (workflow diagram Stage 2) on the exact
96 working PNGs and provisional foreground masks used in Level 3. Retain all
35 bottom, 33 mid, and 28 top views; 46 mask-review flags remain open.
No matching, pose estimation, or reconstruction is performed here.

Pinned input: `runs/pairing-inputs-20261218-161151-801359/input_manifest.csv`
SHA-256: `d14ed10555199daf32aea96e2eebf64a804aee3e05cd24506ee34c9a359b2204`.
Level 3 candidate/recovery counts: 934 / 3626. Pair selection does not limit
per-image extraction.

## Implementation and rationale

- `scripts/run_sift_features.py`: checks pinned input IDs and file hashes, checks
  image/mask alignment and binary masks, extracts OpenCV SIFT keypoints and
  descriptors, filters keypoint centres to the foreground, stores diagnostic
  metrics and writes compressed arrays and visual overlays. The available
  source uses real grayscale pixels rather than blacking out the background
  before detection, avoiding artificial mask edges.
- `scripts/verify_level2_checkpoint.py`: provides the existing path-safety,
  validation and SHA-256 helper functions reused by extraction.
- `scripts/verify_level4_checkpoint.py`: independently locates the exact
  reported run by its two recorded SHA-256 digests, checks local provenance,
  per-view output hashes, foreground coordinates, descriptor integrity,
  coverage, risk flags, and recomputed aggregates. It writes a local
  `docs/LEVEL_4_RUN.md` only on success; it does not rerun extraction.

SIFT identifies scale-space extrema and computes orientation-aware local
gradient histograms. Each retained feature has a 128-dimensional descriptor.
The feature cap bounds later matching cost. Foreground-centre checks suppress
stationary background features, particularly important for a rotating object.
Descriptor neighborhoods may still cross the mask boundary; the risk metric
is a heuristic, not a measurement of contamination.

## Intended parameters (available extraction patch)

OpenCV 4.11.0; nfeatures=0 before foreground filtering; 3 octave layers;
contrast threshold 0.04; edge threshold 10; sigma 1.6;
precise upscale disabled; strongest eligible responses capped at 4096;
weak threshold <100; 8x8 image grid, coverage restricted to cells containing
foreground; estimated boundary risk when distance <= 5.3 * keypoint diameter
+ 1 pixel, with image borders treated conservatively as background.
4 CPU threads, OpenCL disabled. These are source-inspected settings,
not independently verified run parameters until the local checkpoint passes.

## Reported experimental results

Source: user-supplied summary(3).json (SHA-256
0d34c127be23853c1771094cb2535bbea0d8f6efba30421fe8a7ea3d7c86fa6d).

| Metric | Result |
|---|---:|
| Expected / passed / failed images | 96 / 96 / 0 |
| Total retained keypoints | 371946 |
| Minimum / median / maximum | 2034 / 4096 / 4096 |
| Mean retained keypoints (derived) | 3874.4375 |
| Weak / zero-feature views | 0 / 0 |
| Median foreground-cell grid coverage | 94.8043% |
| Boundary-risk feature proportion | 8.18% |
| Sum of extraction durations | 66.869 s |
| Reported processing elapsed time | 132.159 s |
| Automatic exclusions | 0 |

The high feature counts are encouraging, but the median at the cap indicates
possible saturation. Coverage measures occupied foreground-containing grid
cells, not surface completeness, uniform feature density or 3D accuracy.
The boundary-risk flags should be retained rather than automatically deleting
all such features. Timing does not measure total workflow runtime or GPU speed.

## Outputs and provenance

Run directory: to be resolved on the Windows laptop by checkpoint.
- `features/*.npz`: xy (N,2), float32 descriptors (N,128), size, angle,
  response, octave, class_id, boundary_distance_px, boundary_risk,
  image_size_wh.
- `overlays/`: visual keypoints, lower-risk versus flagged; inspect
  representative views from all three rings, especially masks with review flags.
- `feature_manifest.csv`: per-image statistics and output hashes.
- `parameters.json`: settings and source/input provenance.
- `summary.json`: experiment aggregates.

Reported feature manifest SHA-256:
`ca579d365fdcf5bcfc4f421bd42fe2d132f29124e4eefdc5e4b5604c8d4099f5`

Reported parameters SHA-256:
`10e6543f6c4aced713190177992740ff9f6dc68b06185bc48256fc15042a8ad1`

The supplied summary uses different field names from the available extraction
patch (e.g. total_keypoints vs keypoints_total). This is a source-version
discrepancy, not proof of incorrect results. The actual local parameter file and
extractor hash must be checked; do not silently replace the extraction script.

## Limitations and decision

- Mask review PENDING; overlays not independently visually reviewed.
- SIFT extraction PASS does not establish repeatability across views,
  matching precision, geometric connectivity or reconstruction accuracy.
- Reported boundary risk is approximate and not ground-truth background leakage.
- No feature matching or geometric verification yet.
- Camera intrinsics and potential cropping remain unresolved.
- A local checkpoint is required before the Level 4 evidence is finalized.
  Preserve this run; no rerun is indicated by the aggregate results alone.

## Viva preparation

1. Why SIFT? It provides scale- and rotation-tolerant local features for a
   reproducible classical matching baseline.
2. Why masks? A stationary background may support the wrong motion model
   when the object itself rotates.
3. What is in NPZ? Numeric arrays, including coordinates and descriptors;
   overlays are separate image files.
4. What is a 128-dimensional descriptor? A local gradient-histogram
   representation, not a pixel coordinate or 3D point.
5. Does a large feature count establish accurate 3D reconstruction? No;
   matching, RANSAC, camera registration and further evaluation remain.
6. Why retain boundary-risk flags? Centre validity does not guarantee that
   the complete descriptor neighborhood lies inside foreground.

## Next module

Level 5 — SuperPoint. Use the identical pinned working images and masks,
preserve original working-image coordinates, and maintain separate SIFT and
learned features. See LEVEL_5_HANDOFF.md.
