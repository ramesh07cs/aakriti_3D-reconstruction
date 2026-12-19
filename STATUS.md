# Aakriti — Project Development Status

Last updated: 18 December 2026

## Project title

Hybrid Classical–Learned 3D Reconstruction with
Confidence-Guided Matching and Quality-Constrained
Mesh Optimization.

## Current development status

- Level 0: Development environment verified.
- Level 1: Buddha dataset and catalog checks passed.
- Level 2: Full 96-image masking generated and overview reviewed; provisional use for prototype, individual mask approval pending.
- Level 3: Candidate image-pair generation and graph
  verification passed.
- Level 4: Masked SIFT extraction and independent checkpoint passed.
- Level 5: SuperPoint extraction and independent verification passed.
- Level 6: Classical and learned matching independently verified.
- Next: Level 7 — Geometric verification using RANSAC.
- Primary object: Buddha statue.
- Immediate target: Diagram Stage 8.
- Defense date reported as 21 December 2026, Nepal time. Hour unconfirmed.

## 1. Permanent project locations

- Parent directory: C:\FINAL_YEAR_PROJECT
- Project root: C:\FINAL_YEAR_PROJECT\Aakriti
- Virtual environment: .venv
- Standalone COLMAP: C:\FINAL_YEAR_PROJECT\Tools\COLMAP
- Previous environment backup:
  C:\FINAL_YEAR_PROJECT\Aakriti_venv_backup

## 2. Hardware

- OS: Windows 11
- CPU: AMD Ryzen 7 8845HS
- RAM: 16 GB
- GPU: NVIDIA RTX 4050 Laptop
- VRAM: 6141 MiB
- NVIDIA driver: 610.91

## 3. Development environment

- Python 3.11.7 x64
- Git 2.52.0.windows.1
- VS Code
- Git branch: main
- GitHub repository:
  https://github.com/ramesh07cs/aakriti_3D-reconstruction

## 4. Core dependencies

- NumPy 1.26.4
- OpenCV 4.11.0.86
- Pillow 12.2.0
- Matplotlib 3.10.8
- Pandas 2.3.3
- SciPy 1.15.3
- tqdm 4.67.1

## 5. Learned matching environment

- PyTorch 2.9.1+cu126
- Torchvision 0.24.1+cu126
- CUDA runtime 12.6
- Kornia 0.9.2
- Kornia RS 0.2.0
- SuperPoint pretrained weights downloaded
- LightGlue pretrained weights downloaded

LightGlue source revision:

5a650c444718caffc2669dc0094cde908f42dd73

## 6. Reconstruction environment

- Standalone COLMAP 4.2.1
- COLMAP commit bd1fcf6
- CUDA-enabled COLMAP build verified
- GPU SIFT extraction verified
- PyCOLMAP 4.2.1 CPU build
- Open3D 0.19.0
- Trimesh 4.7.4

## 7. Dependency management

- requirements-core.txt
- requirements-gpu.txt
- requirements-matching.txt
- requirements-reconstruction.txt
- requirements-lock.txt
- docs/ENVIRONMENT.md

Dependency snapshot recorded 86 lines.

Original lock file SHA-256:

5566C09E11099ECFCC7F895231BBD2EA7A749E0A701A4949358A57B07D92E4B7

## 8. Environment restoration

The project was relocated from C:\Aakriti to
C:\FINAL_YEAR_PROJECT\Aakriti.

The original virtual environment contained executable
launchers referencing the previous project location.

Corrective actions:

- Preserved the previous environment outside Git.
- Created a fresh Python virtual environment.
- Retrieved cached CUDA-enabled PyTorch packages.
- Restored dependencies from requirements-lock.txt.
- Verified dependency consistency.
- Confirmed an exact pip freeze snapshot match.
- Verified core and learned library imports.
- Verified GPU tensor computation.
- Confirmed no old executable path references detected.

Restoration status: PASS on the same Windows laptop.

Full restoration on a different computer remains untested.

## 9. Verified synthetic experiments

### Experiment 01 — OpenCV SIFT

Run ID: 20261217_081608_113195

- Resolution: 900 x 600
- Keypoints: 427
- Descriptor shape: (427, 128)
- Descriptor type: float32
- Status: PASS

### Experiment 02 — COLMAP GPU SIFT

Run ID: 20261217_144010_770

- Resolution: 900 x 600
- Camera model: SIMPLE_RADIAL
- Initial parameters: [1080, 450, 300, 0]
- Keypoints: 912
- Descriptor shape: (912, 128)
- Descriptor type: uint8
- Reported elapsed time: 0.036 minutes
- Exit code: 0
- Status: PASS

### Experiment 03 — Database inspection

- Cameras: 1
- Images: 1
- Keypoints: 912
- Descriptors: 912
- Raw matches: 0
- Verified matches: 0
- PyCOLMAP database reading: PASS

### Experiment 04 — Poisson reconstruction, depth 6

Run ID: 20261217_092438_781689

- Synthetic sphere radius: 1
- Input points: 5000
- Random seed: 42
- Vertices: 15470
- Triangles: 30936
- Reconstruction time: 0.4009 seconds
- Boundary edges: 0
- Non-manifold edges: 0
- Near-degenerate faces: 2
- Self-intersecting triangle pairs: 2
- Connected components: 1
- Trimesh watertight: True
- Open3D watertight: False
- Euler characteristic: 2
- Surface area error: 0.033593%
- Computed volume error: 0.006831%
- Radial RMSE: 0.000534

Status: Reconstruction successful, quality review required.

### Experiment 05 — Poisson reconstruction, depth 5

Run ID: 20261217_093617_496003

- Input points: 5000
- Random seed: 42
- Vertices: 4004
- Triangles: 8004
- Reconstruction time: 0.3121 seconds
- Boundary edges: 0
- Non-manifold edges: 0
- Near-degenerate faces: 0
- Self-intersecting: True
- Connected components: 1
- Trimesh watertight: True
- Surface area error: 0.030741%
- Computed volume error: 0.120103%
- Radial RMSE: 0.000642

Status: Reconstruction successful, quality review required.

Reducing depth removed the near-degenerate face warning
but did not eliminate reported self-intersections.

### Experiment 06 — SuperPoint and LightGlue

Run ID: 20261217_094534_101149

- Input: Synthetic image pair
- Rotation: 15 degrees in the image plane
- Scale: 0.90
- Translation: (20, 10) pixels
- Image A keypoints: 660
- Image B keypoints: 534
- Descriptor dimension: 256
- Predicted matches: 390
- Matches within 3 pixels: 238
- Matches outside 3 pixels: 152
- Precision at 1 pixel: 31.79%
- Precision at 3 pixels: 61.03%
- Precision at 5 pixels: 80.00%
- Mean error: 3.3006 pixels
- Median error: 2.0359 pixels
- Maximum error: 17.8609 pixels
- Mean matching score: 0.5885
- Extraction time: 1.24 seconds
- Matching time: 0.3608 seconds
- Peak PyTorch GPU allocation: 319.35 MiB

Status: GPU inference verified.

## 10. Current dataset

Five physical objects have been collected:

1. Buddha statue
2. Karuwa
3. Clay pot
4. Clay cup
5. Shivlinga

Buddha session S01 contains 96 JPEGs (35 bottom, 33 mid, 28 top). All decoded and passed hash checks. All 96 working PNGs remain eligible for masking. The local catalog check covered 192 files, 96 quality records, 4,560 unordered pairs, seven runs and 16 source records. SQLite integrity passed with zero foreign key violations.

- Catalog path: `data/metadata/catalog-20261218-111125-674518/aakriti.sqlite`
- SHA-256: `bbe8447b96e3ddd30bf3e1b8d674185103e42080a9ec5edf24b92f3e0eb8a955`
- See [Level 1 review](docs/LEVEL_1.md) for evidence and limitations.

Manual clockwise rotation and full turns were reported. Handheld capture, uneven steps and different starting views prevent assigning poses from filenames. EXIF camera model, focal length and capture time are missing. Possible crops remain unresolved.

## 11. Level 2 — Background segmentation and masking

- Twelve-view pilot comparison: GrabCut, box-only SAM and U²-Net/Rembg. U²-Net selected based on qualitative visual review; prepared SAM point refinement has no verified run result.
- Full run: 96 masks generated (35 bottom, 33 mid, 28 top); 0 degenerate; 96 foreground quality records; 46 images review-flagged; 0 automatically rejected.
- Flags: 38 border contact, 12 multiple components, 3 unusual foreground coverage (overlap allowed).
- Foreground coverage min/median/max: 22.85% / 37.29% / 52.63%.
- 12/12 pilot repeats pixel-identical, minimum repeat IoU 1.000; this is reproducibility, not ground-truth accuracy.
- Mean inference 0.93746 seconds/image; CPU explicitly selected in isolated Rembg source (separate environment under Tools/rembg-venv).
- User-supplied summary reports visual_review=PENDING. Contact sheets reviewed qualitatively; all 96 retained provisionally, not individually approved. Targeted mask review and downstream validation remain necessary.
- Source details and limitations: docs/LEVEL_2.md. Pin actual local run and checksums in docs/LEVEL_2_RUN.md using checkpoint verification before the next experiment.
- Do not overwrite original images or change recorded mask outputs in place.

## 12. Current limitations

- Final individual mask approval and downstream feature-mask conventions still pending.
- Real-image feature matching pending.
- Confidence-guided hybrid selector pending.
- Custom correspondence insertion pending.
- Real-object sparse reconstruction pending.
- CUDA PatchMatch execution pending.
- Real-object dense reconstruction pending.
- Real-object mesh generation pending.
- Synthetic mesh self-intersections unresolved.
- Automated quality recovery pending.

Synthetic experiments are environment verification
results and must remain separate from actual artifact
reconstruction experiments.

## 13. Next implementation steps

1. Recheck and pin the existing provisional 96-image mask manifest and run provenance.
2. Retain review flags; finalize mask approval or version corrections when required by downstream geometry.
3. Generate deterministic candidate pairs and validate graph connectivity, including cross-ring links.
4. Verify feature-mask coordinate conventions for both branches.
5. Keep the same mask and pair manifests for baseline and hybrid comparisons.
6. Preserve all run data for recovery.
7. Establish a masked SIFT reconstruction baseline.
8. Test CUDA dense reconstruction.
9. Implement SuperPoint and LightGlue matching.
10. Perform independent geometric verification.
11. Extract pair-quality numerical features.
12. Implement the rule-based hybrid selector.
13. Integrate selected matches with COLMAP.
14. Evaluate sparse and dense reconstruction.
15. Generate and assess the Buddha mesh.

## 14. Research constraints

- Preserve original photographs.
- Maintain independent baseline and hybrid experiments.
- Record intermediate outputs and configuration.
- Preserve numerical features for future ML training.
- Defer selector training until reliable labels exist.
- Use relative coordinate normalization.
- Avoid unsupported metric accuracy claims.
- Preserve raw meshes before recovery operations.
- Never fabricate experimental results.

## 15. Immediate objective

Complete a working Buddha reconstruction through
diagram Stage 8, including mesh generation and
quality assessment.

Prioritize real-data implementation and defense readiness.


## Level 3 Checkpoint

- Images retained: 96
- Candidate pairs: 934
- Recovery pairs: 3626
- Initial pair count reduction: 79.52%
- Connected components: 1
- Isolated images: 0
- Bridges: 0
- Articulation points: 0
- Degree min/median/mean/max: 15/18/19.46/29
- Technical verification: PASS
- Individual mask review: PENDING
- Geometric verification: PENDING

See docs/LEVEL_3.md for pinned provenance and results.
See docs/LEVEL_4_HANDOFF.md for the next module.

## Level 4 Checkpoint

Date: 18 December 2026

- Object: Buddha-S01
- Technical verification: PASS
- Images processed: 96/96
- Feature archives independently audited: 96
- Decodable overlays: 96
- Failed images: 0
- Total retained keypoints: 371946
- Minimum keypoints: 2034
- Median keypoints: 4096
- Maximum keypoints: 4096
- Descriptor dimension: 128
- Descriptor dtype: float32
- Maximum retained features per image: 4096
- Weak-feature images: 0
- Zero-feature images: 0
- Median grid coverage: 94.8043185 percent
- Boundary-risk features: 8.182102 percent
- Extraction time: 66.869 seconds
- Total execution time: 132.159 seconds
- Automatic image exclusions: 0

### Pinned run

runs/sift-features-20261218-170559-065929

### Remaining limitations

- Individual mask review: PENDING
- Overlay visual approval: NOT VERIFIED
- Geometric verification: NOT_RUN
- Boundary-risk indicators are diagnostic only.
- High feature counts do not establish matching accuracy.
- Real-object reconstruction remains unverified.

### Documentation

- docs/LEVEL_4.md
- docs/LEVEL_4_RUN.md
- docs/LEVEL_5_HANDOFF.md

### Next module

Level 5: SuperPoint feature detection and description.

Use the same pinned working images, foreground masks
and coordinate system. Preserve SIFT outputs unchanged.
Use the local RTX 4050 for learned feature extraction.


## Level 5 Checkpoint

Date: 18 December 2026

- Object: Buddha-S01
- Technical verification: PASS
- Images processed: 96/96
- Failed images: 0
- Feature archives independently audited: 96
- SIFT archives rechecked: 96
- Decodable overlays: 96
- Initially detected keypoints: 417710
- Foreground keypoints: 376396
- Retained SuperPoint keypoints: 339043
- Descriptor dimension: 256
- Minimum keypoints: 2338
- Median keypoints: 3567.5
- Maximum keypoints: 4096
- Median grid coverage: 100 percent
- Boundary-risk percentage: 16.3348 percent
- Weak-feature images: 0
- Zero-feature images: 0
- Extraction time: 15.1914 seconds
- Total execution time: 91.9105 seconds
- Peak allocated GPU memory: 1553.3555 MiB
- Pilot/full exact array agreement: 3/3
- Automatic image exclusions: 0

### Pinned run

runs/superpoint-features-20261218-173738-896445

### Remaining limitations

- Individual mask review: PENDING
- Overlay visual approval: PENDING
- Geometric verification: NOT_RUN
- Real reconstruction remains unverified.

### Documentation

- docs/LEVEL_5.md
- docs/LEVEL_5_RUN.md
- docs/LEVEL_6_HANDOFF.md

### Next module

Level 6: Classical SIFT and learned LightGlue matching.
Use the same 934 candidate pairs for both branches.
Preserve 3626 recovery pairs and all feature outputs.

## Level 6 Checkpoint

Date: 18 December 2026

- Object: Buddha-S01
- Technical verification: PASS
- Candidate pairs: 934
- Preserved recovery pairs: 3626
- Original feature archives audited: 192
- Full matching archives audited: 1868
- Pilot matching archives audited: 24
- Pilot overlays decoded: 24
- Matching execution failures: 0

### Classical SIFT branch

- Matcher: OpenCV BFMatcher
- Distance: L2
- Lowe ratio threshold: 0.75
- Successful pairs: 934
- Total raw correspondences: 34608
- Minimum matches: 4
- Median matches: 21
- Maximum matches: 1431
- Zero-match pairs: 0
- Matching time: 73.8114 seconds

### Learned LightGlue branch

- Features: SuperPoint
- Device: CUDA RTX 4050
- Filtering threshold: 0.10
- Successful pairs: 934
- Total raw correspondences: 717917
- Minimum matches: 0
- Median matches: 619
- Maximum matches: 2654
- Zero-match pairs: 1
- Zero-match pair: BOTTOM-030/MID-019
- Matching time: 78.7243 seconds
- Peak allocated GPU memory: 531.5684 MiB

### Reproducibility

- SIFT pilot/full exact indices: 12/12
- SIFT pilot/full exact scores: 12/12
- LightGlue pilot/full exact indices: 12/12
- LightGlue pilot/full exact scores: 12/12

### Pinned runs

- runs/matching-inputs-20261218-181030-166443
- runs/matching-pilot-20261218-181425-267561
- runs/matching-full-20261218-181657-630627
- runs/matching-audit-20261218-182853-742808

### Remaining limitations

- Individual mask review: PENDING
- Geometric verification: NOT_RUN
- Raw match counts do not establish accuracy.
- Camera calibration metadata unavailable.
- Real-object reconstruction remains unverified.

### Next module

Level 7: Independent geometric verification using RANSAC.

Use the saved raw correspondences from both branches.
Preserve original feature indices and matching scores.
Estimate fundamental matrices in working-image coordinates.
Save inlier masks, geometric models and residual errors.
Retain failed and insufficient-correspondence pair records.
Do not select the hybrid branch yet.


## Level 7 Checkpoint

Date: 18 December 2026

- Object: Buddha-S01
- Technical execution: PASS
- Independent archive audit: PASS
- Candidate pairs: 934
- Preserved recovery pairs: 3626
- Geometry archives audited: 1868
- Matching archives audited: 1868

### Geometric configuration

- Estimator: OpenCV USAC_MAGSAC
- Threshold: 2.0 pixels
- Confidence: 0.999
- Maximum iterations: 10000
- Random seed: 42
- CPU threads: 1
- OpenCV: 4.11.0
- Coordinate system: Working-image pixels

### SIFT branch

- Estimated models: 666
- No valid model: 257
- Insufficient correspondences: 11
- Raw correspondences: 34608
- Unique correspondences: 33228
- Raw inliers: 20041
- Unique inliers: 19030
- Pooled unique-inlier median residual: 0.221443 px
- Models below 15 unique inliers: 496
- Models with at least 15 unique inliers: 170
- Geometry processing time: 120.161849 seconds

### SuperPoint-LightGlue branch

- Estimated models: 867
- No valid model: 16
- Insufficient correspondences: 51
- Raw correspondences: 717917
- Unique inliers: 499644
- Pooled unique-inlier median residual: 0.765415 px
- Models below 15 unique inliers: 85
- Models with at least 15 unique inliers: 782
- Near-zero pair-median residuals: 64
- Native/common mask disagreements: 5
- Geometry processing time: 293.238180 seconds

### Model overlap

- Both branches: 631
- SIFT only: 35
- LightGlue only: 236
- Neither branch: 32
- Combined estimated-model edges: 902

### Graph diagnostics

Exploratory minimum support: 15 unique inliers.

- SIFT edges: 170
- SIFT connected components: 6
- SIFT largest component: 91/96
- SIFT isolated images: 5
- LightGlue edges: 782
- LightGlue connected components: 1
- LightGlue largest component: 96/96
- LightGlue isolated images: 0
- Combined diagnostic edges: 782

The exploratory cutoff is not a final acceptance rule.

### Pinned runs

- runs/geometry-inputs-20261218-185154-987453
- runs/geometry-pilot-20261218-185645-073572
- runs/geometry-full-20261218-190218-811376
- runs/geometry-audit-20261218-192446-122909

### Provenance

Geometry runner SHA256:
cc602a5740f29582d6a57a47d1c9e932e4bf73ab362c24fe7ada2e1dbde471da

Geometry manifest SHA256:
72d1b876d660e28e651001dd706d5886ef9c0af83c9094140c4b91602a3f19f9

Checkpoint verifier SHA256:
65795ef617c9a65e446bb2ffe52bc049aae789f2f7b4e6651b7f54b54244220f

### Findings and limitations

- LightGlue provides stronger geometric support.
- SIFT demonstrates model-estimation complementarity.
- No additional SIFT edges survive the exploratory
  15-inlier cutoff beyond the learned graph.
- BOTTOM-030/MID-019 remains unsuccessful in both branches.
- Homography-dominant flags: 0 in both branches.
- Homography estimation errors: 0 in both branches.
- Individual mask approval: PENDING
- Visual overlay approval: PENDING
- Pair acceptance: NOT_ASSESSED
- Camera pose verification: NOT_RUN
- Reconstruction accuracy: NOT_ESTABLISHED
- Hybrid selection: NOT_RUN
- ML selector training: POSTPONED

### Next module

Level 8: Pair-quality feature extraction.

Preserve both matching branches and all failed pairs.
Extract numerical confidence and geometric quality features.
Do not perform hybrid selection until Level 9.
Do not fabricate training labels.


## Level 8 Checkpoint

Date: 18 December 2026
Object: Buddha-S01

### Technical verification

- Input verification: PASS
- Pilot extraction: PASS
- Full extraction: PASS
- Independent checkpoint audit: PASS
- Candidate pairs: 934
- Recovery pairs preserved: 3626
- Branch records: 1868
- Fields per branch: 215
- Paired records: 934
- Fields per paired record: 410
- Total audited field checks: 784560
- Feature archives audited: 192
- Matching archives audited: 1868
- Geometry archives audited: 1868
- Masks audited: 96

### Pinned runs

- runs/pair-quality-inputs-20261218-194148-051903
- runs/pair-quality-pilot-20261218-195535-736736
- runs/pair-quality-full-20261218-195809-989940
- runs/pair-quality-audit-20261218-200827-198321

### Findings and limitations

- Numerical pair-quality extraction completed.
- CSV/JSON and pilot/full consistency verified.
- Both matching branches and failed pairs preserved.
- Mask review: PENDING
- Pair acceptance: NOT_ASSESSED
- Hybrid selection: NOT_RUN
- Camera pose verification: NOT_RUN
- Reconstruction accuracy: NOT_ESTABLISHED
- ML selector training: POSTPONED

### Next module

Level 9: Rule-based confidence-guided hybrid selector.

See docs/LEVEL_9_HANDOFF.md.


## Level 9 Checkpoint

Date: 18 December 2026. Object: Buddha-S01.

- Levels 9.1–9.5: technical PASS (local execution reported).
- Candidate pairs: 934; branch records: 1868; recovery pairs preserved: 3626.
- Strategies: SIFT 29, LEARNED 750, REJECT 155.
- Accepted pairs (SIFT / learned / hybrid): 168 / 779 / 779.
- Unique inliers: 14493 / 498659 / 454013.
- Largest image component: 80 / 96 / 96; components: 7 / 1 / 1.
- Isolated images: 5 / 0 / 0; cross-ring edges: 92 / 502 / 502.
- Bridges and articulation points: 11 / 0 / 0 each.
- Audit: 192 feature archives, 96 layouts, 1726 exports, 1868 matching and 1868 geometry archives, 3950 source hashes.
- Pilot/full agreement: 16 decisions, 27 layouts, 15 exports.
- Union/intersection deferred; final policy sensitivity pending.
- Mask and matching visual approval pending; camera poses and reconstruction accuracy not established.
- Next: Level 10 — custom COLMAP database integration.


## Level 10 Checkpoint

Date: 18 December 2026. Object: Buddha-S01.

- Custom COLMAP database integration: PASS.
- Input and compatibility verification: PASS.
- Real-pair integration pilot: PASS.
- Full three-database integration: PASS.
- Independent checkpoint audit: PASS.
- Images per database: 96.
- Candidate pairs: 934.
- Recovery pairs preserved: 3626.
- Keypoints (SIFT / learned / hybrid):
  371946 / 339043 / 710989.
- Verified pairs: 168 / 779 / 779.
- Verified inliers: 14493 / 498659 / 454013.
- Graph components: 7 / 1 / 1.
- Largest components: 80 / 96 / 96.
- Isolated images: 5 / 0 / 0.
- Aggregate database image records: 288.
- Aggregate keypoints: 1421978.
- Aggregate pair records: 1726.
- Aggregate verified inliers: 967165.
- SQL integrity, correspondence indices, fundamental
  matrices, graph topology and pilot consistency: PASS.

### Pinned runs

- runs/colmap-inputs-20261218-215119-108922
- runs/colmap-db-pilot-20261218-220406-263859
- runs/colmap-db-full-20261218-220816-896611
- runs/colmap-db-audit-20261218-221637-654399

Independent audit summary SHA256:
a883538e4a2819e3cd12605efe7a1ee062b794790f58e70a7231e65e4487fb42

### Remaining limitations

- Provisional per-image camera intrinsics.
- Cross-detector track fragmentation possible.
- Mask and matching visual approval pending.
- Camera poses: NOT_ESTIMATED.
- Sparse reconstruction: NOT_RUN.
- Reconstruction accuracy: NOT_ESTABLISHED.
- ML selector training: POSTPONED.

### Next module

Level 11 - Structure from Motion.

See docs/LEVEL_11_HANDOFF.md.

## Level 11 Checkpoint

Date: 18 December 2026
Object: Buddha-S01

- Structure from Motion: technical PASS.
- All three experimental branches executed.
- Mapper configuration equivalence: PASS.
- Original database preservation: PASS.
- Independent model audit: PASS.
- Binary model files audited: 15.
- Registered images (SIFT / learned / hybrid): 20 / 96 / 96.
- Sparse points: 1410 / 42866 / 43459.
- Mean reprojection error (px): 0.634393 / 1.339665 / 1.318277.
- Hybrid visual inspection: preliminary PASS.
- Learned visual similarity: user-reported.
- SIFT: incomplete reconstruction.
- Absolute geometric accuracy: NOT_ESTABLISHED.
- ML selector training: POSTPONED.

### Pinned runs

- runs/sfm-hybrid-primary-20261218-223734-7506173
- runs/sfm-learned-primary-20261218-224855-2115332
- runs/sfm-sift-primary-20261218-225820-3839775
- runs/sfm-audit-20261218-232439-7556065

### Next module

Level 12 - Sparse reconstruction quality assessment.

See docs/LEVEL_12_HANDOFF.md.

## Level 12 Checkpoint

Date: 19 December 2026
Object: Buddha-S01

- Sparse reconstruction quality assessment: technical PASS.
- All three experimental branches assessed.
- Historical binary fingerprints: 15/15 PASS.
- Checkpoint summaries verified: 6.
- Generated artifacts verified: 75.
- Diagnostic plots decoded: 10.
- Registered camera records: 212.
- Sparse points assessed: 87735.
- Observations assessed: 441553.
- Independent direct projection samples: 400.
- Maximum direct projection discrepancy: 6.845e-13 px.
- Original models unchanged: PASS.
- Points removed: 0.

### Comparative findings

- Branch order: SIFT / learned / hybrid.
- Registered images: 20 / 96 / 96.
- Sparse points: 1410 / 42866 / 43459.
- Mean point error (px): 0.634393 / 1.339665 / 1.318277.
- Mean observation error (px): 0.674937 / 1.559388 / 1.536034.
- Mean distinct views: 3.572340 / 5.050040 / 4.906855.
- Cross-ring points: 1277 / 27805 / 29113.
- Geometry diagnostic flags: 165 / 2010 / 2023.
- Radial distortion flags: 0 / 17 / 17.
- Learned/hybrid shared radial flags: 16.
- Invalid projections: 0.
- Nonpositive depths: 0.

Hybrid has modest favorable differences in several metrics,
but learned retains stronger distinct-view support.

General hybrid superiority: NOT_ESTABLISHED.

### Pinned runs

- runs/sparse-quality-inputs-20261219-101219-364760
- runs/sparse-quality-extraction-20261219-101520-931107
- runs/sparse-quality-reprojection-20261219-101758-875929
- runs/sparse-quality-camera-20261219-102144-840472
- runs/sparse-quality-geometry-20261219-102426-574539
- runs/sparse-quality-comparison-20261219-102717-472990
- runs/sparse-quality-audit-20261219-102922-654474

Independent audit summary SHA256:
ccec1052ca1613887d88083ba1cfbd588df2d89fbcc3c9e4a0556b884d8d523a

### Remaining limitations

- Provisional camera calibration and possible image cropping.
- Final visual mask approval pending.
- Repeated-image tracks in all branches.
- Spatial and radial distortion diagnostic flags.
- Absolute geometric accuracy: NOT_ESTABLISHED.
- Metric scale: NOT_ESTABLISHED.
- Surface completeness: NOT_ESTABLISHED.
- Dense reconstruction: NOT_RUN.
- ML selector training: POSTPONED.

### Development decision

Hybrid: conditional dense reconstruction candidate.
Learned: principal comparison baseline.
SIFT: incomplete classical baseline.

### Next module

Level 13 - Coordinate Alignment and Normalization.

See docs/LEVEL_13_HANDOFF.md.

## Level 13 Checkpoint

Date: 19 December 2026
Object: Buddha-S01

- Coordinate normalization and alignment: technical PASS.
- Original models verified: 3.
- Normalized models: 3.
- Aligned comparison models: 2.
- Transformations independently verified: 5.
- Point transformation checks: 132011.
- Observation transformation checks: 666686.
- Direct projection samples: 656.
- Maximum projection discrepancy: 2.046363079e-12 px.
- Original binary files verified: 15.
- Generated artifacts verified: 37.
- Track and observation identities: PASS.
- Original, normalized and aligned models unchanged: PASS.
- Points removed: 0.

### Alignment findings

- Learned/hybrid common cameras: 96.
- SIFT/hybrid common cameras: 20.
- Learned camera RMSE: 0.126559 -> 0.007788.
- SIFT camera RMSE: 1.092298 -> 0.064909.
- Learned relative RMSE: 0.008886.
- SIFT relative RMSE: 0.159824.
- Learned mean rotation difference: 0.133728 degrees.
- SIFT mean rotation difference: 4.002792 degrees.

All transformations preserve projections within numerical
tolerance. Relative camera agreement does not establish
physical reconstruction accuracy.

### Pinned independent audit

runs/coordinate-alignment-audit-20261219-110828-680270

Summary SHA256:
75888aa8104f6e302368bec9d298b119d1b15e70dc5e93d8b1b0b2fb284185bf

### Primary dense input

runs/coordinate-normalization-20261219-110102-313471/hybrid/sparse/0

### Remaining limitations

- Final visual mask approval pending.
- Camera calibration and distortion concerns.
- Repeated-image tracks.
- Absolute geometric accuracy: NOT_ESTABLISHED.
- Physical vertical axis: NOT_ESTABLISHED.
- Metric scale: NOT_ESTABLISHED.
- Surface completeness: NOT_ESTABLISHED.
- Dense reconstruction: NOT_RUN.
- ML selector training: POSTPONED.

### Next module

Level 14 - Dense Multi-View Stereo Reconstruction.

See docs/LEVEL_14_HANDOFF.md.

## Level 14 Checkpoint

Date: 19 December 2026
Object: Buddha-S01

- Technical verification: PASS.
- Visual assessment: CONDITIONAL PASS.
- Dense reconstruction: COMPLETED.
- Reference images: 96.
- Generated and decoded maps: 384.
- Full PatchMatch runtime: 1342.606 seconds.
- Mean geometric depth coverage: 36.233224%.
- Stereo fusion runtime: 39.365 seconds.
- Dense points: 636440.
- Exact duplicate points: 0.
- Finite coordinates: PASS.
- Colors and normals: available.
- Raw dense cloud integrity: PASS.

### Pinned dense input for Level 15

runs/dense-full-hybrid-20261219-131121-033119/fusion-geometric-20261219-134800-676818/fused.ply

SHA256:
6a98b2f6f00e6bef003d3a1b4c18169e97c27c37940407c3981bc6dbe1db8e86

### Remaining limitations

- Background contamination and isolated points.
- Uneven density and surface noise.
- Final foreground mask approval pending.
- Physical scale: NOT_ESTABLISHED.
- Absolute geometric accuracy: NOT_ESTABLISHED.
- Surface completeness: NOT_ESTABLISHED.

### Next module

Level 15 - Point Cloud Processing.

See docs/LEVEL_15_HANDOFF.md.

## Level 15 Checkpoint

Date: 19 December 2026
Object: Buddha-S01

- Point cloud processing: technical PASS.
- Independent checkpoint audit: PASS.
- Visual assessment: CONDITIONAL PASS.
- Raw dense points: 636440.
- SOR candidate: 633604.
- Radius candidate: 630075.
- Spatially cleaned points: 633059.
- Total removed from primary candidate: 3381.
- Retention from raw: 99.4688 percent.
- Spatial components: 68.
- Removed components: 21.
- Normal sign corrections: 13.
- Full-resolution candidate: 633059.
- Voxel-downsampled candidate: 381259.
- Experiment summaries verified: 5.
- Recorded artifacts verified: 21.
- Diagnostic plots decoded: 6.
- Voxel memberships verified: 633059.
- Original coordinate and color preservation: PASS.
- Raw cloud preservation: PASS.

### Primary mesh input

runs/point-cloud-normals-20261219-143948-701968/full_resolution.ply

SHA256:
27948d0870989aa9fb605b94779bd8df0193d84e63a61d2751724aa5c42ae8e6

### Independent audit

runs/point-cloud-audit-20261219-153605-290294

Summary SHA256:
7be429be607ce15aca01b09c573c8722d4bf9789fe5f9fbf951ce00ef02ffffe

### Remaining limitations

- Complete background removal: NOT_ESTABLISHED.
- Global outward normal orientation: NOT_ESTABLISHED.
- Absolute geometric accuracy: NOT_ESTABLISHED.
- Surface completeness: NOT_ESTABLISHED.
- Metric scale: NOT_ESTABLISHED.
- Mesh generation: NOT_RUN.
- ML selector training: POSTPONED.

### Next module

Level 16 - Mesh Generation.

See docs/LEVEL_16_HANDOFF.md.

## Level 16 Checkpoint

Date: 19 December 2026
Object: Buddha-S01
Branch: hybrid

- Mesh generation and optimization: technical PASS.
- Independent checkpoint audit: PASS.
- Visual assessment: CONDITIONAL PASS.
- Input cloud: 633059 points.
- Poisson depths evaluated: 8 and 9.
- Selected optimization depth: 9.
- Raw depth-9 vertices: 351691.
- Raw depth-9 triangles: 703162.
- Primary research candidate: M6A_edge_repair.
- Secondary demonstration candidate: M6B_dominant_component.
- Primary vertices: 347979.
- Primary triangles: 694402.
- Duplicate vertices: 0.
- Duplicate triangles: 0.
- Zero-area triangles: 0.
- Near-zero-area triangles: 104.
- Non-manifold edges: 0.
- Non-manifold vertices: 21.
- Boundary edges: 1474.
- Connected components: 77.
- Cloud-to-mesh RMSE: 0.0008573203425664536.
- Mesh-to-cloud RMSE: 0.0008211968681494947.
- Cloud coverage: 98.32116753730695 percent.
- Estimated unsupported surface: 0.018 percent.
- Estimated supported-area retention: 99.46950089700074 percent.
- Original total-area retention constraint: FAIL.
- Selection exception: DOCUMENTED.
- Experiment summaries verified: 9.
- Pinned files verified: 14.
- Selected meshes audited: 2.
- Vertex colors: PASS.
- Input preservation: PASS.

### Primary research mesh

runs/mesh-component-repair-20261219-165606-393971/M6A_edge_repair.ply

SHA256:
f4512aa1a8d743138585371dafff603d90c66f7cde36be600ced3879d1a3ac79

### Secondary demonstration mesh

runs/mesh-component-repair-20261219-165606-393971/M6B_dominant_component.ply

SHA256:
3a3bc69b1e4255fa27c4c6ca4f58eb8fe7ff71d170de8b42cedb8a72d7f2a72e

### Selection record

runs/mesh-selection-20261219-170653-030185/summary.json

SHA256:
e871f31bbc2f5677d4643c3ece7f9531227eab30d1d31ae569f07e1dd676f0bd

### Independent audit

runs/mesh-audit-20261219-170839-336986/summary.json

SHA256:
4d54dbb389c98afec8fb60d9ebc272b6020c6d4f235caf8a3cfc3ae92e9bf457

### Remaining limitations

- Watertight: false.
- Orientable: false.
- Vertex manifold: false.
- Self-intersection: DEFERRED_TO_LEVEL_17.
- Complete background removal: NOT_ESTABLISHED.
- Absolute geometric accuracy: NOT_ESTABLISHED.
- Surface completeness: NOT_ESTABLISHED.
- Metric scale: NOT_ESTABLISHED.
- Photographic UV texture mapping: NOT_IMPLEMENTED.
- Dense and mesh-level baseline comparison: NOT_PERFORMED.
- Original total-area retention constraint remains failed.
- ML selector training: POSTPONED.

### Next module

Level 17 - Formal Mesh Quality Assessment.

See docs/LEVEL_17_HANDOFF.md.
