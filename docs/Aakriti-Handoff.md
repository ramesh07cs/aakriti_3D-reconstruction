# Aakriti | 3D reconstruction handoff

**17 December 2026 • Computer Engineering major project • Thapathali Campus, Tribhuvan University**

**Start at Level 0.** The student explicitly corrected the earlier statement about source code. They have their own photographs, documentation and a laptop, but **no existing project source code**. Do not ask for a previous repository. A previous assistant ran a separate diagnostic on a few samples. A new folder template is available. Neither establishes that the student has installed or implemented the system locally.

**Immediate goal** — Within the three days the student reported before their next defense, demonstrate at least one real object through **diagram Stage 8, mesh generation and quality assessment**. The exact defense time was not confirmed. The proposed working dates were 17–19 December 2026, Nepal time. If returning later, update the plan against the real time remaining.

## 1. First message to use in Chat mode

> Read Aakriti-Handoff.md and the mid-term report in this project. We have no original source code. Start at Level 0 on Windows 11 and help me create the folders, files and environment from scratch. Use the starter template if I have extracted it. Do not assume anything is installed. Start with one short PowerShell check, explain each command and tell me what output to send. Then guide me one checkpoint at a time to a masked Buddha reconstruction, mesh and quality assessment for my defense. Explain the theory and viva questions as we build. Distinguish the SIFT baseline, the proposed hybrid method and what we have actually tested.

For the next assistant, first check whether recent messages already contain the results. If not, ask the student to open **Windows PowerShell** and run this read-only block. No administrator access is needed.

```powershell
Get-Command py, python, git, nvidia-smi, colmap -ErrorAction SilentlyContinue |
    Select-Object Name, Source
if (Get-Command py -ErrorAction SilentlyContinue) { py -0p }
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
}
Get-PSDrive -PSProvider FileSystem | Select-Object Name, Free
```

Missing output means a command was not found on the current PATH. Check before reinstalling anything. Confirm the actual project folder. Use native Windows first and a separate virtual environment. Python 3.12 x64 or 3.11 x64 is the initial suggestion. Verify compatibility with the selected releases. Explain how to open PowerShell in the project root. Never assume a D drive or a specific username. Avoid changing global execution policy.

## 2. What exists and what is pending

| Evidence | Status and consequence |
|---|---|
| Mid-term report, Chapter 5 | Describes Modules 1 and 2 as implemented at the time of writing. The student has no source now. Rebuild and verify ingestion, metadata, quality control and masking. |
| Project specification | Broader design, research questions and evaluation plan. Use the mid-term report for the revised scope. Section 3.4.5 removes real-world metric scale recovery. Use canonical orientation, centering and relative scale only. |
| Workflow illustration | Nine numbered stages plus visualization. Stage numbers differ from the report's module numbers. The deadline means Stage 8 in the illustration. |
| Local environment | No PowerShell results yet. Python, Git, GPU driver, CUDA-enabled COLMAP and package versions are unconfirmed. |
| Photos | Five objects reported. Fourteen WebP samples examined. Original full rings have not been received or tested in this conversation. |
| Previous experiment | CPU SIFT and sparse PyCOLMAP trials ran in a separate Linux environment. No local Windows run, dense cloud, mesh, hybrid comparison or ML training has been demonstrated. |
| New starter package | Aakriti-Starter.zip provides a clean layout and inventory tool. Its reference folder holds the previous diagnostic. Extraction, local setup and full-data testing are still pending. |

## 3. Laptop and original captures

The screenshot shows an HP Victus laptop, Ryzen 7 8845HS, 16 GB RAM, NVIDIA GeForce RTX 4050 Laptop GPU with 6 GB VRAM and integrated Radeon graphics. About 203 GB of 477 GB was free at capture time. Keep one object active at a time. Start at reduced working resolution with modest thread counts. Preserve full-resolution originals. The desktop GPU driver, local COLMAP build and Python package have separate capabilities. A working nvidia-smi alone does not prove that PatchMatch runs. Test CUDA-enabled dense stereo early. Keep Colab as an optional fallback if local GPU setup fails.

The student rotated the artifact while the camera remained mostly fixed. They reported a full rotation in 15-degree steps at top, centered and bottom heights. Treat these as rings, with 24 distinct positions per complete ring, about 72 per object and 360 across five if complete. A repeated 360-degree endpoint is the same nominal angle as zero. Count actual files, distinguish duplicates and check rotation direction and start angle. “Bottom” is a low camera angle and does not establish underside coverage.

| Object | Samples seen | Practical concern |
|---|---:|---|
| Golden Buddha | 6, two at each height | First trial. Distinctive face, robe and base. Shiny surface and highlights. |
| Brass karuwa | 2 top | Engraving may help. Spout, reflections and repeated patterns need inspection. |
| Red clay pot | 2 top | Symmetry, low texture, rim and deep interior. |
| Clay cup | 2 top | Smooth surface and partly blurred rim or interior. |
| Shivlinga | 2 top | Smooth, dark and reflective. Cloth dominated one match test. |

All 14 supplied WebP copies lacked readable EXIF in the earlier inspection. The Buddha top and centered samples were 1153 × 2048, bottom 1536 × 2048. Check originals for focal length, zoom, cropping and orientation. Do not force all images into a single calibration group. Preserve original names, including the sample spelling “budda”. Map centered to mid in the manifest.

**Turntable risk.** The object moves relative to the stationary background. Matches on the cloth, table, curtain or window can be geometrically consistent with the wrong motion. Use white foreground and black background masks. Review the outline, thin details and internal holes at multiple angles. Ensure masks follow the same orientation and size as the processed images. For COLMAP, mid/012.jpg corresponds to mid/012.jpg.png under the mask root. Mask both feature branches and check that background geometry does not return during dense processing. Inspect the full dataset before requesting recapture.

## 4. Measured sample results

Source evidence is in the earlier Aakriti-Level-0.zip and Aakriti-Matches.html. The sample work used PyCOLMAP 4.2.1 with CPU SIFT. WebP copies were decoded to PNG. The masked tests used a rough gold-color foreground mask, a 1600-pixel feature extraction limit, a 4096-feature setting and independent camera parameters per photo. The mask is specific to this statue and background.

| Trial on six Buddha samples | Largest registered set | Sparse 3D points | Mean reprojection error | Mean track length |
|---|---:|---:|---:|---:|
| First unmasked, 1800 px limit | 4/6, two partial models | 207 in larger model | 0.593 px | 3.053 |
| Unmasked, 1600 px limit | 6/6 | 274 | 0.795 px | 3.190 |
| Precomputed gold masks | 6/6 | 270 | 0.765 px | 3.204 |
| Repeat with integrated gold masks | 6/6 | 267 | 0.723 px | 3.213 |

The unmasked runs used different feature settings. These observations do not establish that masking improved accuracy. Never sum registrations from separate models. Reprojection error measures consistency with image observations. It cannot establish real-world accuracy or full-surface coverage. Six views from a limited arc aligned in the masked trials. Both sides and the full back remain unverified.

| Sample pair | Raw SIFT matches | Geometric inliers |
|---|---:|---:|
| Buddha centered, masked | 1531 | 1516 |
| Buddha top, masked | 792 | 770 |
| Buddha bottom, masked | 428 | 412 |
| Shivlinga top, unmasked | 939 | 913 |
| Cup top, unmasked | 162 | 141 |
| Karuwa top, unmasked | 111 | 58 |
| Clay pot top, unmasked | 24 | 20 |

In the first masked run, none of the four direct top-to-centered pairs passed verification. Bottom views helped connect the groups. Inspect cross-ring links before dense processing. In the first Shivlinga image, 547 of 913 inlier locations were below row 1800 on the cloth. A high count alone can be misleading. Other objects were tested without masks at a different extraction size, so avoid ranking methods by these counts.

The optional offline viewer covers 19 same-object pairs. Its JavaScript and data were checked but browser rendering was not verified. The earlier diagnostic includes a Windows launcher, requirements, script, two sample PLY clouds, masks, CSVs and JSON summaries. It is a small baseline with an exhaustive matcher and an input limit of 100 files. Its Windows launcher was not tested. The six sample masks are not masks for the original collection.

## 5. Build order for the defense

The first priority is a working, clearly identified SIFT baseline on one object. Test the dense command early, before investing the remaining time in custom matching. Pursue the hybrid prototype alongside the baseline as time permits. Do not describe baseline results as hybrid results.

| Stage | Work | Evidence to save |
|---|---|---|
| 0 | Confirm environment, GPU driver and tools. Extract or create the project tree, isolate dependencies and record versions. | Environment log and folder inventory |
| 1 | Ingest originals, store object/session/ring IDs, validate decoding and orientation, check resolution, exposure, blur, duplicates and visibility. Inspect masks. Generate candidate pairs. | Per-image manifest, accepted/rejected reasons, ring counts, mask previews |
| 2 | Extract SIFT and pretrained SuperPoint features independently in the object region. | Keypoints, descriptors, overlays and timing |
| 3 | Match SIFT using BF or FLANN with a ratio test. Match SuperPoint using pretrained LightGlue. | Separate raw match sets with consistent coordinates |
| 4 | Verify each branch independently with RANSAC and appropriate fundamental or essential geometry. | Inlier overlays, counts, error, coverage and failure reasons |
| 5 | Compute pair features and use an interpretable rule-based selector. Save decisions and prepare future training features. | Feature CSV, strategy per pair, reasons and runtime |
| 6 | Integrate selected correspondences, run incremental SfM, triangulation and bundle adjustment. Check cameras and sparse points. | Registration by ring, camera plot, reprojection error, track length and sparse PLY |
| 7 | Undistort registered images, estimate depth with CUDA-enabled PatchMatch and fuse depth maps. | Dense PLY, point count, coverage, runtime and memory |
| 8 | Filter outliers, check and orient normals, generate a candidate Poisson mesh or supported alternative, measure defects and review geometry. | Raw mesh, quality report, inspected views and any before/after repair comparison |

**Day 1.** Establish Windows setup, inventory and inspect masks. Run the complete Buddha sparse baseline. Test GPU dense stereo on a small connected subset. Begin the two matching branches. If a ring is disconnected, inspect ordering, masks and intermediate views now.

**Day 2.** Secure a dense baseline and a first mesh early. Implement and verify hybrid pair selection and COLMAP import. Preserve baseline and hybrid databases separately. If integration fails, retain the working baseline and present the selector experiment separately with its limitation.

**Day 3.** Finish mesh checks, rerun the strongest pipeline, save evidence, record a backup demonstration and rehearse. Try a second object only after securing the first. The deadline is tight and success depends on the full photo coverage and local tools.

**Stage 8 acceptance.** Inspect camera trajectories and confirm that the object, rather than the background, was recovered. Record vertex and face counts, boundary and non-manifold edges, duplicate or degenerate faces, connected components, normal consistency, watertightness and self-intersections where practical. Compare silhouettes and point-to-surface distances, including weakly supported regions. A closed Poisson surface may fill unseen areas. Identify unsupported geometry. Save defect severity, decision and reason. Retry the earliest failed step, use limited local repairs for local defects and keep the original mesh. Mark unavailable texture/web checks as deferred. Stage 9 optimization, GLB publication and web viewing are later goals.

## 6. Research design for the hybrid selector

The project title is “Hybrid Classical–Learned 3D Reconstruction with Confidence-Guided Matching and Quality-Constrained Mesh Optimization.” The question is whether choosing reliable correspondences per image pair improves reconstruction over fixed matching methods on Nepali artifacts. Compare SIFT-only, learned-only and hybrid runs under the same conditions. No improvement has yet been demonstrated.

- Generate neighboring and short-sequence pairs, close each ring and connect overlapping views across heights. Check the starting angles before treating file indices as equivalent viewpoints. Include difficult and low-overlap pairs for rejection tests.
- Preserve each branch's candidate count, verified inlier count and ratio, Sampson error, inlier distribution and image coverage, matching quality, agreement, pose status, expected overlap, difficulty tags and processing cost. Use only values available at inference. SIFT ratio and LightGlue confidence need separate interpretation.
- Choose A SIFT, B SuperPoint–LightGlue, C verified union, D verified intersection or E rejection. Keep branch-specific keypoints traceable. Use a documented spatial tolerance for agreement, remove duplicates, resolve conflicts and rerun geometric verification on combined or shared matches. Reject unreliable geometry. Treat initial thresholds as provisional.
- Keep a consistent keypoint index per image across every pair. Write selected verified correspondences to COLMAP's two_view_geometries with valid cameras, images and keypoints. Read back pair IDs, counts and indices and compare against the decisions. Avoid rematching over the custom results. If both branches run before selection, include both in the runtime cost.
- Later, train a compact model on numerical features. Compare logistic regression, decision tree, random forest and gradient boosting. The pretrained feature networks do not need retraining for this prototype. Generate labels from independent reference-pose and downstream reconstruction performance. Avoid copying the rules into labels. Log ties, abstentions and class imbalance.
- Split by physical object, grouping repeated scans, devices and lighting variants. Keep test objects unseen. Five objects permit a pilot with limited generalization evidence. Report macro F1, confusion matrix, calibration, per-strategy results, registration, reconstruction completeness, reprojection error and processing cost. Evaluate the final reconstruction even if the label prediction differs.

## 7. Public dataset research to revisit after the deadline

No public collection with the exact five target labels was found in the previous search. The plan is to derive labels from public data and test on the student's artifacts. These archives were researched, not downloaded or benchmarked in this conversation.

| Source | Role and constraints |
|---|---|
| [Skoltech3D](https://skoltech3d.appliedai.tech/) and [repository](https://github.com/Skoltech-3D/sk3d_data) | Preferred later pilot. 107 scenes, 100 views, calibration, multiple sensors and reference scans. CC BY-NC 4.0. White pot, green carved pot, golden bust, dragon and yellow dragon pot total about 7.7 GiB for Kinect RGB plus calibration. |
| [DTU MVS](https://roboimagedata.compute.dtu.dk/?page_id=36) | 124 scenes at 49 or 64 positions, calibrated reference geometry. The 6.3 GB sample is a starting point. Group rotated scans of the same object. |
| [DTU Point Feature](https://roboimagedata.compute.dtu.dk/?page_id=24) | 60 scenes, 119 viewpoints and 19 light sources. Large supplementary matching benchmark. |
| [LR3D-CULT 1](https://data.mendeley.com/datasets/j5wd88d559/1) and [2](https://data.mendeley.com/datasets/jr23fnrvx2/1) | 180 rendered views per object. Test synthetic-to-real transfer separately. Review asset permissions. |
| [Middlebury](https://vision.middlebury.edu/mview/data/) | Small calibrated TempleRing and DinoRing examples, about 22 MB combined. Their 640 × 480 images fall below the report's 800-pixel short-side rule. Use a documented test configuration. |
| [THU-MVS](https://www.aoki.ecei.tohoku.ac.jp/mvs/) and [Buddha head](https://zenodo.org/records/1203283) | Optional figurine mesh checks and a separate example. The Zenodo statue differs from the student's statue. |

An earlier illustrative expansion proposed 40 Skoltech groups, 30 DTU groups, 10 synthetic and 20 local objects, about 27,500 sampled pairs and a 74/13/13 group split. These were planning estimates, never a minimum requirement or a description of actual data. Do not spend the three-day deadline collecting these datasets.

## 8. Project folders, sources and continuity

The optional starter ZIP extracts as Aakriti. The project root contains README.md, STATUS.md, config.json, scripts/inventory.py, src/aakriti, tests, docs, data, runs and reference. The reference folder is separate from the new implementation. No packages are installed by extracting the archive.

| Location | Contents |
|---|---|
| data/raw/Buddha/top, mid, bottom, extra | Copies of originals in capture order. Keep original files immutable. Other object directories follow the same convention. |
| data/processed and data/masks | Orientation-corrected working images and aligned binary masks under matching object/ring folders. |
| data/metadata and data/reports | Planned SQLite metadata store and exported manifests. Starter inventory writes only to data/reports. |
| runs | Separate timestamped experiments with method, parameters, versions, logs, metrics and outputs. |
| reference | Standalone earlier diagnostic and example outputs. Keep it separate from the student's results. |

After extraction, from the folder containing config.json, run `py -3.12 scripts/inventory.py` if Python 3.12 was confirmed. Substitute `py -3.11` for 3.11. The inventory uses the Python standard library, reads file sizes and hashes, flags byte duplicates and lists ring counts. It does not verify image quality, pose or angular coverage. Start with the full Buddha originals. Keep a separate backup of raw data.

**Add to Project Sources in this order, skipping existing entries.**

1. Aakriti-Handoff.md for the current state and constraints.
2. 02-3D-Reconstruction-Major-Project-Mid-Term.pdf for methodology and module definitions. Focus on §§3.4, 4.4–4.7 and Chapters 5–6.
3. Final_Hybrid_3D_Reconstruction_Project_Specification.md for wider research context, with the scale correction above.
4. As work advances, a current STATUS.md, config.json, dependency list, relevant source modules and compact result summaries. Keep one current version of each. Older presentation, notes and workflow image are optional.
5. Share individual problem photos and matched masks in the working chat when required. Keep full datasets, environments, weights, caches and large reconstruction files locally. Do not include private credentials or device identifiers. A local path alone does not grant the chat access. If an archive is unreadable, attach the specific text files.

**Learning style.** Start from fundamentals. For each step explain the purpose, the command, expected result, a failure check and one viva question. The student has been introduced to pixels, 2D vs 3D, parallax and matching. Revisit camera models, calibration, epipolar geometry, triangulation, SfM, dense stereo and meshing when each becomes relevant. Do not assume mastery. Prefer a few short steps per response. Record successful commands, unresolved errors and the next checkpoint in STATUS.md at the end of each session.

**Technical references** — [COLMAP installation](https://colmap.github.io/install.html), [tutorial](https://colmap.github.io/tutorial.html), [FAQ on masks and CUDA](https://colmap.github.io/faq.html), [database format](https://colmap.github.io/database.html), [PyCOLMAP 4.2.1](https://pypi.org/project/pycolmap/4.2.1/), [LightGlue](https://github.com/cvg/LightGlue), [Open3D surface reconstruction](https://www.open3d.org/docs/release/tutorial/geometry/surface_reconstruction.html).
