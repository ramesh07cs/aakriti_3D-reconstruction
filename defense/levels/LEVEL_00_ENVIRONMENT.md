# Level 0 — Development Environment (Buddha-S01 project)

Status: **IMPLEMENTED (environment verified on the original laptop); evidence for the synthetic experiments is text-only.**
Evidence base: `docs/ENVIRONMENT.md`, `STATUS.md` §1–9, `requirements-*.txt`, `docs/Aakriti-Handoff.md`, `reference/Aakriti-Level-0/`, `defense/PROJECT_AUDIT.md` (Level 0), git history (`98ba3c9`, `98c1bbc`, `2389023`). Nothing was executed to prepare this document. Evidence tags: **[R]** recorded in a file, **[D]** documented in `STATUS.md`/docs but raw output not available, **[I]** interpretation, **n/a** not recorded.

## 1. Objective and role in the pipeline
Establish a reproducible Windows 11 environment in which every later stage can run (feature extraction, GPU matching, COLMAP reconstruction, Open3D meshing), and verify each capability on small **synthetic** inputs before touching the Buddha photographs. Level 0 produces no reconstruction artifact; it provides the toolchain and dependency pins that all other levels assume.

## 2. Problem addressed
- The project had **no surviving source code** at the start (`docs/Aakriti-Handoff.md`: "no existing project source code"); an earlier CPU-SIFT/PyCOLMAP trial had been run in a separate Linux environment (`reference/Aakriti-Level-0/`), and "no local Windows run, dense cloud, mesh, hybrid comparison or ML training" had been demonstrated.
- Heterogeneous components (CUDA PyTorch, a CUDA COLMAP build, a CPU PyCOLMAP wheel, Open3D, LightGlue) must coexist; a working `nvidia-smi` alone does not prove that GPU SIFT or PatchMatch runs (handoff).
- The project folder was later **relocated** (`C:\Aakriti` → `C:\FINAL_YEAR_PROJECT\Aakriti`), which broke the executable launchers in the old virtual environment, so the environment had to be rebuilt reproducibly (`STATUS.md` §8).

## 3. Inputs and dependencies
| Item | Detail |
|---|---|
| Previous levels | none |
| Inputs | Windows 11 laptop, Python 3.11 x64, Git, NVIDIA driver, internet access for wheels/weights, COLMAP Windows CUDA archive |
| Downstream consumers | every level; Level 1 uses Pillow/NumPy/OpenCV/pandas; L4–L7 OpenCV/PyTorch/LightGlue; L10–L13 PyCOLMAP; L14 COLMAP CLI; L15–L16 Open3D/SciPy |

## 4. Techniques and tools
This level does not implement algorithms; it **verifies** the following on synthetic data:
| Capability checked | Tool | Background technique |
|---|---|---|
| Classical features | OpenCV SIFT; COLMAP GPU SIFT | Scale-space extrema of difference-of-Gaussians, 128-d gradient-histogram descriptors |
| Database access | PyCOLMAP | COLMAP SQLite database read/write |
| Learned matching | SuperPoint + LightGlue (PyTorch, CUDA) | Learned detector/descriptor; attention-based matcher |
| Surface reconstruction | Open3D Poisson | Screened Poisson surface reconstruction from oriented points |

### 4.1 COLMAP vs PyCOLMAP (as recorded)
| | Standalone COLMAP 4.2.1 (commit `bd1fcf6`) | PyCOLMAP 4.2.1 |
|---|---|---|
| Build | Windows **CUDA** build, launcher `C:\FINAL_YEAR_PROJECT\Tools\COLMAP\COLMAP.bat` (outside the repo) | **CPU** wheel (`pycolmap.has_cuda == False`) |
| Verified capability | GPU SIFT extraction on a synthetic image (912 keypoints) [D] | Database reading (1 camera, 1 image, 912 keypoints) [D] |
| Role in later levels | Mapper (L11) and dense stereo (L14), run via command line | Database creation (L10), model reading/transform (L11–L13) |
| Implication | CUDA PatchMatch needs the standalone CUDA build | PyCOLMAP cannot run GPU stereo in this setup |

[I] Mapping this split to later levels is derived from `STATUS.md` §6 and the L10/L14 implementation; the CUDA PatchMatch run itself was first exercised in Level 14.

## 5. Mathematical foundations (background, not new implementation)
- **SIFT** keypoints are local extrema of the difference-of-Gaussians \(D(x,y,\sigma)=L(x,y,k\sigma)-L(x,y,\sigma)\); descriptors are 128-d (4×4 spatial bins × 8 orientations).
- **Poisson reconstruction** solves \(\Delta\chi = \nabla\cdot \vec V\) for an indicator function \(\chi\) from the oriented-point vector field \(\vec V\); mesh = iso-surface of \(\chi\). The synthetic test used a unit sphere (radius 1) with 5,000 points, seed 42.
- **Matching precision at \(\tau\) px** (Experiment 06): fraction of predicted matches whose reprojection error under the known synthetic similarity transform is ≤ \(\tau\).
Only the use of these methods in the tests is project-specific; the algorithms themselves are third-party.

## 6. Implementation workflow
1. Create `.venv` (CPython 3.11.7) and install layered requirements (`requirements-core/-gpu/-matching/-reconstruction.txt`; exact snapshot `requirements-lock.txt`, 86 lines [D]).
2. Install CUDA PyTorch (2.9.1+cu126, torchvision 0.24.1+cu126) from the PyTorch cu126 wheel index; LightGlue pinned to revision `5a650c444718caffc2669dc0094cde908f42dd73`.
3. Install the COLMAP 4.2.1 CUDA archive outside the repo; check the banner for version and CUDA.
4. Verify synthetic experiments 01–06 (below).
5. After relocation: preserve the old environment outside Git (`C:\FINAL_YEAR_PROJECT\Aakriti_venv_backup`), build a fresh venv, reuse cached CUDA wheels, restore from the lock file, run `pip check`, confirm an exact `pip freeze` match, GPU tensor computation and imports (`STATUS.md` §8).

## 7. Scripts and modules
| Item | Responsibility | Status |
|---|---|---|
| `verify_core.py`, `verify_lightglue.py`, `verify_mesh.py`, `diagnose_mesh.py`, `inspect_colmap_db.py` | Level 0 verification scripts (synthetic SIFT, SuperPoint/LightGlue, Poisson, COLMAP DB inspection) | **Not in the repository**: committed in `98ba3c9`/`98c1bbc`, deleted in `2389023`; copies reported at `C:\FINAL_YEAR_PROJECT\verification_scripts\` (outside the repo, not inspected here) |
| `scripts/inventory.py` | Standard-library photo inventory (hash and ring counts); started the dataset work | tracked |
| `reference/Aakriti-Level-0/` | Earlier starter diagnostic (`check.py`, `START.cmd`, sample masks, `sample-results/{masked,repeat}`) | untracked, Git-ignored; **not** the Level 0 synthetic runs |
| `docs/ENVIRONMENT.md` | Restoration procedure, weights SHA-256, reproduction limits | tracked |

## 8. Configuration and reasons
| Setting | Value | Documented reason |
|---|---|---|
| Python | 3.11.7 x64 | Handoff accepted Python 3.12 or 3.11; 3.11 chosen — specific reason not documented |
| PyTorch/CUDA | 2.9.1+cu126, CUDA 12.6 | Matches the RTX 4050 laptop driver (610.91); no other rationale recorded |
| LightGlue | pinned commit | Reproducibility; "keep the full LightGlue commit pinned" (`ENVIRONMENT.md`) |
| PyCOLMAP | CPU wheel | Used for database access; stated as such in `STATUS.md` §6 |
| Hardware | HP Victus (per handoff), Ryzen 7 8845HS, 16 GB RAM, RTX 4050 Laptop 6141 MiB, driver 610.91; ≈203 of 477 GB free at capture of the handoff screenshot | n/a |
| Pretrained weights | `superpoint_lightglue_v0-1_arxiv.pth` (47,500,279 B, SHA-256 `6FF7040D…C551A`), `superpoint_v1.pth` (5,206,086 B, `52B67086…C40E`) | Recorded as observed local files, not publisher signatures |

## 9. Experimental results (Level 0 synthetic checks; all [D] from `STATUS.md` §9)
| Experiment (run ID) | Result |
|---|---|
| 01 OpenCV SIFT (`20261217_081608_113195`) | 900×600 image; 427 keypoints; descriptors (427,128) float32; PASS |
| 02 COLMAP GPU SIFT (`20261217_144010_770`) | SIMPLE_RADIAL, initial parameters [1080, 450, 300, 0]; 912 keypoints; uint8 (912,128); 0.036 min; exit 0; PASS |
| 03 Database inspection | 1 camera, 1 image, 912 keypoints and descriptors, 0 raw/verified matches; PyCOLMAP read PASS |
| 04 Poisson depth 6 (`20261217_092438_781689`) | 5,000 points → 15,470 V / 30,936 T in 0.4009 s; boundary 0; non-manifold 0; near-degenerate 2; self-intersecting pairs 2; Euler characteristic 2; area error 0.033593 %; volume error 0.006831 %; radial RMSE 0.000534; Trimesh watertight True, Open3D watertight False |
| 05 Poisson depth 5 (`20261217_093617_496003`) | 4,004 V / 8,004 T in 0.3121 s; near-degenerate 0; self-intersecting True; area error 0.030741 %; volume error 0.120103 %; radial RMSE 0.000642 |
| 06 SuperPoint + LightGlue (`20261217_094534_101149`) | Synthetic pair (15° in-plane rotation, scale 0.90, translation (20,10) px): 660/534 keypoints, 390 matches; within 1/3/5 px = 31.79 / 61.03 / 80.00 %; mean error 3.3006 px (median 2.0359, max 17.8609); mean matching score 0.5885; extraction 1.24 s; matching 0.3608 s; peak PyTorch GPU 319.35 MiB |
| Restoration (`STATUS.md` §8) | Fresh venv from `requirements-lock.txt`, `pip check` consistent, pip-freeze match, GPU tensor test, no old path references — **PASS on the same laptop**; other computer untested |
| Earlier template sample (`reference/Aakriti-Level-0/sample-results/masked/summary.json`) | CPU SIFT with rough colour mask on 6 images: 6/6 registered, 270 points, mean error 0.7646 px (separate Linux trial) [R] |

## 10. Observations and findings
- [O] Depth 6 → depth 5 removed the near-degenerate faces (2 → 0) but **not** the self-intersection (both runs reported it); Open3D and Trimesh disagreed on watertightness for depth 6. This early evidence already showed that Poisson output needs explicit quality checks, which motivated the Level 16 diagnostics.
- [O] The synthetic SuperPoint/LightGlue precision is modest at 1 px (31.79 %) but reaches 80 % at 5 px under a synthetic similarity transform; this is a smoke test, not an accuracy benchmark.
- [I] The synthetic spheres demonstrate tool function only; they say nothing about real-object reconstruction quality.

## 11. Output artifacts and downstream use
| Artifact | Location | Use |
|---|---|---|
| Lock/requirement files | `requirements-*.txt` | Environment restoration for all levels |
| Environment guide | `docs/ENVIRONMENT.md` | Clean-checkout restoration; weights hashes |
| Weights cache | `%USERPROFILE%\.cache\torch\hub\checkpoints\` (outside repo) | L5, L6 |
| Synthetic run outputs | **none found** under `runs/` | — |

## 12. Verification and checkpoint status
- [D] Experiments 01–06 recorded PASS (with the Poisson quality caveats above).
- [D] Restoration PASS on the same Windows laptop; expected output `[4.0, 9.0]` and `pycolmap.has_cuda == False` (`ENVIRONMENT.md`).
- Lock-file SHA-256 recorded in `STATUS.md` §7: `5566C09E…E4B7` (full value there); **not recomputed** here.
- No Level 0 checkpoint script exists in the repo.

## 13. Challenges, limitations, unresolved issues
| Issue | Status |
|---|---|
| Level 0 raw outputs, logs and scripts are missing from the repo/`runs/` | OBSERVED; numbers rest on `STATUS.md` text |
| Verification scripts reportedly contain old run IDs (`ENVIRONMENT.md`) | OBSERVED (documented) |
| Restoration verified only on one laptop | OBSERVED |
| COLMAP and the Rembg venv live outside the repository (`Tools\COLMAP`, `Tools\rembg-venv`) | OBSERVED |
| Kornia is pinned but no tracked script imports it | OBSERVED from import scan; use not confirmed in the `.venv` |
| Hardware limits (6 GB VRAM, 16 GB RAM) later constrained dense reconstruction (L14: 1024 px images; free RAM 3.23 GiB at preflight) | OBSERVED later |
| The `STATUS.md` header ("Next: Level 7", "Last updated 18 December") is stale | OBSERVED |

## 14. Viva questions
1. **Why separate COLMAP and PyCOLMAP?** The installed PyCOLMAP wheel is CPU-only (`has_cuda False`), while the standalone COLMAP build is CUDA-enabled; the project uses PyCOLMAP for database/model access and the CUDA binary for GPU stages.
2. **Why test on synthetic data first?** To confirm each tool (GPU SIFT, database API, Poisson, LightGlue) works before attributing any failure to the real photographs; the results validate the environment, not the reconstruction.
3. **What did the Poisson tests reveal?** Both sphere meshes reported self-intersections; depth 5 removed near-degenerate faces but not the self-intersection, so mesh quality must be checked explicitly.
4. **How is the environment reproduced?** `requirements-lock.txt` plus the CUDA wheel index, a pinned LightGlue commit, and documented weight hashes; verified by restoring a fresh venv on the same laptop. Restoration on another computer is untested.
5. **Why does the project rely on a pinned LightGlue commit?** Learned matching results must be reproducible; the commit `5a650c44…` and weight SHA-256 values are recorded.
6. **What evidence for Level 0 is missing?** The raw outputs and scripts of the six synthetic experiments are not in the repository; the numbers come from `STATUS.md`.
7. **Does Level 0 prove the pipeline works on the Buddha?** No. It only shows the toolchain runs on synthetic inputs; real-image results start at Level 1 onward.

## 15. Evidence references
`docs/ENVIRONMENT.md`; `STATUS.md` §1–9; `requirements-core.txt`, `requirements-gpu.txt`, `requirements-matching.txt`, `requirements-reconstruction.txt`, `requirements-lock.txt`; `docs/Aakriti-Handoff.md` §3, §5; `reference/Aakriti-Level-0/sample-results/masked/summary.json`; git commits `98ba3c9`, `98c1bbc`, `2389023`; run IDs listed in §9 (not present under `runs/`).
