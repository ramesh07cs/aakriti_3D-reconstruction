# Aakriti | Restoring the Windows environment

Recorded 17 December 2026 from local verification logs. Keep this guide in `docs/ENVIRONMENT.md`. Use it for a future clean checkout. Leave the working environment and all original photographs intact.

## Recorded system

| Component | Observed value |
|---|---|
| Platform | Windows 11 x64, CPython 3.11.7, Git 2.52.0.windows.1 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB, driver 610.91 |
| PyTorch | 2.9.1+cu126, torchvision 0.24.1+cu126, CUDA 12.6 build |
| COLMAP | Windows CUDA 4.2.1, bd1fcf6, launcher C:\FINAL_YEAR_PROJECT\Tools\COLMAP\COLMAP.bat |
| PyCOLMAP | 4.2.1 CPU wheel for database access |
| Geometry | Open3D 0.19.0, Trimesh 4.7.4, NumPy 1.26.4 |
| Matching | Kornia 0.9.2, kornia_rs 0.2.0, [LightGlue revision](https://github.com/cvg/LightGlue/tree/5a650c444718caffc2669dc0094cde908f42dd73) |

The 86-line requirements-lock.txt is a pip freeze snapshot. Preserve requirements-gpu.txt for the CUDA wheel index. A fresh virtual environment restoration was verified on 17 December 2026 on the original Windows laptop. Inspect local paths and direct references before sharing the snapshot. Keep the full LightGlue commit pinned.

## Future restore in PowerShell

Use a fresh checkout with the requirements files, Git on PATH, a compatible NVIDIA driver and Python 3.11 x64. Start in the checkout root. Run each block separately and stop on errors.

First create a new isolated environment. The guard protects an existing .venv. The Python path below avoids dependence on shell activation.

```powershell
if (Test-Path .venv) { throw "Use a fresh checkout." }
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python --version
```

Fetch the two GPU wheels from [PyTorch](https://pytorch.org/get-started/previous-versions/) into the ignored environment. The next block resolves their dependencies from the full snapshot.

```powershell
& $python -m pip download --no-deps --only-binary=:all: --dest .venv\gpu-wheels --index-url https://download.pytorch.org/whl/cu126 torch==2.9.1+cu126 torchvision==0.24.1+cu126
```

Install the pinned packages using those local wheels and the normal package index. Check dependencies, then confirm both a CUDA operation and imports. Expect [4.0, 9.0] and PyCOLMAP CUDA False on this setup.

```powershell
& $python -m pip install --find-links .venv\gpu-wheels -r requirements-lock.txt
& $python -m pip check
& $python -c "import torch, torchvision, pycolmap, open3d, trimesh, cv2; from lightglue import SuperPoint, LightGlue; print(torch.__version__, torch.cuda.get_device_name(0), torch.tensor([2.,3.],device='cuda').square().tolist(), pycolmap.has_cuda)"
```

Extract the [COLMAP 4.2.1 Windows CUDA archive](https://github.com/colmap/colmap/releases/tag/4.2.1) with bin and plugins beside the launcher. Check the banner for 4.2.1 and CUDA.

```powershell
& "C:\FINAL_YEAR_PROJECT\Tools\COLMAP\COLMAP.bat" -h
```

## Pretrained weights

The first model load used [LightGlue release v0.1_arxiv](https://github.com/cvg/LightGlue/releases/tag/v0.1_arxiv). The LightGlue download named superpoint_lightglue.pth has a different local cache name. These SHA-256 values identify the observed local files. They are not independent publisher signatures.

| Cached file | Bytes | SHA-256 |
|---|---:|---|
| superpoint_lightglue_v0-1_arxiv.pth | 47500279 | 6FF7040D0A497FC6639337946D7538DAE07428C18F77A067A0B5A960E7CC551A |
| superpoint_v1.pth | 5206086 | 52B6708629640CA883673B5D5C097C4DDAD37D8048B33F09C8CA0D69DB12C40E |

After downloading the weights, print each name with its digest and compare both rows before using them in experiments.

```powershell
Get-ChildItem "$HOME\.cache\torch\hub\checkpoints\superpoint*.pth" -File |
    ForEach-Object { "$($_.Name) $((Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash)" }
```

## Reproduction limits

Git ignores data and runs. Restore them separately from backups. The current verification scripts include old run IDs. After regenerating inputs with verify_core.py, point verify_lightglue.py to the new test_image.png. Update inspect_colmap_db.py and diagnose_mesh.py to use the corresponding regenerated database and sphere mesh paths.

Verified locally on synthetic inputs: GPU SIFT extraction, database reading, learned pair matching and Poisson mesh generation. Both sphere trials reported self-intersections. Real Buddha registration, CUDA PatchMatch, hybrid correspondence import and artifact mesh quality remain unverified.


