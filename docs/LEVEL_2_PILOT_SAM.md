# Level 2.5B — SAM ViT-B pilot

Compare SAM with the corrected GrabCut experiment, preserving its exact inputs.
Run from the existing Aakriti Windows project. Extract this ZIP into the root
without replacing old files. Use the verified virtual environment.

## Install only Segment Anything

```powershell
$python = ".\.venv\Scripts\python.exe"
$repo = "https://github.com/facebookresearch/segment-anything.git"
$head = & git ls-remote $repo HEAD
if ($LASTEXITCODE -ne 0) { throw "Cannot resolve official SAM revision." }
$commit = ($head -split "\s+")[0]
if ($commit -notmatch "^[0-9a-f]{40}$") { throw "Invalid SAM revision." }
$before = & $python -m pip freeze
& $python -m pip install --no-deps "git+${repo}@${commit}"
if ($LASTEXITCODE -ne 0) { throw "SAM installation failed." }
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw "Dependency check failed." }
Compare-Object $before (& $python -m pip freeze)
& $python -c "import torch, torchvision; from segment_anything import SamPredictor; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

The package source and resolved git commit are retained in pip's
direct_url.json and are recorded in run.json. Do not upgrade torch,
torchvision or existing packages. Update the dependency lock only after a
successful pilot and review.

## Checkpoint and execution

```powershell
New-Item -ItemType Directory -Path ".\weights" -Force | Out-Null
$checkpoint = ".\weights\sam_vit_b_01ec64.pth"
if (-not (Test-Path -LiteralPath $checkpoint)) {
    curl.exe --fail --location --retry 2 --output "$checkpoint.part" "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
    if ($LASTEXITCODE -ne 0) { throw "SAM checkpoint download failed." }
    Move-Item -LiteralPath "$checkpoint.part" -Destination $checkpoint -ErrorAction Stop
}
Get-FileHash -LiteralPath $checkpoint -Algorithm SHA256

$grabcut = Get-ChildItem ".\runs" -Filter "segmentation-grabcut-*" -Directory |
    Sort-Object Name -Descending | Select-Object -First 1
if (-not $grabcut) { throw "GrabCut pilot not found." }
& $python scripts/run_sam_pilot.py --grabcut-run $grabcut.FullName
```

Select the corrected GrabCut run explicitly if it is not the newest.
The runner verifies all twelve working image hashes, prompt identities,
mask hashes, sizes, and recorded bounding boxes. It saves binary masks
at the working-image grid, three comparison sheets, results.csv and run.json.
The default single mask uses the stored box only (no manual interaction),
with source box bounds converted to included pixel coordinates. The optional
`--multimask` requests multiple SAM candidates and selects the highest
model-predicted quality. It is a separate experiment. An explicit
`--device cpu` is a fallback if GPU inference fails.

The measured SAM time includes image encoding and mask prediction
plus GPU synchronization, excluding checkpoint/model load and output I/O.
GrabCut timing comes from its original recorded algorithm execution.
Peak PyTorch allocated/reserved memory measures PyTorch's allocator, not
the entire GPU process or video memory use. Inter-method mask IoU measures
agreement only; the SAM predicted IoU is a model estimate. Neither is
ground-truth segmentation accuracy. All masks require visual review.

References: Kirillov et al. (2023), Segment Anything, arXiv:2304.02643;
official implementation https://github.com/facebookresearch/segment-anything.
