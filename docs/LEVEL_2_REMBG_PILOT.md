# Level 2.6B — Rembg automatic learned masking pilot

Use the same twelve images as the corrected GrabCut and box-only SAM runs.
Rembg is a wrapper around pretrained segmentation networks. U²-Net is the
initial model. The Rembg 2.0.77 release supports Python 3.11 and provides
CPU ONNX Runtime inference. We use a separate environment outside the
Aakriti repository to avoid modifying the reconstruction dependency lock.

Run from the project root, after extracting this source archive.

```powershell
$rembgEnv = "C:\FINAL_YEAR_PROJECT\Tools\rembg-venv"
if (-not (Test-Path "$rembgEnv\Scripts\python.exe")) {
    & ".\.venv\Scripts\python.exe" -m venv $rembgEnv
    if ($LASTEXITCODE -ne 0) { throw "Cannot create Rembg environment." }
}
$rembgPython = Join-Path $rembgEnv "Scripts\python.exe"
& $rembgPython -m pip install "rembg[cpu]==2.0.77"
if ($LASTEXITCODE -ne 0) { throw "Rembg installation failed." }
& $rembgPython -m pip check
if ($LASTEXITCODE -ne 0) { throw "Rembg dependency check failed." }
& $rembgPython -c "from importlib.metadata import version; import onnxruntime; print('Rembg',version('rembg')); print(onnxruntime.get_available_providers())"

$sam = Get-ChildItem ".\runs" -Filter "segmentation-sam-*" -Directory |
    Where-Object { $_.Name -notlike "segmentation-sam-points-*" } |
    Sort-Object Name -Descending | Select-Object -First 1
if (-not $sam) { throw "Box-only SAM run not found." }
& ".\.venv\Scripts\python.exe" scripts/run_rembg_pilot.py --sam-run $sam.FullName --worker-python $rembgPython --model u2net
```

The main runner uses the existing Aakriti environment and starts a
subprocess using the isolated Rembg interpreter. The first run downloads
pretrained ONNX weights into the ignored weights/rembg folder and records
local checkpoint hashes and the isolated package snapshot. The worker
asks for masks only, preserves the full working image grid, saves original
grayscale model output scores and 0/255 masks at threshold 128, and
records CPU inference time. No alpha matting, background replacement,
erosion, or hole filling is applied.

The main runner checks input identities, output mask hashes and dimensions,
and reuses existing Aakriti visual review functions. Compare all three
methods using the three ring-wise visual review sheets. Agreement between
masks is not ground truth accuracy. Neither background removal nor
generalization is established until visual and downstream evaluations.

The model and threshold are experiment parameters. Optionally repeat in
a new run with --model birefnet-general-lite if U2-Net lacks boundary
quality or excludes parts of the target. It uses a different ONNX model.

References: https://pypi.org/project/rembg/2.0.77/ ;
https://github.com/danielgatis/rembg ;
Qin et al. (2020), U²-Net, Pattern Recognition, 106, 107404.
