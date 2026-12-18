# Level 2.7 — Full-dataset provisional mask generation

Visually reviewed U²-Net Rembg masks were promising on all twelve pilot
images, including box-only SAM failures. This is qualitative review of
contact sheets; pixel accuracy and object generalization are unverified.
The box-plus-point SAM experiment was prepared but no output from it was
provided. Do not claim it was evaluated.

Use the already installed separate Rembg environment and the same exact
pilot model, threshold, checkpoint, code and package versions. The full
run independently processes every image, including the twelve pilots.
It records agreement with the earlier masks on repeated inputs.

```powershell
Set-Location "C:\FINAL_YEAR_PROJECT\Aakriti"
$rembgPython = "C:\FINAL_YEAR_PROJECT\Tools\rembg-venv\Scripts\python.exe"
$pilot = Get-ChildItem ".\runs" -Filter "segmentation-rembg-u2net-*" -Directory |
    Sort-Object Name -Descending | Select-Object -First 1
if (-not $pilot) { throw "U2-Net pilot is missing." }
$catalog = ".\data\metadata\catalog-20261218-111125-674518\aakriti.sqlite"
& ".\.venv\Scripts\python.exe" scripts/run_rembg_dataset.py --catalog $catalog --catalog-sha256 "bbe8447b96e3ddd30bf3e1b8d674185103e42080a9ec5edf24b92f3e0eb8a955" --pilot-run $pilot.FullName --worker-python $rembgPython --object Buddha --expected-count 96
```

The runner opens the Level 1 SQLite snapshot read-only, verifies requested
catalog hash and all working image hashes, reuses the isolated inference
worker, and preserves full-size scores and binary masks. Generated masks
remain in the timestamped run pending inspection. Their relative paths
mirror the configured processed image root, including the working
filename plus .png. The original images and catalog are unchanged.

Mask diagnostics use existing connected-component checks and report
degenerate masks, smaller disconnected components, border contact, and
coverage outside the observed pilot range. These are review flags, not
rejection criteria. Near-threshold grayscale score pixels [96,160] are
recorded as a diagnostic, not calibrated uncertainty. Inspect all masks,
especially clipped image boundaries and flagged views.

Foreground-specific sharpness, exposure and contrast reuse Level 1's
existing image_quality.py with binary masks. Sharpness uses interior
foreground only; no artificial RGB background is painted. These metrics
are provisional until masks are approved. Recompute after any correction.

Outputs: input_manifest.csv, worker_request.json, worker_run.json,
worker_results.csv, rembg_requirements_snapshot.txt, scores/, masks/,
overlays/, foreground_quality.jsonl, mask_manifest.csv, review_queue.csv,
review/overview_{ring}.jpg, larger review pages, summary.json and run.json.
No masks are auto-approved or rejected. Next approve/revise individual
masks, integrate the approved manifest with the dataset architecture,
and verify COLMAP feature-mask conventions and SuperPoint filtering.
