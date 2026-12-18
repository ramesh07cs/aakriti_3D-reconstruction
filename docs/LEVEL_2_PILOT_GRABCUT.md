# Level 2.5a — box-prompted GrabCut pilot

The previous 12-image pilot manifest is the input. Run locally on Windows
with the verified Python environment. No new package is required. This
experiment does not modify working photographs, the Level 1 catalog,
config.json, or earlier runs.

## Files

- `src/aakriti/segmentation_grabcut.py`: reusable selection, segmentation,
  mask diagnostics and overlays.
- `scripts/run_grabcut_pilot.py`: executable, manifest validation, prompts,
  run provenance, masks, results and three review sheets.

## Usage

From the project root:

```powershell
& ".\.venv\Scripts\python.exe" scripts/run_grabcut_pilot.py --self-test
$pilot = Get-ChildItem -Path ".\runs" -Filter "segmentation-pilot-*" -Directory |
    Sort-Object Name -Descending |
    Select-Object -First 1
if (-not $pilot) { throw "Pilot manifest folder not found." }
$manifest = Join-Path $pilot.FullName "pilot_manifest.csv"
& ".\.venv\Scripts\python.exe" scripts/run_grabcut_pilot.py --pilot $manifest
```

For every image, drag a bounding rectangle around the whole object including
its head ornament and entire visible pedestal. Include modest background
margin on all sides where possible. When the statue touches the photograph
edge, extend the box to that edge. Leave some actual background outside
the box. Enter or Space confirms; C cancels. No aggressive erosion,
largest-component filtering or hole filling is applied. A box only defines
an initial foreground hypothesis and the outside region is fixed background.

Defaults (3 iterations, seed 42, preview long edge 760) can be set using
the CLI or optional `segmentation.grabcut` config keys. The effective
parameters are recorded with input and implementation hashes.

Each run saves prompts in original image coordinates, binary masks with
the exact working grid, red-background overlays, results CSV and JSON
metadata, and separate ring-wise visual review sheets. Foreground coverage,
connected component count and image border contact are diagnostic only.
Manual assessment remains pending until the masks have actually been reviewed.

To replay recorded boxes in a fresh timestamped run, pass
`--prompts <prior-run>/prompts.json` alongside `--pilot`. Existing prompts
are reused only after their image hash and dimensions agree. Missing prompts
are requested interactively. All prior outputs remain intact.

Mask root mirrors the processed root, appending .png to the original working
PNG filename. COLMAP compatibility and learned keypoint filtering will be
verified later before production integration. Pilot masks are not approved
production masks.

## References

- Rother, Kolmogorov, Blake (2004). GrabCut. DOI: 10.1145/1015706.1015720.
- OpenCV GrabCut tutorial: https://docs.opencv.org/4.11.0/d8/d83/tutorial_py_grabcut.html
- OpenCV ROI selection: https://docs.opencv.org/4.11.0/d7/dfc/group__highgui.html

## Verification status

Source syntax and archive contents can be checked before delivery. The
cloud authoring environment lacks OpenCV. The synthetic self-test and
interactive real-image pilot must be run on the student's laptop.
