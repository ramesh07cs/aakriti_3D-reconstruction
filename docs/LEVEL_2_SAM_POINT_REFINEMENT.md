# Level 2.6A — Automatic positive and negative prompt pilot

Box-only SAM produced several masks that visually retained background or
excluded much of Buddha. This pilot adds positive and negative prompt
hypotheses using existing GrabCut masks as coarse regions, and Lab color
distance from background pixels outside the same manually selected boxes.
The code does not use a fixed Buddha color or object name. It still assumes
that outside-box pixels are background and there is detectable color contrast.

1. Use a 512-pixel work preview to estimate background color novelty.
2. Sample at most 10,000 outside-box pixels with a recorded seed.
3. Use weighted CIE Lab with 0.4 lightness weight and the distance to the
   fifth nearest background color as novelty.
4. Choose one positive point per vertical third using novelty, distance
   from coarse-mask boundary, and mild center preference.
5. Estimate up to four negative points outside the box.
6. Transform all points to the original working grid. Use the existing
   SAM checkpoint and single-output mode, now with the box and points.
7. Save full working-grid binary masks, prompt hypotheses, metrics, and
   paired visual comparisons against box-only SAM.

The original photographs and prior experiments remain unchanged.
The color and location parameters are initial heuristics; no generalization
or pixel-level accuracy claim is justified by this pilot. A point hypothesis
may also be wrong. Point agreement and predicted IoU are diagnostics only.
Inspect green positive and cyan negative dots and the final masks.

From the project root, after extracting the archive:

```powershell
$run = Get-ChildItem ".\runs" -Filter "segmentation-sam-*" -Directory |
    Where-Object { $_.Name -notlike "segmentation-sam-points-*" } |
    Sort-Object Name -Descending |
    Select-Object -First 1
if (-not $run) { throw "Box-only SAM pilot not found." }
& ".\.venv\Scripts\python.exe" scripts/run_sam_refinement.py --sam-run $run.FullName
```

No new dependencies are needed. This uses existing SAM, NumPy, Pillow,
SciPy, and OpenCV. Automatic box proposal for the other 84 images is a
later controlled test. The previous 12 manually generated boxes are used here.
