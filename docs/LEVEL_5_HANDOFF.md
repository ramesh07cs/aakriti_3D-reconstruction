# Level 5 handoff — SuperPoint feature detection and description

## Starting point

Levels 0–3 completed technically; mask review remains provisional.
Level 4 extraction reported PASS: 96/96 views, 371946 SIFT keypoints,
median coverage 94.8043%, boundary risk 8.18%. Read LEVEL_4.md and the
locally generated LEVEL_4_RUN.md before starting. A missing local checkpoint
means Level 4 output integrity has not yet been independently confirmed.

Defense: 21 December 2026 (Nepal time; exact time unknown). Prioritize one
working Buddha reconstruction; avoid retraining or dependency changes.

## Level 5 objective

Extract pretrained SuperPoint features independently using the existing
PyTorch CUDA environment and existing LightGlue repository/weights.
Do not match images in this level. SuperPoint uses 256-dimensional local
descriptors, unlike 128-dimensional SIFT descriptors.

## Required implementation and validation

- Pin the same Level 3 input manifest and verify every working image/mask hash.
  96 views (35 bottom, 33 mid, 28 top), 46 mask review flags, zero exclusions.
- Keep the same image decoding, orientation and zero-based working coordinates.
  If the network resizes internally, explicitly validate coordinate remapping.
- Use the real image content; enforce foreground centres after mapping back.
  Do not assume SIFT's descriptor-support heuristic is valid for SuperPoint.
  Record method-specific boundary diagnostics and their limitations.
- Preserve keypoint/descriptor/score alignment and descriptor orientation.
  Validate actual learned output tensor shapes before saving.
- Record the model weights identifier/hash, extraction settings, software
  versions, device, runtime, feature cap and per-image diagnostics.
- First run a small representative GPU pilot and verify finite values,
  coordinates, descriptor shapes, saved output reload and GPU memory;
  then process all images sequentially or in small batches on RTX 4050.
- Use a separate timestamped output directory; never modify SIFT outputs.
  Save NPZ arrays, manifests, parameters, summary and visual overlays.
- Compare feature counts, coverage and runtime descriptively; equalize feature
  budgets where feasible and document any differences. Extraction counts alone
  are not matching quality.
- No new environment setup: CUDA PyTorch 2.9.1+cu126 and LightGlue revision
  5a650c444718caffc2669dc0094cde908f42dd73 were already verified synthetically.
  Check the actual installed API before implementation.

## Downstream

Level 6: independently match SIFT and SuperPoint/LightGlue on the same
934 candidate pairs. Retain 3626 recovery pairs.
Level 7: independent geometric verification and connectivity assessment.
Later: pair quality, rule-based hybrid selector, COLMAP integration, SfM,
dense reconstruction, mesh and quality checks.
No real artifact geometry or hybrid superiority claims yet.
