# Level 5 - Local checkpoint

Technical output integrity: PASS

```json
{
  "technical_integrity": "PASS",
  "run": "runs/superpoint-features-20261218-173738-896445",
  "images_audited": 96,
  "feature_archives_audited": 96,
  "decodable_overlays": 96,
  "sift_archives_rechecked": 96,
  "sift_total": 371946,
  "superpoint_total": 339043,
  "superpoint_min": 2338,
  "superpoint_median": 3567.5,
  "superpoint_max": 4096,
  "median_grid_coverage": 1.0,
  "boundary_risk_percent": 16.334801190409475,
  "pilot_exact_array_matches": 3,
  "pilot_exact_images": [
    "BOTTOM-018",
    "MID-017",
    "TOP-015"
  ],
  "pilot_array_differences": [],
  "input_manifest_sha256": "d14ed10555199daf32aea96e2eebf64a804aee3e05cd24506ee34c9a359b2204",
  "feature_manifest_sha256": "6b16a04324d67989adda75c18008157daac0167125b0da0f64e73d056a6db037",
  "parameters_sha256": "5ab9e99e18a1073047190c9cc2feee04f8417579381d8eec1af14e29db1d0533",
  "extractor_sha256": "ba8959dc552ca03222d57117e8225ce11fc8b71ace972bc2a86785cceccc9787",
  "mask_review": "PENDING",
  "overlay_visual_review": "PENDING",
  "geometric_verification": "NOT_RUN"
}
```

This audit verifies saved feature integrity.
It does not establish matching or 3D accuracy.
Pilot numerical differences, if any, are recorded
separately from saved-output integrity.
Mask and overlay visual approval remain pending.
