# Level 4 — local checkpoint

Technical output integrity: PASS
Run: `runs/sift-features-20261218-170559-065929`
Images/NPZ/decodable overlays audited: 96 / 96 / 96
Keypoints: 371946; min/median/max: [2034, 4096.0, 4096]
Boundary risk: 8.182102%
Median grid coverage: 0.948043185
Input SHA-256: `d14ed10555199daf32aea96e2eebf64a804aee3e05cd24506ee34c9a359b2204`
Feature manifest SHA-256: `ca579d365fdcf5bcfc4f421bd42fe2d132f29124e4eefdc5e4b5604c8d4099f5`
Parameters SHA-256: `10e6543f6c4aced713190177992740ff9f6dc68b06185bc48256fc15042a8ad1`
Extractor SHA-256: `495d9ac5e999899c551f4b4ca578d4d2299f3c01a80a404b269f36a645cc09fb`
Mask review: PENDING
Overlay visual approval: NOT VERIFIED
Geometric verification: NOT_RUN

Recorded parameters:
```json
{
  "opencv": "4.11.0",
  "numpy": "1.26.4",
  "parameters": {
    "nfeatures": 0,
    "nOctaveLayers": 3,
    "contrastThreshold": 0.04,
    "edgeThreshold": 10,
    "sigma": 1.6
  },
  "max_features": 4096,
  "weak_threshold": 100,
  "input_manifest_sha256": "d14ed10555199daf32aea96e2eebf64a804aee3e05cd24506ee34c9a359b2204",
  "input_manifest": "runs/pairing-inputs-20261218-161151-801359/input_manifest.csv",
  "script_sha256": "495d9ac5e999899c551f4b4ca578d4d2299f3c01a80a404b269f36a645cc09fb",
  "coordinates": "Working PNG, zero-based x/y",
  "boundary_policy": "Diagnostic only",
  "mask_review": "PENDING"
}
```

This verifies saved extraction integrity, not cross-view matching or 3D quality.
