# Aakriti — Pinned Level 2 run

**Local technical checks: PASS. Provisional mask use only; visual approval is not established.**

- Run: `runs/masking-full-u2net-20261218-145549-645721`
- Run status: `generated_pending_review`
- Run JSON SHA-256: `4c0969de62c54f5f1ffce96ad3ea83bf1095bb75c25f309f16b0c12e5cf36c99`
- Catalog: `data/metadata/catalog-20261218-111125-674518/aakriti.sqlite`
- Catalog SHA-256: `bbe8447b96e3ddd30bf3e1b8d674185103e42080a9ec5edf24b92f3e0eb8a955`
- Mask manifest SHA-256: `44b17ff4af43bc80e19c117fd57a09aab4e7b4441835197464eb215800bb5417`
- Summary SHA-256: `96cbfc3e2c216810ccae4d8535a5d52ed472efa25c55b075f411b1292f661496`
- Worker run SHA-256: `e4a2e1437b0d3d6a249082c58e2387d24bdf06443419d90379b3236565a34cc1`
- Images and masks with matching hashes, dimensions and valid binary masks: 96
- Rings: {'bottom': 35, 'mid': 33, 'top': 28}
- Review-flagged images: 46; flags: {'coverage_outside_observed_pilot_range': 3, 'foreground_touches_image_border': 38, 'multiple_components': 12}
- Source visual review status: PENDING
- Model: u2net; threshold: 128
- Rembg: 2.0.77; ONNX Runtime: 1.32.0
- Active providers: ['CPUExecutionProvider']
- Weights SHA-256: {'weights/rembg/u2net.onnx': '8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491'}
- Mean inference seconds/image: 0.93746
- Repeated pilot agreement: 12/12; minimum repeat IoU 1.0

This record pins the supplied run but does not establish mask accuracy, final visual approval or downstream SfM success.
