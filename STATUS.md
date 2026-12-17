---

## Development checkpoint — 17 December 2026

### Project environment

- Project root: C:\Aakriti
- Operating system: Windows 11
- CPU: AMD Ryzen 7 8845HS
- RAM: 16 GB
- GPU: NVIDIA RTX 4050 Laptop
- VRAM: 6141 MiB
- NVIDIA driver: 610.91
- Python: 3.11.7 x64
- Virtual environment: .venv
- Local Git branch: main

### Verified core dependencies

- NumPy 1.26.4
- OpenCV 4.11.0.86
- Pillow 12.2.0
- Matplotlib 3.10.8
- Pandas 2.3.3
- SciPy 1.15.3
- tqdm 4.67.1

### GPU environment

- PyTorch 2.9.1+cu126
- Torchvision 0.24.1+cu126
- CUDA runtime 12.6
- CUDA tensor computation passed

### Reconstruction environment

- Standalone COLMAP 4.2.1
- Installation: C:\Tools\COLMAP
- CUDA-enabled build verified
- GPU SIFT extraction passed
- PyCOLMAP 4.2.1 CPU build
- PyCOLMAP database inspection passed

### Experiment 01 — OpenCV SIFT

Run ID: 20261217_081608_113195

- Synthetic grayscale image
- Resolution: 900 x 600
- Keypoints: 427
- Descriptor shape: (427, 128)
- Descriptor type: float32
- Status: PASS

### Experiment 02 — COLMAP GPU SIFT

Run ID: 20261217_144010_770

- Synthetic grayscale image
- Resolution: 900 x 600
- Camera model: SIMPLE_RADIAL
- Initial parameters: [1080, 450, 300, 0]
- Keypoints: 912
- Descriptor shape: (912, 128)
- Descriptor type: uint8
- Reported elapsed time: 0.036 minutes
- Exit code: 0
- Status: PASS

### Experiment 03 — Database inspection

- PyCOLMAP successfully read the GPU test database.
- Cameras: 1
- Images: 1
- Keypoints: 912
- Descriptors: 912
- Raw matches: 0
- Verified matches: 0
- Status: PASS

### Current limitations

- No original Buddha dataset inventory completed locally.
- No real-image reconstruction verified.
- No hybrid selector implemented.
- No custom correspondence insertion verified.
- No sparse reconstruction verified locally.
- No dense PatchMatch execution verified.
- No mesh generated or evaluated.
- GitHub push confirmation pending.

### Next tasks

1. Verify Git checkpoint.
2. Install and test Open3D and Trimesh.
3. Configure SuperPoint and LightGlue.
4. Record reproducible environment versions.
5. Inventory the original Buddha photographs.
6. Implement preprocessing and background masking.
7. Establish a complete SIFT reconstruction baseline.
8. Implement and evaluate the hybrid pipeline.

### Immediate objective

Complete a real Buddha reconstruction through diagram
Stage 8, including mesh generation and quality assessment.

Exact defense date and time remain unconfirmed.