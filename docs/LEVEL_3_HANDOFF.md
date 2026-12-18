# Aakriti — Level 3 handoff | 18 December 2026

Start Level 3: Candidate Image-Pair Generation. Defense is on 21 December 2026 (Nepal time; exact hour unconfirmed). Prioritize one successful Buddha mesh and quality assessment through diagram Stage 8. Conserve usage: one manageable step per reply; execute expensive work locally; request compact actual output; do not reread unchanged sources unnecessarily.

## Verified context

- Windows 11, Ryzen 7 8845HS, 16 GB RAM, RTX 4050 Laptop 6 GB VRAM; project C:\FINAL_YEAR_PROJECT\Aakriti, Python 3.11 .venv, standalone CUDA COLMAP 4.2.1 and PyCOLMAP 4.2.1 CPU build.
- Level 0 environment checks passed. Level 1 catalog/preprocessing passed: Buddha-S01, 96 original JPEGs and 96 working PNGs, bottom 35 / mid 33 / top 28, max side 2048 pixels, 4,560 all-image dHash pair records. No automatic exclusions. Catalog: data/metadata/catalog-20261218-111125-674518/aakriti.sqlite; SHA-256 bbe8447b96e3ddd30bf3e1b8d674185103e42080a9ec5edf24b92f3e0eb8a955.
- Level 2 generated 96 U²-Net/Rembg binary masks, 0 degenerate, 46 review-flagged, 96 foreground quality records, 12/12 repeats identical, minimum repeat IoU 1.0; mean inference 0.93746 s/image. No accuracy claim. Rembg explicitly uses CPUExecutionProvider in an isolated environment. Do not change that environment now.
- Full-run source summary reports visual review PENDING. Overview review is promising; retain all 96 views provisionally for first reconstruction, carry flags forward. Final individual mask approval is not established. Check docs/LEVEL_2_RUN.md for actual pinned run, digest and provider once the local checkpoint succeeds.
- Images were captured by rotating statue against stationary backdrop. Camera metadata unavailable; possible cropping. Capture steps and starting views vary. Do not assign angles from filenames.

## Read first

Latest STATUS.md, docs/LEVEL_2.md, docs/LEVEL_2_RUN.md (if generated), docs/LEVEL_3_HANDOFF.md, latest source ZIP (actual Git snapshot), project specification Module 3, mid-term report section 4.4.4 as needed. Prioritize actual current code and logs over historical reports. Do not repeat Levels 0–2. If run-specific data are missing, request a read-only check, not a rerun.

## Level 3 implementation target

1. Load the pinned Level 1 catalog and exact Level 2 mask manifest, validate IDs and run linkage. Ensure same eligible 96 views and same input mask version in both branches.
2. Generate deterministic within-ring neighbours and short-range sequence pairs; propose boundary/loop-closure pairs without assuming exact angles.
3. Select cross-ring pairs using evidence of foreground similarity; whole-image dHash can be used only as a weak auxiliary signal because of static backdrop. Do not assume rings begin at the same angle. Keep broader fallback options, especially if cross-ring registration fails.
4. Store canonical unordered image-ID pair records, preview IDs, ring IDs, strategy/reasons, rank or estimated overlap category, and reproducibility metadata. Expected overlap is a hypothesis, not verified geometry.
5. Validate no self/duplicate pairs, no cross-object pairs, graph coverage/connectivity and ring-link counts. Compare count against 4,560 exhaustive pairs. Save in a timestamped run; retain numerical features for later modules.
6. Use the same candidate pair manifest in classical SIFT and SuperPoint–LightGlue experiments; when testing recovery expand both consistently or document the difference.
7. Complete Level 3 docs/STATUS/Git checkpoint and a concise handoff before Level 4. Keep actual geometry/metric results separate from hypotheses.

No real-object sparse, dense or mesh reconstruction has yet been verified. Defer lightweight classifier training until sufficient labelled data. Keep baseline and hybrid experiments separate. Start with the next actionable implementation step, not an overview of previously completed setup.
