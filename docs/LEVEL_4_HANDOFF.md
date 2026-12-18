# Level 4 Handoff

## Completed

Levels 0, 1, 2 and 3.

Level 3 technical verification passed:
96 images, 934 candidates, 3626 recovery pairs.
All images connected; zero isolated nodes,
bridges or articulation points.

Read docs/LEVEL_3.md and STATUS.md first.

## Next objective

Implement masked SIFT feature detection and description
for all 96 Buddha working PNG images.

## Requirements

1. Use the exact pinned image and mask manifest.
2. Verify image and mask coordinate consistency.
3. Extract SIFT features independently per image.
4. Preserve full-resolution working-image coordinates.
5. Ensure retained keypoint centres lie in the foreground.
6. Assess possible background contamination around mask boundaries.
7. Save keypoints, 128-dimensional descriptors,
   extraction parameters and image-level statistics.
8. Generate representative keypoint overlays.
9. Record runtime, failed images and feature coverage.
10. Keep weak-feature images for documented recovery.

Use the same working-image coordinate system and
foreground masks in the later SuperPoint branch.

Matching belongs to Level 6.
Geometric verification belongs to Level 7.

## Constraints

- OpenCV 4.11.0.86 is already installed.
- No environment rebuild or unnecessary dependency changes.
- 46 mask review flags remain unresolved.
- No real-object reconstruction has been verified.
- Preserve original photographs and previous runs.

Defense: 21 December 2026.
Prioritize one successful Buddha reconstruction.
