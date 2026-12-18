# Level 12 - Handoff

## Objective

Quantitatively assess sparse reconstruction quality
before coordinate normalization and dense reconstruction.

## Inputs

Use the pinned Level 11 reconstruction models and
independent audit recorded in docs/LEVEL_11_RUN.md.

## Proposed implementation

12.1 - Verify model provenance and input integrity.
12.2 - Extract camera, image, point and track statistics.
12.3 - Analyze reprojection error distributions.
12.4 - Analyze camera intrinsics and pose consistency.
12.5 - Analyze sparse point distribution and outliers.
12.6 - Compare branches and assess dense readiness.
12.7 - Independent checkpoint and documentation.

## Expected outputs

- Per-image registration and observation statistics.
- Per-camera intrinsic and pose statistics.
- Per-point reprojection errors and track lengths.
- Distribution summaries and diagnostic plots.
- Comparative reconstruction quality report.
- Dense reconstruction readiness assessment.

## Rules

- Do not rerun SfM unnecessarily.
- Do not modify original sparse models.
- Preserve all experimental branches.
- Do not infer metric accuracy without ground truth.
- Do not treat point count as geometric completeness.
- Prioritize hybrid for the first dense reconstruction.
- Preserve learned as the strongest comparison baseline.
- Record SIFT as an incomplete reconstruction.

## Future research

After completing Levels 0-17:

- Freeze the initial end-to-end implementation.
- Evaluate remaining captured artifacts.
- Evaluate suitable public multi-view datasets.
- Perform parameter sensitivity analysis.
- Conduct selector and mesh optimization ablations.
- Separate validation objects from final test objects.
- Train an ML selector only when sufficient reliable
  labelled data becomes available.

## Next

Level 13 - Coordinate alignment and normalization.
