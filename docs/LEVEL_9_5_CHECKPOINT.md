# Level 9.5 — Independent checkpoint

Full selector run:
`runs/selector-full-20261218-210013-306417`
Pinned summary SHA256:
`2a0831e6bf4e547d16f36e330f1876d95d77a3c6661e59e7c67dc84df79069b9`

Execution:
```powershell
.\.venv\Scripts\python.exe scripts/verify_level9_checkpoint.py
```

Optional independent synthetic policy and graph checks:
```powershell
.\.venv\Scripts\python.exe scripts/verify_level9_checkpoint.py --self-test
```

The audit does not import the production selector, 9.3/9.4 runner or
9.1 graph algorithm. It independently checks the provisional gate rules,
scores, tie-breaking, decisions, source/output hashes and baseline/hybrid
archive index spaces. It reconstructs all stable layouts directly from
original feature archives, compares all exported correspondence arrays
against original verified geometry and independently recomputes the graph
using BFS and explicit edge/node deletion. It does not fit a model or
recalculate all Level 8 spatial features; those were already independently
audited at Level 8.4 and are pinned inputs here.

## Expected audited results (from completed Level 9.4)

- 96 images; 934 candidates; 3626 preserved recovery pairs.
- 1868 branch records, matching archives and geometry archives.
- 192 original feature archives; 96 layout archives.
- 934 decisions: SIFT 29, LEARNED 750, REJECT 155.
- 1726 correspondence exports: 168 classical baseline, 779 learned
  baseline and 779 hybrid.
- Unique inlier totals: 14493, 498659, 454013 respectively.
- Hybrid graph: 779 edges, one connected component containing all 96
  images, 502 cross-ring edges, no isolated images, bridges or
  articulation points.
- All 16 pilot decisions, 27 pilot layouts and 15 pilot exported
  correspondence archives match the full run.

No expected value is treated as a substitute for independent recomputation.

## Outputs

A new timestamped `runs/selector-audit-*` contains a summary and independent
graph diagnostics, with hashes. Original inputs and previous outputs are
read-only. The implementation does not create a COLMAP database.

## Interpretation and handoff

A successful audit establishes technical correctness for the current
provisional three-strategy branch selector, not reconstruction accuracy
or superiority over the learned-only baseline. All SIFT-eligible edges
were also learned-eligible. The hybrid graph therefore equals the
learned-only graph, although correspondences differ for 29 pairs. Hybrid
inlier support is lower than learned-only support on this dataset.
Cross-detector fusion and learned-selector training remain deferred.
Masks and match-overlay visual review remain pending.

After the audit succeeds, finalize LEVEL_9.md, LEVEL_9_RUN.md, STATUS.md
and the Level 10 handoff with the actual audit summary hash. Do not mark
camera registration or reconstruction as complete. Level 10 must handle
the separate detector index spaces, working-image coordinate convention
and valid COLMAP two-view geometry import, with separate databases
for each pipeline.
