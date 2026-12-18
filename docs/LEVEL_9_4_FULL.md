# Level 9.4 — Full branch selection and graph assessment

**Status:** source implementation prepared; real full execution pending.

The pinned 9.3 pilot passed with 16 pairs, 32 branch records, 27 layouts
and 15 exported correspondence archives. Decisions were SIFT 3, LEARNED 3
and REJECT 10. The approved pilot summary is:
`runs/selector-pilot-20261218-205231-140668/summary.json`
(SHA256 0ce08ee1a3085b7ab8b2ecfd2f06b85e916ca577d596d91981fda058f581f46c).

This stage applies the unchanged 9.2 policy to all 934 candidates. The
3,626 recovery pairs remain untouched. The existing Level 9.3 runner
and Level 9.1 analysis script supply already-tested helpers; do not replace them.

## Execution

From the project root:

```powershell
.\.venv\Scripts\python.exe scripts/run_level9_selector_full.py
```

Optional synthetic graph checks:
```powershell
.\.venv\Scripts\python.exe scripts/run_level9_selector_full.py --self-test
```

The full runner verifies the approved 9.3 summary and every listed pilot
output, then checks all 96 stable feature layouts, both branches of all
934 candidate pairs, source hashes, archive lineage, native and unified
indices, verified inliers, selected model and residual consistency.
It compares all 16 pilot decisions, 27 layouts and 15 correspondence
archives against full outputs. Earlier stages are read only; no matching,
model refitting or threshold tuning takes place.

## Output run

A new timestamped `runs/selector-full-*` directory contains:

- decisions.json and decisions.csv: all 934 decisions and branch results.
- layouts/ and layout_manifest.csv: 96 fixed per-image layouts.
- sift_baseline/, learned_baseline/, hybrid/: separate correspondence archives.
- correspondence_manifest.csv: index spaces, counts and source provenance.
- graph_metrics.json and graph_metrics.csv: candidate and three accepted
  image graphs, edge counts, components, isolated image IDs, degree,
  ring-pair counts, cross-ring edges, bridges and articulation points.
- eligibility_overlap.json: both, one or neither branch eligible;
  extra hybrid edges relative to each baseline.
- support_statistics.json: total, median, p90 and range of unique
  geometric inliers across each group's accepted pairs.
- ring_strategy_counts.json: strategy counts by ring-pair type.
- source_hashes.json, selector_config.json and summary.json.

Every baseline archive's active matches array uses native detector indices.
Every hybrid archive's active matches array uses the stable unified image
layout (SIFT indices first; SuperPoint indices offset by SIFT count).
Original native and unified indices and coordinates remain traceable.
No union/intersection of detector correspondences is performed.

## Interpretation

The hybrid graph must equal the union of the two eligible image-pair graphs.
That is a graph identity, not correspondence-level fusion. If all 96 images
are connected, camera registration and feature-track connectivity still
require verification during SfM. A disconnected graph is a diagnostic result,
not an execution error: review isolated images and recovery candidates before
camera registration. Do not tune thresholds merely to force connectivity.

PASS denotes a successful export and technical audit, not reconstruction
accuracy. The full independent checkpoint is Level 9.5. Return the terminal
summary and SHA256 before updating STATUS.md or proceeding to COLMAP.
