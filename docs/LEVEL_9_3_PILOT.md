# Level 9.3 — Diagnostic pilot procedure

**Status:** implementation prepared; real Buddha execution pending.
The 16 diagnostic cases are the exact Level 8.2 sample, not a random or
representative estimate of full-dataset performance.

From the project root, run:

```powershell
.\.venv\Scripts\python.exe scripts/run_level9_selector_pilot.py
```

Optional synthetic runner-only smoke test:
```powershell
.\.venv\Scripts\python.exe scripts/run_level9_selector_pilot.py --self-test
```

The runner verifies the exact Level 9.2 design summary and source hashes,
Level 9.1 analysis provenance, consumed Level 8 outputs and manifests,
and the candidate/recovery partition. It processes both branches for
each of the 16 pilot pairs, checks geometry archive counts and working-image
coordinates, recomputes Sampson residuals on the archived unique inliers,
and invokes the unchanged selector twice per pair. It does not refit models.
The results are written to a new timestamped runs/selector-pilot-* directory.

## Outputs

- decisions.json: full per-branch gate results, scores, rejection reasons,
  warnings, strategy and archive paths for all diagnostic pairs.
- decisions.csv: concise decision table.
- layouts/ and layout_manifest.csv: stable SIFT-first, SuperPoint-second
  feature layout for each participating image, based on original archive order.
- sift_baseline/, learned_baseline/: eligible matches in native detector indices.
- hybrid/: selected matches in the unified per-image index layout.
- correspondence_manifest.csv: archive paths, index space, support, provenance.
- source_hashes.json: hashes of all consumed Level 9.1-pinned data files.
- selector_config.json and summary.json: policy snapshot and technical checkpoint.

Every exported correspondence file preserves original row numbers,
native and unified indices, working-image coordinates, common Sampson
residuals, F, and explicit index-space metadata. The active matches
array is native for baselines, unified for hybrid. Reject decisions
have no hybrid archive. All archives are read back and compared.
Source files consumed by the runner are rehashed at the end.

A PASS means the diagnostic processing and consistency checks passed,
not that every pair was accepted or the reconstruction is correct.
SIFT-only and learned-only are gated under the same provisional policy.
No result counts are assumed; SIFT may legitimately be selected zero times.
Mask and match-overlay review remain pending. No camera pose estimation,
COLMAP conversion, cross-detector union/intersection, or full graph assessment
is performed. The layout is not a COLMAP database; working-image coordinate
convention and geometry configuration must be handled in Level 10.

Share the terminal summary and its SHA256 before proceeding to Level 9.4.
Do not update STATUS.md to claim Level 9 completion yet.
