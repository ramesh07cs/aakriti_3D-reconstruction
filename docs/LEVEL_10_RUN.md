# Level 10 - Execution Record

Date: 18 December 2026
Object: Buddha-S01

## Pinned runs

### Input verification

runs/colmap-inputs-20261218-215119-108922

Summary SHA256:
407ec02ec91e88c041156a53b42a09de8d12ee7f9273b381858cc8cb748172c2

### Database pilot

runs/colmap-db-pilot-20261218-220406-263859

Summary SHA256:
748ec1976935560d83853e9971b86e9c5ea0c8734078ecc431b5f7863892f025

### Full database integration

runs/colmap-db-full-20261218-220816-896611

### Independent checkpoint

runs/colmap-db-audit-20261218-221637-654399

Summary SHA256:
a883538e4a2819e3cd12605efe7a1ee062b794790f58e70a7231e65e4487fb42

## Independent audit results

- Pinned summaries and writer source: PASS.
- Original images and masks: 96 each.
- Original feature archives: 192.
- Unified feature layouts: 96.
- Recovery partition: PASS.
- Database integrity: PASS for all three branches.
- Fundamental matrices: PASS.
- Correspondence indices: PASS.
- Graph topology: PASS.
- Pilot subset consistency: PASS.

## Aggregate database records

- Image records: 288.
- Keypoints: 1421978.
- Verified pair records: 1726.
- Verified inliers: 967165.

These totals aggregate three separate databases.
They do not represent additional unique photographs
or globally unique feature observations.

## Final status

LEVEL 10.5 INDEPENDENT CHECKPOINT: PASS

No database writes or SfM were performed during
the independent audit.

Results are based on reported local execution.
