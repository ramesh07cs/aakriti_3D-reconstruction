# Level 16 - Verified Experimental Results

Date: 19 December 2026
Object: Buddha-S01
Branch: hybrid

## Input verification

- Primary cloud: 633059 points
- Fallback cloud: 381259 points
- Input provenance: PASS
- Geometry verification: PASS
- Input preservation: PASS
- Initial available RAM: 3.41 GiB
- RAM increased before Poisson reconstruction.

## Poisson resolution comparison

| Metric | Depth 8 | Depth 9 |
|---|---:|---:|
| Vertices | 85604 | 351691 |
| Triangles | 171099 | 703162 |
| Poisson runtime (seconds) | 2.258 | 7.664 |
| Cloud-to-mesh RMSE | 0.001060197 | 0.000857319 |
| Mesh-to-cloud RMSE | 0.014397341 | 0.013818133 |
| Non-manifold edges | 5 | 31 |
| Connected components | 11 | 69 |
| Boundary edges | 79 | 78 |

Depth 9 was selected for optimization.

The optimized depth-9 diagnostic run completed in 14.160 seconds
with self-intersection testing deferred.

Its runtime is not directly comparable to the full diagnostic
scope of the earlier implementation.

## Optimization comparison

| Candidate | Vertices | Triangles | Area retention % | Cloud RMSE change % | Mesh RMSE | Unsupported % | Original constraints |
|---|---:|---:|---:|---:|---:|---:|---|
| M0 | 351691 | 703162 | 100.000 | 0.000 | 0.013818133 | 11.892 | PASS |
| M1 | 348172 | 695282 | 87.868 | 0.094 | 0.000876574 | 0.201 | FAIL |
| M2 | 344656 | 687523 | 86.565 | 21.044 | 0.000777264 | 0.020 | FAIL |
| M3 | 334099 | 664228 | 83.590 | 57.450 | 0.000705988 | 0.003 | FAIL |
| M4 | 347981 | 694456 | 87.660 | 0.000 | 0.000824482 | 0.011 | FAIL |

M4 provides the preferred preservation-support trade-off.

M5 cleanup:

- Duplicate vertices merged: 2
- Color conflicts: 2
- Zero-area faces removed: 4
- Duplicate faces removed: 12
- Remaining vertices: 347979
- Remaining triangles: 694440
- Non-manifold edges: 25

## Final candidate comparison

| Metric | M0 raw | M6A | M6B |
|---|---:|---:|---:|
| Vertices | 351691 | 347979 | 344687 |
| Triangles | 703162 | 694402 | 688402 |
| Surface area | 0.593586666 | 0.520316500 | 0.515470017 |
| Duplicate vertices | 2 | 0 | 0 |
| Duplicate triangles | 12 | 0 | 0 |
| Zero-area triangles | 4 | 0 | 0 |
| Near-zero-area triangles | 110 | 104 | 102 |
| Boundary edges | 78 | 1474 | 1140 |
| Non-manifold edges | 31 | 0 | 0 |
| Connected components | 69 | 77 | 1 |
| Cloud-to-mesh RMSE | 0.000857319 | 0.000857320 | 0.001358761 |
| Mesh-to-cloud RMSE | 0.013818133 | 0.000821197 | 0.000808265 |
| Cloud coverage % | 98.321168 | 98.321168 | 97.936527 |
| Estimated unsupported surface % | 11.892 | 0.018 | 0.017 |

## Primary research mesh

M6A_edge_repair

- Non-manifold vertices: 21
- Vertex manifold: false
- Orientable: false
- Watertight: false
- Self-intersection: NOT_EVALUATED
- Estimated supported-area retention: 99.469501 percent
- Original total-area constraint: FAIL
- Selection exception: DOCUMENTED

Relative to the raw depth-9 mesh:

- Mesh-to-cloud RMSE reduction: approximately 94.06 percent.
- Estimated unsupported fraction reduction: approximately 99.85 percent.
- Non-manifold edge reduction: 100 percent.
- Cloud coverage: practically unchanged.
- Cloud-to-mesh RMSE: practically unchanged.

These are internal reconstruction agreement measurements,
not independent physical accuracy measurements.

## Secondary demonstration mesh

M6B_dominant_component

Dominant-component filtering produces a cleaner visual model,
but increases cloud-to-mesh RMSE by 58.49 percent relative to M5.

Cloud-to-mesh P95 increases by 5.0107 percent relative to M5.

This candidate is retained for visual demonstration and
comparative analysis, not selected as the primary research mesh.

## Visual observations

- Recognizable statue shape and proportions.
- Robe folds, pedestal ornaments and major hand structures visible.
- Facial features remain rough.
- M6A retains detached fragments near the ears and base.
- M6B has a cleaner silhouette.
- Residual contamination remains near the pedestal.
- Underside geometry remains incomplete.
- Both candidates contain valid vertex colors.
- RGB minimum: 0.0392156862745098
- RGB maximum: 1.0

Visual assessment: CONDITIONAL_PASS

## Pinned experiment summaries

Each run contains summary.json.

| Run | Summary SHA256 |
|---|---|
| mesh-inputs-20261219-155104-084769 | 6a947042619b13f6e2dfc96892167cacbfe5ba935b70a4021124bf486486198c |
| mesh-poisson-pilot-20261219-155905-799081 | d233c43a1fb6be49dc3ebb17561a33b2eb6141c5ffa07506d53d39bcadd92617 |
| mesh-diagnostics-20261219-160141-199541 | eb76954948489d9b4497b8c806295125ff5de2ee0f65973443fec4200082476d |
| mesh-poisson-depth9-20261219-161137-938825 | 49994efa26914b70dca1c0586bbce40fda4035353d3c310d254691e8330d4785 |
| mesh-depth9-diagnostics-fast-20261219-163400-837843 | cfe50f74128af8f5a545dc21ec04e1790680ba541a6bdd353ea196e5fc566266 |
| mesh-optimization-20261219-164231-398766 | bf03571473d7e6a70908cda0f54514ec34ff2320614a0e67d4c864ee9e20f9af |
| mesh-topology-repair-20261219-165345-601015 | 036c89c9a9e40de4b26f6968899378997640ff0ff45015d0d9ed517107d0291c |
| mesh-component-repair-20261219-165606-393971 | 7fc5c593da90f00578fb7d32f8a13d89cb1132a16f16a310b09946263bf731eb |
| mesh-selection-20261219-170653-030185 | e871f31bbc2f5677d4643c3ece7f9531227eab30d1d31ae569f07e1dd676f0bd |

## Independent audit

Run:

runs/mesh-audit-20261219-170839-336986

Summary SHA256:

4d54dbb389c98afec8fb60d9ebc272b6020c6d4f235caf8a3cfc3ae92e9bf457

- Experiment summaries verified: 9
- Pinned files verified: 14
- Selected meshes audited: 2
- Geometry integrity: PASS
- Vertex colors: PASS
- Input preservation: PASS
- Runtime: 11.754 seconds

Audit scope covers pinned summaries and selected mesh integrity.
It does not independently reproduce all distance measurements
or audit every intermediate artifact.

Final technical status: PASS
Visual status: CONDITIONAL_PASS
Original area constraint: FAIL
Selection exception: DOCUMENTED
