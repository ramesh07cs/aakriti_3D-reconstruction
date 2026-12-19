# Level 17 Handoff - Formal Mesh Quality Assessment

## Objective

Complete the formal evaluation of the reconstructed Buddha mesh.

Do not repeat Levels 0-16.

Do not modify selected meshes during evaluation.

## Primary research mesh

runs/mesh-component-repair-20261219-165606-393971/M6A_edge_repair.ply

SHA256:

f4512aa1a8d743138585371dafff603d90c66f7cde36be600ced3879d1a3ac79

- Vertices: 347979
- Triangles: 694402
- Non-manifold edges: 0
- Non-manifold vertices: 21
- Connected components: 77
- Boundary edges: 1474
- Near-zero-area triangles: 104
- Vertex colors: available

## Secondary demonstration mesh

runs/mesh-component-repair-20261219-165606-393971/M6B_dominant_component.ply

SHA256:

3a3bc69b1e4255fa27c4c6ca4f58eb8fe7ff71d170de8b42cedb8a72d7f2a72e

- Vertices: 344687
- Triangles: 688402
- Connected components: 1
- Non-manifold edges: 0

## Reference point cloud

runs/point-cloud-normals-20261219-143948-701968/full_resolution.ply

SHA256:

27948d0870989aa9fb605b94779bd8df0193d84e63a61d2751724aa5c42ae8e6

- Points: 633059
- Median point spacing: 0.000611412884

## Selection record

runs/mesh-selection-20261219-170653-030185/summary.json

SHA256:

e871f31bbc2f5677d4643c3ece7f9531227eab30d1d31ae569f07e1dd676f0bd

## Independent audit

runs/mesh-audit-20261219-170839-336986/summary.json

SHA256:

4d54dbb389c98afec8fb60d9ebc272b6020c6d4f235caf8a3cfc3ae92e9bf457

## Proposed evaluation sequence

### 17.1 Input verification

Verify pinned meshes, reference cloud, raw depth-9 mesh,
selection record and Level 16 audit.

Resolve raw mesh provenance from the verified depth-9 summary.

### 17.2 Geometric agreement

Independently evaluate raw M0, M6A and M6B.

Use consistent deterministic sampling, thresholds and units.

Measure:

- Cloud-to-mesh distances
- Mesh-to-cloud distances
- Mean, median, RMSE, P95 and P99
- Point coverage
- Estimated unsupported surface
- Bidirectional distance summaries

Clearly distinguish sampled surface distances from exact
point-to-triangle distances.

### 17.3 Topology and mesh quality

Evaluate:

- Duplicate geometry
- Degenerate and near-degenerate faces
- Boundary and non-manifold edges
- Non-manifold vertices
- Connectivity
- Orientability
- Watertightness
- Triangle aspect ratio and shape quality
- Edge length and triangle area distributions
- Self-intersection using a practical bounded-runtime method

If full self-intersection testing cannot be completed,
report NOT_EVALUATED rather than assume the mesh is clean.

### 17.4 Visual and appearance assessment

Use comparable camera viewpoints for raw and optimized meshes.

Evaluate:

- Overall shape
- Surface details
- Residual contamination
- Facial features
- Robe and pedestal details
- Missing underside
- Vertex color appearance

### 17.5 Comparative evaluation

Compare M0, M6A and M6B.

Report original constraint outcomes separately from the
exploratory supported-area retention criterion.

Preserve the distinction between research and demonstration
mesh selection.

### 17.6 Final report and checkpoint

Generate comparison tables, diagnostic plots and final
evaluation summaries.

Update STATUS.md and prepare the defense handoff.

## Evaluation restrictions

- No independent physical ground truth is available.
- No metric scale is established.
- Reference cloud is derived from the same reconstruction.
- Point-cloud agreement is not absolute accuracy.
- Cloud coverage is not physical surface completeness.
- Poisson density is not calibrated probability of correctness.
- Supported-area retention is an estimated proxy.
- Dense and mesh-level baseline superiority is not established.
- Original 90 percent total-area retention constraint failed.
- Do not hide the documented selection exception.
- Do not fabricate missing measurements.
- ML selector training remains postponed.

## Starting point

Begin Level 17.1 input verification.

Prioritize completing the formal evaluation before the
21 December 2026 defense.
