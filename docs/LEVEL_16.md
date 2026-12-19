# Level 16 - Mesh Generation and Quality-Constrained Optimization

## Objective

Convert the processed hybrid dense point cloud into a colored
triangle mesh while preserving observed geometry and reducing
unsupported reconstructed surfaces.

## Input

- Object: Buddha-S01
- Branch: hybrid
- Full-resolution points: 633059
- Fallback voxel points: 381259
- Median reference point spacing: 0.000611412884
- Coordinate system: normalized, non-metric
- Software: Open3D 0.19.0

## Methodology

### 16.1 Input verification

Verify point-cloud provenance, hashes, coordinates, colors,
normal lengths, nearest-neighbor spacing and computing resources.

### 16.2 Poisson surface reconstruction

Poisson reconstruction estimates an implicit indicator function
from oriented point samples.

Conceptually, the optimization minimizes the difference between
the gradient of the indicator function and the vector field
constructed from oriented normals.

The corresponding Poisson equation is:

    Laplacian(chi) = divergence(V)

An isosurface is extracted from the resulting implicit function.

Open3D implements Screened Poisson surface reconstruction.

Initial parameters:

- Depth: 8
- Width: 0
- Scale: 1.1
- Linear fit: false
- CPU threads: 4

The original mesh and per-vertex density values are preserved.

### 16.3 Raw mesh diagnostics

Evaluate:

- Vertex and triangle counts
- Duplicate and degenerate geometry
- Edge and vertex manifoldness
- Connected components
- Surface area
- Edge lengths and triangle areas
- Boundary edges
- Orientability and watertightness
- Bidirectional geometric agreement
- Poisson density distribution

### 16.4 Resolution comparison

Compare Poisson depths 8 and 9 using the same input cloud.

Depth 9 improves point-cloud agreement but increases triangle
count, computational complexity and topology defects.

Depth 9 is selected as the optimization input.

The original expensive diagnostic implementation is retained.
The optimized diagnostic version defers self-intersection
testing to the final evaluation stage.

### 16.5 Quality-constrained optimization

Evaluate the following candidates:

- M0: raw depth-9 mesh
- M1: density percentile 1 trimming
- M2: density percentile 2 trimming
- M3: density percentile 5 trimming
- M4: joint density-distance trimming
- M5: duplicate and zero-area geometry cleanup
- M6A: non-manifold edge repair
- M6B: dominant-component filtering after edge repair

The joint trimming rule flags a vertex when both conditions hold:

    density < fifth-percentile density threshold
    distance > 8 * reference point spacing

Distance is measured against the processed point cloud.

The AND operator reduces the risk of removing legitimate
low-density geometry that remains close to observations.

The original optimization constraints include:

- Maximum cloud-to-mesh RMSE increase: 5 percent
- Maximum cloud-to-mesh P95 increase: 5 percent
- Minimum total surface-area retention: 90 percent

The original total-area constraint is not satisfied by the
selected optimized candidate.

A documented selection exception is made because the removed
surface is predominantly poorly supported by the input cloud.

Estimated supported-area retention is reported as an exploratory
alternative metric, not a replacement that retroactively makes
the original experiment pass.

### 16.6 Visual and color assessment

Inspect front, side, rear and underside views.

Both final candidates contain valid RGB vertex colors.

The underside remains incomplete. Residual background fragments,
rough facial details and surface noise remain visible.

Photographic UV texture mapping is not implemented.

### 16.7 Candidate selection

M6A is selected as the primary research mesh because it preserves
point-cloud agreement and removes all non-manifold edges.

M6B is retained as a secondary demonstration mesh because it
provides a cleaner visual appearance.

M6B fails the geometric preservation constraint relative to M5.

### 16.8 Independent audit

Independently verify pinned summaries, selected mesh hashes,
geometry, colors, duplicate geometry, edge incidence,
connectivity and input preservation.

## Evaluation definitions

Cloud-to-mesh distance measures the distance from reconstructed
cloud points to the nearest mesh surface.

Mesh-to-cloud distance measures the distance from sampled mesh
surface points to their nearest reconstructed cloud points.

RMSE:

    RMSE = sqrt(mean(distance^2))

Coverage is the fraction of cloud points within the configured
distance threshold of the mesh.

Estimated unsupported surface is the fraction of sampled mesh
surface points exceeding the configured support threshold.

The measurements use normalized coordinate units.

## Research limitations

- No independent geometric ground truth.
- Physical scale is not established.
- Complete surface reconstruction is not established.
- Complete background removal is not established.
- Global outward orientation is not established.
- The primary mesh is non-watertight and non-orientable.
- Non-manifold vertices and near-zero-area faces remain.
- Self-intersection assessment remains deferred.
- Dense and mesh-level baseline comparisons are not performed.
- Vertex colors are not equivalent to photographic UV textures.
- The original total-area constraint remains failed.

## References

- Kazhdan, Bolitho and Hoppe (2006).
  Poisson Surface Reconstruction.
- Kazhdan and Hoppe (2013).
  Screened Poisson Surface Reconstruction.
- Open3D Surface Reconstruction documentation.
  https://www.open3d.org/docs/release/tutorial/geometry/surface_reconstruction.html

## Outcome

Technical implementation: PASS
Independent checkpoint audit: PASS
Visual assessment: CONDITIONAL_PASS
Original area retention constraint: FAIL
Selection exception: DOCUMENTED

Next module: Level 17 - Mesh Quality Assessment.
