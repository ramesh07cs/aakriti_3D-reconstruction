# Level 15 - Point Cloud Processing

## Objective

Prepare the raw hybrid dense point cloud for mesh
reconstruction while preserving measured geometry,
fine cultural-artifact details and source provenance.

## Implementation

1. Verify raw dense point cloud integrity.
2. Assess nearest-neighbor distances and local density.
3. Compare statistical and radius outlier filtering.
4. Evaluate conservative spatial connected components.
5. Normalize and conservatively refine existing normals.
6. Evaluate voxel centroid downsampling.
7. Compare processed cloud quality.
8. Select and independently verify mesh-ready candidates.

## Technologies

- Open3D 0.19.0
- NumPy
- SciPy cKDTree
- SciPy ndimage connected-component labeling
- Matplotlib

## Outlier filtering

Statistical outlier removal:

- Neighbors: 20, excluding the query point.
- Selected standard deviation multiplier: 2.0.
- Threshold: approximately 0.0056678478.
- Removed points: 2836.

Radius-based comparison:

- Neighbor distance: eighth nearest neighbor.
- Radius: empirical P99, approximately 0.0040076391.
- Removed points: 6365.

SOR was selected because it removed fewer points,
reduced maximum nearest-neighbor distance further,
and showed better potential preservation of fine geometry.

The filters were not combined.

## Spatial clustering

- Method: occupied voxel connected components.
- Connectivity: 26.
- Voxel size: approximately 0.0025448743.
- Maximum removable component size: 100 points.
- Minimum gap to dominant component: two voxel widths.
- Protected region: expanded robust bounding box.
- Components identified: 68.
- Components removed: 21.
- Additional points removed: 545.

The dominant component was used as a spatial reference.
Smaller components were not automatically discarded.

## Normal preparation

Existing COLMAP normals were normalized to unit length.

- Neighbors: 12.
- Radius: 0.002497428187598738.
- Minimum absolute normal dot product: 0.85.
- Maximum tangent offset ratio: 0.35.
- Minimum eligible votes: 6.
- Opposite-direction consensus: 0.90.
- Maximum automatic flip fraction: 0.01.

Thirteen strongly supported sign corrections were
accepted after local consistency assessment.

No global normal re-estimation was performed.

## Voxel downsampling

- Voxel size: 0.001222825768900691.
- Size multiplier: 2 times cleaned NN median.
- Position aggregation: arithmetic centroid.
- Color aggregation: arithmetic mean.
- Normal aggregation: normalized mean.
- Normal coherence fallback threshold: 0.80.
- Fallback normals: 3279.

Original point-to-voxel memberships were preserved.

## Candidate selection

Primary: full-resolution prepared point cloud.
Fallback: voxel-downsampled point cloud.

The primary candidate preserves all retained measured
coordinates and provides favorable local normal consistency.

## Research limitations

- Filtering thresholds are provisional heuristics.
- Complete background removal is not established.
- Local normal consistency does not establish global
  outward orientation.
- Voxel centroids are aggregated locations.
- Surface completeness and absolute accuracy remain
  unvalidated.
- Distances are expressed in normalized reconstruction units.
- Results are specific to Buddha-S01.
- No ground-truth geometry is available.

## Checkpoint

Technical verification: PASS.
Visual assessment: CONDITIONAL PASS.
Next: Level 16 - Mesh Generation.
