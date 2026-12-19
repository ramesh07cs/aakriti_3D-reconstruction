import numpy as np
import open3d as o3d


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def distance_statistics(values):
    values = np.asarray(values, dtype=np.float64)

    require(len(values) > 0, "Empty distance array")
    require(np.isfinite(values).all(), "Invalid distances")

    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "rmse": float(np.sqrt(np.mean(values ** 2))),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max())
    }


def build_removal_masks(densities, distances, config):
    densities = np.asarray(densities)
    distances = np.asarray(distances)

    require(
        densities.shape == distances.shape,
        "Density-distance alignment mismatch"
    )

    masks = {
        "M0_raw": np.zeros(len(densities), dtype=bool)
    }

    thresholds = {
        "M0_raw": {}
    }

    for i, percentile in enumerate(
        config["density_percentiles"], start=1
    ):
        name = f"M{i}_density_p{percentile}"
        threshold = float(
            np.percentile(densities, percentile)
        )

        masks[name] = densities < threshold

        thresholds[name] = {
            "density_threshold": threshold,
            "density_percentile": percentile
        }

    density_threshold = float(
        np.percentile(
            densities,
            config["joint_density_percentile"]
        )
    )

    distance_threshold = (
        config["reference_point_spacing"]
        * config["joint_distance_multiplier"]
    )

    masks["M4_joint_support"] = (
        (densities < density_threshold)
        & (distances > distance_threshold)
    )

    thresholds["M4_joint_support"] = {
        "density_threshold": density_threshold,
        "distance_threshold": distance_threshold,
        "operator": "AND"
    }

    return masks, thresholds


def trim_mesh(mesh, remove_mask):
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    colors = np.asarray(mesh.vertex_colors)

    require(
        len(remove_mask) == len(vertices),
        "Removal mask length mismatch"
    )

    # Remove triangles incident to rejected vertices.
    keep_faces = ~remove_mask[triangles].any(axis=1)
    kept_triangles = triangles[keep_faces]

    require(
        len(kept_triangles) > 0,
        "Trimming removed all triangles"
    )

    # Compact the remaining vertex indices.
    retained_ids = np.unique(kept_triangles)

    mapping = np.full(
        len(vertices), -1, dtype=np.int64
    )

    mapping[retained_ids] = np.arange(
        len(retained_ids)
    )

    result = o3d.geometry.TriangleMesh()

    result.vertices = o3d.utility.Vector3dVector(
        vertices[retained_ids]
    )

    result.triangles = o3d.utility.Vector3iVector(
        mapping[kept_triangles]
    )

    if mesh.has_vertex_colors():
        result.vertex_colors = (
            o3d.utility.Vector3dVector(
                colors[retained_ids]
            )
        )

    result.compute_vertex_normals()

    return result, retained_ids, keep_faces


def topology_metrics(mesh, area_threshold):
    v = np.asarray(mesh.vertices)
    t = np.asarray(mesh.triangles)

    a = v[t[:, 0]]
    b = v[t[:, 1]]
    c = v[t[:, 2]]

    areas = 0.5 * np.linalg.norm(
        np.cross(b - a, c - a),
        axis=1
    )

    edges = np.concatenate([
        t[:, [0, 1]],
        t[:, [1, 2]],
        t[:, [2, 0]]
    ])

    edges = np.sort(edges, axis=1)

    _, counts = np.unique(
        edges, axis=0, return_counts=True
    )

    _, component_counts, _ = (
        mesh.cluster_connected_triangles()
    )

    component_counts = np.asarray(component_counts)

    return {
        "vertices": len(v),
        "triangles": len(t),
        "surface_area": float(areas.sum()),
        "duplicate_vertices": int(
            len(v) - len(np.unique(v, axis=0))
        ),
        "duplicate_triangles": int(
            len(t) - len(
                np.unique(np.sort(t, axis=1), axis=0)
            )
        ),
        "zero_area_triangles": int(
            np.count_nonzero(areas == 0)
        ),
        "near_zero_area_triangles": int(
            np.count_nonzero(areas <= area_threshold)
        ),
        "boundary_edges": int(
            np.count_nonzero(counts == 1)
        ),
        "non_manifold_edges": int(
            np.count_nonzero(counts > 2)
        ),
        "components": len(component_counts),
        "largest_component_percent": float(
            100 * component_counts.max() / len(t)
        ),
        "self_intersecting": "NOT_EVALUATED"
    }


def sample_surface(mesh, count, seed):
    v = np.asarray(mesh.vertices)
    t = np.asarray(mesh.triangles)

    a = v[t[:, 0]]
    b = v[t[:, 1]]
    c = v[t[:, 2]]

    areas = 0.5 * np.linalg.norm(
        np.cross(b - a, c - a),
        axis=1
    )

    require(areas.sum() > 0, "Invalid surface area")

    rng = np.random.default_rng(seed)

    selected = rng.choice(
        len(t),
        size=count,
        p=areas / areas.sum()
    )

    r1 = np.sqrt(rng.random(count))
    r2 = rng.random(count)

    return (
        (1 - r1)[:, None] * a[selected]
        + (r1 * (1 - r2))[:, None] * b[selected]
        + (r1 * r2)[:, None] * c[selected]
    )


def evaluate_geometry(mesh, points, tree, config):
    threads = config["cpu_threads"]

    scene = o3d.t.geometry.RaycastingScene(
        nthreads=threads
    )

    scene.add_triangles(
        o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    )

    distances = []

    for i in range(0, len(points), 50000):
        query = o3d.core.Tensor(
            points[i:i + 50000].astype(np.float32)
        )

        distances.append(
            scene.compute_distance(
                query, nthreads=threads
            ).numpy()
        )

    cloud_to_mesh = np.concatenate(distances)

    samples = sample_surface(
        mesh,
        config["surface_samples"],
        config["random_seed"]
    )

    mesh_to_cloud, _ = tree.query(
        samples, workers=threads
    )

    coverage_threshold = (
        config["reference_point_spacing"]
        * config["coverage_distance_multiplier"]
    )

    support_threshold = (
        config["reference_point_spacing"]
        * config["joint_distance_multiplier"]
    )

    unsupported_fraction = float(
        np.mean(mesh_to_cloud > support_threshold)
    )

    return {
        "cloud_to_mesh": distance_statistics(
            cloud_to_mesh
        ),
        "mesh_to_cloud": distance_statistics(
            mesh_to_cloud
        ),
        "coverage_threshold": coverage_threshold,
        "cloud_coverage_percent": float(
            100 * np.mean(
                cloud_to_mesh <= coverage_threshold
            )
        ),
        "support_distance_threshold": support_threshold,
        "unsupported_surface_percent": (
            100 * unsupported_fraction
        )
    }
