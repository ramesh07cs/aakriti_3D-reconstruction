"""Aakriti Level 15 - Independent checkpoint audit."""

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

RAW = (
    RUNS
    / "dense-full-hybrid-20261219-131121-033119"
    / "fusion-geometric-20261219-134800-676818"
    / "fused.ply"
)

RAW_HASH = (
    "6a98b2f6f00e6bef003d3a1b4c18169e97"
    "c27c37940407c3981bc6dbe1db8e86"
)

PINNED = {
    "inputs": (
        "point-cloud-inputs-20261219-141605-363851",
        "fa8297e77a86e2c1826a9df449747b160"
        "baa57815574b5c5747ee32b2029cbf9"
    ),
    "diagnostics": (
        "point-cloud-diagnostics-20261219-141840-843831",
        "bb79e57fe4f3e25c831b0ac0304093398"
        "74f3573919f32fd83b3d9131c01b0a7"
    ),
    "outliers": (
        "point-cloud-outliers-20261219-142217-111185",
        "ecc6dea6c65715b114829e4d4ec716ae0d"
        "277379bdb48eaf07c3ad5fe2b77e8c"
    ),
    "clustering": (
        "point-cloud-clustering-20261219-142538-239731",
        "c34cb6d5f3956733cf96dbe1c2f0b27ff2"
        "c90ab431b11c3976aaf49b759241e5"
    ),
    "normals": (
        "point-cloud-normals-20261219-143948-701968",
        "5c0294fd529880b9b30b3684c5d68fd3"
        "ff2906348dc729ca3d84e8cdc4024b27"
    ),
}

SELECTED_HASH = (
    "27948d0870989aa9fb605b94779bd8df0"
    "193d84e63a61d2751724aa5c42ae8e6"
)

VOXEL_HASH = (
    "b0f7ab9d41bd6076a21ce16e6ca3d5647"
    "ea233c7b0d6de3150a73c46aacd2618"
)


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_cloud(path, expected_count):

    cloud = o3d.io.read_point_cloud(str(path))

    points = np.asarray(cloud.points)
    colors = np.asarray(cloud.colors)
    normals = np.asarray(cloud.normals)

    require(
        len(points) == expected_count,
        f"Point count mismatch: {path}"
    )

    require(
        cloud.has_colors() and cloud.has_normals(),
        f"Missing attributes: {path}"
    )

    for values in [points, colors, normals]:

        require(
            np.isfinite(values).all(),
            f"Nonfinite attributes: {path}"
        )

    return points.copy(), colors.copy(), normals.copy()


def validate_indices(indices, count, upper):

    require(
        indices.shape == (count,),
        "Invalid index shape"
    )

    require(
        np.issubdtype(indices.dtype, np.integer),
        "Noninteger index"
    )

    require(
        np.all(np.diff(indices) > 0),
        "Indices not sorted and unique"
    )

    require(
        indices.min() >= 0 and indices.max() < upper,
        "Index outside source cloud"
    )


def unit(normals):

    lengths = np.linalg.norm(normals, axis=1)

    require(
        np.all(lengths > 1e-12),
        "Zero-length normal"
    )

    return normals / lengths[:, None]


def nn_metrics(points):

    tree = cKDTree(points)

    distances, _ = tree.query(
        points, k=2, workers=4
    )

    nearest = distances[:, 1]

    require(
        np.all(nearest > 0),
        "Duplicate coordinates detected"
    )

    return {
        "nearest_p05": float(np.percentile(nearest, 5)),
        "nearest_median": float(np.median(nearest)),
        "nearest_p95": float(np.percentile(nearest, 95)),
        "nearest_max": float(nearest.max())
    }


def main():

    start = time.perf_counter()

    print("\n===== LEVEL 15 INDEPENDENT AUDIT =====")

    print("\n[1/7] Checking pinned summaries")

    require(
        sha256(RAW) == RAW_HASH,
        "Raw dense cloud hash mismatch"
    )

    reports = {}
    folders = {}
    audited_artifacts = {}

    for name, (folder, expected) in PINNED.items():

        directory = RUNS / folder
        path = directory / "summary.json"

        require(
            sha256(path) == expected,
            f"Summary hash mismatch: {name}"
        )

        report = json.loads(
            path.read_text(encoding="utf-8")
        )

        require(
            report["status"] == "PASS",
            f"Previous checkpoint failed: {name}"
        )

        reports[name] = report
        folders[name] = directory

        print(f"{name}: PASS")

        for field in ["artifacts", "artifact_hashes"]:

            recorded = report.get(field, {})

            if not isinstance(recorded, dict):
                continue

            for relative, expected_hash in recorded.items():

                if isinstance(expected_hash, dict):
                    expected_hash = expected_hash.get("sha256")

                if not (
                    isinstance(expected_hash, str)
                    and len(expected_hash) == 64
                ):
                    continue

                artifact = directory / relative

                require(
                    artifact.is_file(),
                    f"Missing artifact: {artifact}"
                )

                require(
                    sha256(artifact) == expected_hash,
                    f"Artifact hash mismatch: {artifact}"
                )

                audited_artifacts[
                    artifact.relative_to(ROOT).as_posix()
                ] = expected_hash

    print("Recorded artifacts verified:",
          len(audited_artifacts))

    print("\n[2/7] Checking raw and filtered clouds")

    raw_p, raw_c, raw_n = read_cloud(RAW, 636440)

    outlier_counts = {
        "sor_sigma2": 633604,
        "radius_p99": 630075
    }

    outlier_indices = {}

    for name, count in outlier_counts.items():

        folder = folders["outliers"] / name

        p, c, n = read_cloud(
            folder / "cleaned.ply", count
        )

        with np.load(
            folder / "original_indices.npz",
            allow_pickle=False
        ) as data:

            indices = data["retained_indices"]
            removed = data["removed_indices"]

        validate_indices(indices, count, len(raw_p))

        require(
            np.array_equal(
                removed,
                np.setdiff1d(
                    np.arange(len(raw_p)),
                    indices,
                    assume_unique=True
                )
            ),
            f"Removed indices mismatch: {name}"
        )

        require(
            np.array_equal(p, raw_p[indices]),
            f"Coordinates changed: {name}"
        )

        require(
            np.allclose(
                c, raw_c[indices], atol=1e-12, rtol=0
            ),
            f"Colors changed: {name}"
        )

        require(
            np.allclose(
                n, raw_n[indices], atol=1e-12, rtol=0
            ),
            f"Normals changed: {name}"
        )

        outlier_indices[name] = indices

        print(f"{name}: {count:,} points - PASS")

    print("\n[3/7] Checking spatial cleaning")

    cluster_folder = folders["clustering"]

    clean_p, clean_c, clean_n = read_cloud(
        cluster_folder / "cleaned.ply", 633059
    )

    with np.load(
        cluster_folder / "original_indices.npz",
        allow_pickle=False
    ) as data:

        clean_indices = data["retained_indices"]
        removed_stage = data["removed_this_stage"]
        removed_total = data["removed_all_stages"]

    validate_indices(
        clean_indices, 633059, len(raw_p)
    )

    sor_indices = outlier_indices["sor_sigma2"]

    require(
        np.isin(clean_indices, sor_indices).all(),
        "Clustering introduced unknown points"
    )

    require(
        np.array_equal(
            removed_stage,
            np.setdiff1d(
                sor_indices,
                clean_indices,
                assume_unique=True
            )
        ),
        "Clustering removal mapping mismatch"
    )

    require(
        np.array_equal(
            removed_total,
            np.setdiff1d(
                np.arange(len(raw_p)),
                clean_indices,
                assume_unique=True
            )
        ),
        "Total removal mapping mismatch"
    )

    require(len(removed_stage) == 545,
            "Unexpected clustering removal count")

    require(len(removed_total) == 3381,
            "Unexpected total removal count")

    require(
        np.array_equal(clean_p, raw_p[clean_indices]),
        "Spatial cleaning changed coordinates"
    )

    require(
        np.allclose(
            clean_c, raw_c[clean_indices],
            atol=1e-12, rtol=0
        ),
        "Spatial cleaning changed colors"
    )

    require(
        np.allclose(
            clean_n, raw_n[clean_indices],
            atol=1e-12, rtol=0
        ),
        "Spatial cleaning changed normals"
    )

    print("Retained points: 633059")
    print("Removed points: 3381")
    print("Original measurement preservation: PASS")

    print("\n[4/7] Checking selected full-resolution cloud")

    normal_folder = folders["normals"]

    selected = normal_folder / "full_resolution.ply"

    require(
        sha256(selected) == SELECTED_HASH,
        "Selected cloud hash mismatch"
    )

    full_p, full_c, full_n = read_cloud(
        selected, 633059
    )

    with np.load(
        normal_folder / "full_resolution_indices.npz",
        allow_pickle=False
    ) as data:

        full_indices = data["original_indices"]
        recorded_flips = data["flipped_original_indices"]

    require(
        np.array_equal(full_indices, clean_indices),
        "Selected index mapping mismatch"
    )

    require(
        np.array_equal(full_p, clean_p),
        "Selected coordinates changed"
    )

    require(
        np.allclose(
            full_c, clean_c, atol=1e-12, rtol=0
        ),
        "Selected colors changed"
    )

    original_unit = unit(clean_n)

    dots = np.einsum(
        "ij,ij->i", original_unit, full_n
    )

    flipped = dots < 0

    require(
        int(flipped.sum()) == 13,
        "Unexpected normal flip count"
    )

    require(
        np.array_equal(
            full_indices[flipped],
            recorded_flips
        ),
        "Normal flip mapping mismatch"
    )

    expected_normals = original_unit.copy()
    expected_normals[flipped] *= -1

    require(
        np.allclose(
            full_n, expected_normals,
            atol=1e-12, rtol=0
        ),
        "Unexpected normal modification"
    )

    require(
        np.allclose(
            np.linalg.norm(full_n, axis=1),
            1.0, atol=1e-8, rtol=0
        ),
        "Non-unit selected normals"
    )

    print("Original coordinates: PASS")
    print("Original colors: PASS")
    print("Normal sign corrections: 13")
    print("Unit-length normals: PASS")

    print("\n[5/7] Independently checking voxel aggregation")

    voxel_path = normal_folder / "voxel_downsampled.ply"

    require(
        sha256(voxel_path) == VOXEL_HASH,
        "Voxel cloud hash mismatch"
    )

    voxel_p, voxel_c, voxel_n = read_cloud(
        voxel_path, 381259
    )

    with np.load(
        normal_folder / "voxel_mapping.npz",
        allow_pickle=False
    ) as data:

        source_indices = data["original_indices"]
        voxel_ids = data["voxel_id"]
        counts = data["voxel_counts"]
        representatives = data[
            "representative_original_indices"
        ]

    require(
        np.array_equal(source_indices, full_indices),
        "Voxel source mapping mismatch"
    )

    require(
        voxel_ids.shape == (len(full_p),),
        "Invalid voxel membership shape"
    )

    require(
        np.issubdtype(voxel_ids.dtype, np.integer),
        "Noninteger voxel IDs"
    )

    require(
        voxel_ids.min() == 0
        and voxel_ids.max() == len(voxel_p) - 1,
        "Voxel ID range mismatch"
    )

    computed_counts = np.bincount(
        voxel_ids, minlength=len(voxel_p)
    )

    require(
        np.array_equal(counts, computed_counts),
        "Voxel population mismatch"
    )

    require(
        counts.sum() == len(full_p)
        and np.all(counts > 0),
        "Missing voxel members"
    )

    parameters = reports["normals"]["voxel_downsampled"]

    size = float(parameters["voxel_size"])
    origin = np.asarray(parameters["voxel_origin"])

    grid = np.floor(
        (full_p - origin) / size
    ).astype(np.int64)

    unique_grid, inverse = np.unique(
        grid, axis=0, return_inverse=True
    )

    require(
        len(unique_grid) == len(voxel_p),
        "Occupied voxel count mismatch"
    )

    require(
        np.array_equal(
            inverse.reshape(-1), voxel_ids
        ),
        "Voxel membership mismatch"
    )

    def independent_mean(values):

        sums = np.zeros((len(voxel_p), 3))

        np.add.at(sums, voxel_ids, values)

        return sums / counts[:, None]

    expected_points = independent_mean(full_p)

    require(
        np.allclose(
            expected_points, voxel_p,
            atol=1e-12, rtol=0
        ),
        "Voxel centroid mismatch"
    )

    expected_colors = independent_mean(full_c)

    require(
        np.allclose(
            expected_colors, voxel_c,
            atol=0.5 / 255 + 1e-10, rtol=0
        ),
        "Voxel color aggregation mismatch"
    )

    expected_voxel_normals = independent_mean(full_n)

    fallback = (
        np.linalg.norm(
            expected_voxel_normals, axis=1
        ) < 0.80
    )

    require(
        int(fallback.sum()) == 3279,
        "Voxel fallback count mismatch"
    )

    representative_rows = np.searchsorted(
        full_indices, representatives
    )

    require(
        np.all(representative_rows < len(full_indices)),
        "Invalid representative index"
    )

    require(
        np.array_equal(
            full_indices[representative_rows],
            representatives
        ),
        "Representative point missing"
    )

    require(
        np.array_equal(
            voxel_ids[representative_rows],
            np.arange(len(voxel_p))
        ),
        "Representative voxel mismatch"
    )

    expected_voxel_normals[fallback] = full_n[
        representative_rows[fallback]
    ]

    expected_voxel_normals = unit(
        expected_voxel_normals
    )

    require(
        np.allclose(
            expected_voxel_normals, voxel_n,
            atol=1e-12, rtol=0
        ),
        "Voxel normal aggregation mismatch"
    )

    displacement = np.linalg.norm(
        full_p - voxel_p[voxel_ids], axis=1
    )

    displacement_metrics = {
        "median": float(np.median(displacement)),
        "p95": float(np.percentile(displacement, 95)),
        "max": float(displacement.max())
    }

    for name, value in displacement_metrics.items():

        require(
            np.isclose(
                value,
                parameters[
                    f"source_to_voxel_centroid_{name}"
                ],
                atol=1e-12, rtol=0
            ),
            f"Voxel displacement mismatch: {name}"
        )

    print("Voxel count: 381259")
    print("Source memberships: 633059")
    print("Voxel centroid verification: PASS")
    print("Voxel color verification: PASS")
    print("Voxel normal verification: PASS")
    print("Voxel displacement verification: PASS")

    print("\n[6/7] Recomputing geometry diagnostics")

    selected_metrics = nn_metrics(full_p)
    voxel_metrics = nn_metrics(voxel_p)

    for name, measured in [
        ("full_resolution", selected_metrics),
        ("voxel_downsampled", voxel_metrics)
    ]:

        recorded = reports["normals"][name]["geometry"]

        for key, value in measured.items():

            require(
                np.isclose(
                    value, recorded[key],
                    atol=1e-12, rtol=0
                ),
                f"Geometry metric mismatch: {name}/{key}"
            )

    decoded_plots = 0

    for relative in audited_artifacts:

        path = ROOT / relative

        if path.suffix.lower() == ".png":

            with Image.open(path) as image:
                image.load()

            decoded_plots += 1

    print("Selected geometry metrics: PASS")
    print("Voxel geometry metrics: PASS")
    print("Diagnostic plots decoded:", decoded_plots)

    print("\n[7/7] Finalizing checkpoint")

    require(
        sha256(RAW) == RAW_HASH,
        "Raw cloud changed during audit"
    )

    for name, (_, expected) in PINNED.items():

        require(
            sha256(folders[name] / "summary.json")
            == expected,
            f"Summary changed: {name}"
        )

    for relative, expected in audited_artifacts.items():

        require(
            sha256(ROOT / relative) == expected,
            f"Artifact changed: {relative}"
        )

    require(
        sha256(selected) == SELECTED_HASH,
        "Selected cloud changed"
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d-%H%M%S-%f"
    )

    output = RUNS / f"point-cloud-audit-{timestamp}"
    output.mkdir(parents=True, exist_ok=False)

    summary = {
        "level": "15.8",
        "object": "Buddha-S01",
        "branch": "hybrid",
        "status": "PASS",
        "visual_assessment": "CONDITIONAL_PASS",

        "summaries_verified": len(PINNED),
        "artifacts_verified": len(audited_artifacts),
        "decoded_plots": decoded_plots,

        "raw_points": len(raw_p),
        "selected_points": len(full_p),
        "removed_points": len(removed_total),

        "retention_pct": (
            100.0 * len(full_p) / len(raw_p)
        ),

        "normal_flips_verified": 13,
        "voxel_points": len(voxel_p),
        "voxel_memberships_verified": len(voxel_ids),
        "voxel_fallback_normals": int(fallback.sum()),

        "selected_candidate": {
            "name": "full_resolution",
            "path": selected.relative_to(ROOT).as_posix(),
            "sha256": SELECTED_HASH,
            "geometry": selected_metrics,
            "reason": (
                "Preserve measured positions and fine detail; "
                "favorable local normal consistency."
            )
        },

        "fallback_candidate": {
            "name": "voxel_downsampled",
            "path": voxel_path.relative_to(ROOT).as_posix(),
            "sha256": VOXEL_HASH,
            "geometry": voxel_metrics,
            "displacement": displacement_metrics
        },

        "raw_cloud_unchanged": True,
        "recorded_artifacts_unchanged": True,
        "coordinate_preservation": "PASS",
        "color_preservation": "PASS",
        "normal_modifications": "PASS",
        "voxel_aggregation": "PASS",

        "global_outward_orientation": "NOT_ESTABLISHED",
        "background_completely_removed": "NOT_ESTABLISHED",
        "surface_completeness": "NOT_ESTABLISHED",
        "absolute_accuracy": "NOT_ESTABLISHED",
        "metric_scale": "NOT_ESTABLISHED",

        "pinned_summaries": PINNED,
        "artifact_hashes": audited_artifacts,
        "script_sha256": sha256(Path(__file__)),
        "runtime_seconds": time.perf_counter() - start
    }

    report = output / "summary.json"

    with report.open("x", encoding="utf-8") as file:

        json.dump(
            summary, file, indent=2, allow_nan=False
        )

    print("\n===== LEVEL 15 CHECKPOINT: PASS =====")
    print("Summaries verified:", len(PINNED))
    print("Artifacts verified:", len(audited_artifacts))
    print("Plots decoded:", decoded_plots)
    print("Raw points:", len(raw_p))
    print("Selected points:", len(full_p))
    print("Removed points:", len(removed_total))
    print("Normal flips verified: 13")
    print("Voxel points:", len(voxel_p))
    print("Voxel memberships verified:", len(voxel_ids))
    print("Original measurements preserved: PASS")
    print("Raw cloud preservation: PASS")
    print("Selected candidate: full_resolution")
    print("Visual assessment: CONDITIONAL PASS")
    print("Global outward orientation: NOT_ESTABLISHED")
    print("Absolute accuracy: NOT_ESTABLISHED")
    print(f"Runtime: {summary['runtime_seconds']:.3f} seconds")
    print("Output:", output.relative_to(ROOT))
    print("Summary SHA256:", sha256(report))


if __name__ == "__main__":
    main()
