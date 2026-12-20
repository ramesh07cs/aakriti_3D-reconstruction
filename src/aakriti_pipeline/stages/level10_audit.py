"""Read persisted COLMAP SQL rows and independently check the import contract."""
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pycolmap as pc

from ..fileio import sha256_file
from .common import require
from .level9 import BASELINES, COORDINATES, graph_metrics
from .phase3_matching import pid

PAIR_LIMIT = 2147483647
MIN_CACHE_MATCHES = 15
TABLE_IDS = {"images": "image_id", "cameras": "camera_id", "rigs": "rig_id", "frames": "frame_id",
             "frame_data": "frame_id", "keypoints": "image_id", "two_view_geometries": "pair_id"}
EMPTY = ("descriptors", "matches", "pose_priors", "rig_sensors")
TRANSLATE = np.array([[1., 0., .5], [0., 1., .5], [0., 0., 1.]])


def open_sql(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    return closing(db)


def table_rows(db, table):
    key = TABLE_IDS[table]
    values = [dict(r) for r in db.execute(f"SELECT * FROM {table}")]
    result = {row[key]: row for row in values}
    require(len(result) == len(values), f"Duplicate persisted {table} identity")
    return result


def schema(path):
    with open_sql(path) as db:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        rows = [tuple(r) for r in db.execute(
            "SELECT type,name,tbl_name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type,name")]
        require(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok" and
                not db.execute("PRAGMA foreign_key_check").fetchall(), "SQLite integrity or foreign key failure")
    return {"user_version": version, "objects": [list(row) for row in rows]}


def no_sidecars(path):
    require(not any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")),
            f"Database has active sidecars: {path.name}")


def _blob(value, dtype, shape):
    raw = np.frombuffer(value or b"", dtype=dtype)
    require(raw.size == np.prod(shape), "Invalid SQLite blob dimensions")
    return raw.reshape(shape)


def _cache(path, ids, expected):
    # PyCOLMAP Database.open has no read-only mode. Exercise it on an isolated copy.
    with tempfile.TemporaryDirectory(prefix="aakriti-colmap-cache-") as tmp:
        copied = Path(tmp) / "cache.sqlite"
        shutil.copyfile(path, copied)
        with closing(pc.Database.open(str(copied))) as db:
            opts = pc.DatabaseCacheOptions()
            opts.min_num_matches = MIN_CACHE_MATCHES
            cache = pc.DatabaseCache.create(db, opts)
            visible = sorted(i for i in ids if cache.exists_image(i))
            require(len(visible) == cache.num_images() and all(i in visible for edge in expected for i in edge),
                    "DatabaseCache omitted an active image")
            graph = cache.correspondence_graph
            fn = getattr(graph, "num_matches_between_images", None)
            require(callable(fn), "Installed correspondence graph API is incompatible")
            for (a, b), n in expected.items():
                require(fn(a, b) == n, "DatabaseCache correspondence count differs")
            require(graph.num_matches_between_all_images() ==
                    {a * PAIR_LIMIT + b: n for (a, b), n in expected.items()},
                    "Unexpected DatabaseCache pair or count")
            del graph, cache
    return visible


def _verify_pair(row, source, evidence, layouts, group, key, config):
    a, b = key
    left, right = evidence.ids[a], evidence.ids[b]
    flip = left > right
    native = source["native_matches"]
    manifest = evidence.exports[group, key]
    branch = manifest["branch"]
    space = "unified" if group == "hybrid" else "native"
    require(source["pair_id"].item() == pid(key) and
            (source["image_id_a"].item(), source["image_id_b"].item()) == key and
            source["branch"].item() == branch and source["index_space"].item() == manifest["index_space"] == space
            and source["coordinate_convention"].item() == COORDINATES, "Source correspondence identity differs")
    require(native.dtype.kind in "iu" and native.ndim == 2 and native.shape[1] == 2 and
            len(native) == int(manifest["unique_inliers"]) and len(native) >= MIN_CACHE_MATCHES and (native >= 0).all(),
            "Invalid native indices")
    offsets = [len(layouts[u]["sift_baseline"]) if branch == "lightglue" else 0 for u in key]
    expected_unified = native.astype(np.int64) + offsets
    active = expected_unified if group == "hybrid" else native
    require(np.array_equal(expected_unified, source["unified_matches"]) and np.array_equal(active, source["matches"]),
            "Source active keypoint space differs")
    for j, (u, side) in enumerate(zip(key, "ab")):
        coordinates = layouts[u][group]
        col = active[:, j]
        base = layouts[u][BASELINES[branch]]
        require((native[:, j] < len(base)).all() and (col < len(coordinates)).all() and
                len(np.unique(col)) == len(col) and np.array_equal(base[native[:, j]], source["xy_" + side]) and
                np.array_equal(coordinates[col], source["xy_" + side]), "Index bounds, identity or coordinates differ")
    want = active[:, ::-1] if flip else active
    require((row["rows"], row["cols"], row["config"]) == (len(want), 2, config) and
            np.array_equal(_blob(row["data"], "<u4", want.shape), want), "Persisted matches/configuration differ")
    names = ("E", "H", "qvec", "tvec", "camera1", "camera2")
    require(all(row[n] in (None, b"") for n in names), "Unexpected auxiliary geometry or pose")
    F = _blob(row["F"], "<f8", (3, 3))
    back = TRANSLATE.T @ (F.T if flip else F) @ TRANSLATE
    require(np.allclose(back, source["F"], atol=1e-10, rtol=1e-10), "Persisted F direction or pixel convention differs")
    sv = np.linalg.svd(back, compute_uv=False)
    require(np.isclose(np.linalg.norm(back), 1.) and sv[1] > 0 and sv[2]/sv[1] < 1e-6
            and sv[1]/sv[0] > 1e-12, "Invalid fundamental matrix")
    x, y = (np.c_[source["xy_" + side].astype(float), np.ones(len(want))] for side in "ab")
    u, v = x @ back.T, y @ back
    den = (u[:, :2]**2 + v[:, :2]**2).sum(axis=1)
    residuals = np.sqrt(np.divide(np.einsum("ij,ij->i", u, y)**2, den,
                                  out=np.full(len(want), np.inf), where=den > 1e-30))
    require(np.isfinite(residuals).all() and (residuals <= 2.00001).all()
            and np.allclose(residuals, source["sampson_px"], atol=1e-8, rtol=1e-7),
            "Sampson residual differs after reversing database coordinate transform")
    return len(want), float(residuals.max())


def readback(path, digest, evidence, layouts, plan, group, cache=True):
    no_sidecars(path)
    require(sha256_file(path) == digest, "Database digest differs")
    schema(path)
    uids = plan["images"]
    ids = {evidence.ids[i] for i in uids}
    keys = [tuple(k) for k in plan["pairs"][group]]
    expected = {}
    config = int(pc.TwoViewGeometryConfiguration.UNCALIBRATED.value)
    kp_total, max_residual = 0, 0.
    with open_sql(path) as db:
        tables = {t: table_rows(db, t) for t in TABLE_IDS}
        geom = tables.pop("two_view_geometries")
        require(all(rows.keys() == ids for rows in tables.values()), "Persisted image/entity inventory differs")
        for table in EMPTY:
            require(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0, f"Unexpected rows in {table}")
        for u in uids:
            i, view = evidence.ids[u], evidence.views[u]
            image, cam, rig, frame, link, kp = (tables[t][i] for t in
                                                  ("images", "cameras", "rigs", "frames", "frame_data", "keypoints"))
            w, h = int(view["width"]), int(view["height"])
            sensor = int(pc.SensorType.CAMERA.value)
            require((image["name"], image["camera_id"]) == (view["png_path"], i), "Working image mapping differs")
            require((cam["model"], cam["width"], cam["height"], cam["prior_focal_length"]) ==
                    (int(pc.CameraModelId.SIMPLE_RADIAL.value), w, h, 0) and
                    np.allclose(_blob(cam["params"], "<f8", (4,)), [1.2*max(w, h), w/2, h/2, 0],
                                rtol=0, atol=1e-10), "Provisional camera differs")
            require((rig["ref_sensor_id"], rig["ref_sensor_type"], frame["rig_id"], link["data_id"],
                     link["sensor_id"], link["sensor_type"]) == (i, sensor, i, i, i, sensor), "Rig/frame linkage differs")
            xy = np.asarray(layouts[u][group] + .5, dtype=np.float32)
            require((kp["rows"], kp["cols"]) == xy.shape and np.array_equal(_blob(kp["data"], "<f4", xy.shape), xy),
                    "Persisted keypoint rows differ")
            kp_total += len(xy)
        seen = set()
        for k in keys:
            edge = tuple(sorted(evidence.ids[u] for u in k))
            pair_id = edge[0]*PAIR_LIMIT + edge[1]
            require(pair_id not in seen and pair_id in geom and
                    pc.image_pair_to_pair_id(*edge) == pair_id and tuple(pc.pair_id_to_image_pair(pair_id)) == edge,
                    "Canonical SQLite pair ID differs")
            seen.add(pair_id)
            n, error = _verify_pair(geom[pair_id], evidence.correspondence(group, k), evidence, layouts, group, k, config)
            expected[edge] = n
            max_residual = max(max_residual, error)
        require(seen == geom.keys(), "Unexpected persisted pair, rejection or recovery leakage")
    rings = {u: evidence.views[u]["ring"] for u in uids}
    by_id = {n: uid for uid, n in evidence.ids.items()}
    graph = graph_metrics(uids, [(by_id[a], by_id[b]) for a, b in expected], rings)
    visible = _cache(path, ids, expected) if cache else []
    no_sidecars(path)
    require(sha256_file(path) == digest, "Readback changed the database")
    return dict(images=len(ids), keypoints=kp_total, pairs=len(expected), inliers=sum(expected.values()),
                graph=graph, isolated=len(graph["isolated_ids"]), bridges=graph["bridges"],
                articulation_points=graph["articulation_points"], component_sizes=graph["component_sizes"],
                cache_image_ids=visible, integrity="PASS", foreign_keys="PASS", cache="PASS" if cache else "NOT_RUN",
                max_sampson_px=max_residual, sha256=digest)


def compare_subset(pilot, full):
    no_sidecars(pilot)
    no_sidecars(full)
    with open_sql(pilot) as old, open_sql(full) as new:
        for table in TABLE_IDS:
            a, b = table_rows(old, table), table_rows(new, table)
            require(all(b.get(k) == row for k, row in a.items()), f"Pilot/full SQL subset differs: {table}")
