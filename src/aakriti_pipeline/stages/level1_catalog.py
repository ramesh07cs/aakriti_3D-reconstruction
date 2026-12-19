"""Level 1 catalog stages: SQLite snapshot (schema reused from ``aakriti.catalog``) and its
independent verification. Object/session identity and all counts are derived from the data."""
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from ..fileio import sha256_file
from ..research import stage_run
from .common import Inputs, exhaustive_pairs, require, ring_counts, script_path, stable_id, to_bool
from .level1 import (S_CATALOG, S_CATALOG_VERIFY, S_INGEST, S_INSPECT, S_PREPROC, S_PREVIEWS, S_QUALITY,
                     S_SIMILARITY)

SCRIPT = script_path(__file__)
L1_STAGES = (S_INGEST, S_INSPECT, S_PREVIEWS, S_PREPROC, S_QUALITY, S_SIMILARITY)
SUMMARY_ROLES = {S_INGEST: "ingestion_summary", S_INSPECT: "inspection_summary", S_PREVIEWS: "previews_summary",
                 S_PREPROC: "preprocessing_summary", S_QUALITY: "quality_summary",
                 S_SIMILARITY: "similarity_summary"}


def _index(rows, key, n, label):
    data = {r[key]: r for r in rows}
    require(len(data) == len(rows) == n, f"expected {n} unique rows for {label}")
    return data


def _l1_tables(inputs, n):
    t = {
        "ing": _index(inputs.rows(S_INGEST, "ingestion_manifest"), "destination_relative_path", n, "ingestion"),
        "meta": _index(inputs.rows(S_INSPECT, "image_metadata"), "relative_path", n, "metadata"),
        "integrity": _index(inputs.rows(S_INSPECT, "image_integrity"), "relative_path", n, "integrity"),
        "previews": _index(inputs.rows(S_PREVIEWS, "preview_index"), "relative_path", n, "previews"),
        "png": _index(inputs.rows(S_PREPROC, "preprocessing_manifest"), "source_relative_path", n, "preprocessing"),
        "quality": _index(inputs.rows(S_QUALITY, "image_quality"), "output_relative_path", n, "quality"),
        "hashes": _index(inputs.rows(S_SIMILARITY, "similarity_hashes"), "path", n, "hashes"),
    }
    lines = inputs.path(S_PREPROC, "transformations").read_text(encoding="utf-8").splitlines()
    t["transforms"] = _index([json.loads(line) for line in lines], "source_relative_path", n, "transformations")
    return t


def build_catalog_db(db, session, inputs):
    """Port of aakriti.catalog.build with identity and counts taken from the data, not literals."""
    from aakriti.catalog import SCHEMA
    cfg, root = session.config, session.guard.root
    db.executescript(SCHEMA)
    for stage in L1_STAGES:
        for r in inputs.find(stage):
            db.execute("INSERT INTO sources VALUES (?,?)", (f"{stage}/{r['role']}/{Path(r['path']).name}", r["sha256"]))
        summary = inputs.json(stage, SUMMARY_ROLES[stage])
        db.execute("INSERT INTO runs VALUES (?,?,?)", (stage, f"attempt-{inputs.attempt(stage)}", json.dumps(summary)))
    ing_rows = inputs.rows(S_INGEST, "ingestion_manifest")
    n = len(ing_rows)
    require(n >= 2, "catalog needs at least two images")
    t = _l1_tables(inputs, n)
    db.execute("INSERT INTO objects VALUES (?,?)", (cfg.object_id, cfg.display_name))
    db.execute("INSERT INTO sessions VALUES (?,?,?)", (cfg.session_id, cfg.object_id,
               "Capture session of this pipeline run. Capture times are only as recorded in EXIF metadata."))
    refs = {}
    for raw, a in sorted(t["ing"].items()):
        src = a["source_relative_path"]
        m, i, v, p, tr = t["meta"][raw], t["integrity"][raw], t["previews"][raw], t["png"][raw], t["transforms"][raw]
        out = p["output_relative_path"]
        q, h = t["quality"][out], t["hashes"][out]
        rh, ph = a["source_sha256"], p["output_sha256"]
        require(a["object"] == cfg.object_id and a["ring"] == v["ring"] == q["ring"] == h["ring"] == p["ring"]
                == i["ring"], raw)
        require(to_bool(a["verified"]) and to_bool(i["integrity_pass"]) and to_bool(p["pixel_verification"])
                and bool(tr["pixel_verification"]), raw)
        require(rh == a["destination_sha256"] == i["actual_sha256"] == p["source_sha256"] == tr["source_sha256"]
                == v["sha256"], raw)
        require(out == tr["output_relative_path"] and ph == q["output_sha256"] == h["sha256"] == tr["output_sha256"], out)
        require(v["preview_id"] == h["preview_id"] and q["source_relative_path"] == raw, raw)
        for dim in ("width", "height"):
            require(str(m[dim]) == str(i[dim]) == str(p["original_" + dim])
                    and str(p["processed_" + dim]) == str(q[dim]) == str(tr["processed_" + dim]), raw)
        for path, digest in ((raw, rh), (out, ph)):
            local = (root / path).resolve()
            require(root in local.parents and sha256_file(local) == digest, "local file changed: " + path)
        uid = "IMG-" + stable_id(cfg.session_id, src, rh)
        refs[v["preview_id"]] = (uid, int(h["dhash_hex"], 16))
        db.execute("INSERT INTO images VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (uid, cfg.session_id, v["preview_id"], a["ring"], src, raw, rh, m["width"], m["height"],
                    m["orientation"] or None, m["camera_model"] or None, m["focal_length_mm"] or None,
                    m["capture_time"] or None, json.dumps(m), json.dumps(i)))
        db.execute("INSERT INTO processed VALUES (?,?,?,?,?,?,?,?,?)",
                   (uid, out, ph, q["width"], q["height"], p["scale_x"], p["scale_y"], json.dumps(tr), h["dhash_hex"]))
        db.execute("INSERT INTO quality VALUES (?,?,?,?,?,?)",
                   (uid, q["laplacian_variance"], q["mean_intensity"], q["rms_contrast"],
                    q["any_channel_saturation_percent"], json.dumps(q)))
    for row in inputs.rows(S_SIMILARITY, "similarity_all_pairs"):
        a, x = refs[row["left"]]
        b, y = refs[row["right"]]
        d = int(row["hamming_bits"])
        require((x ^ y).bit_count() == d, "Hamming mismatch")
        db.execute("INSERT INTO pairs VALUES (?,?,?)", (*sorted((a, b)), d))
    counts = dict(db.execute("SELECT ring,count(*) FROM working_images GROUP BY ring"))
    require(counts == ring_counts(ing_rows), "ring mismatch")
    require(db.execute("SELECT count(*) FROM pairs").fetchone()[0] == exhaustive_pairs(n), "missing pairs")
    require(not db.execute("PRAGMA foreign_key_check").fetchall(), "broken links")
    require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "database integrity error")
    return counts, n


def run_catalog(session, *, execution_class):
    with stage_run(session, S_CATALOG, script=SCRIPT, upstream=list(L1_STAGES), execution_class=execution_class,
                   parameters={"schema": "aakriti.catalog.SCHEMA", "pairs": "exhaustive N(N-1)/2"}) as (run, rec):
        inputs = Inputs(session, run)
        building, final = run.path("building.sqlite"), run.path("aakriti.sqlite")
        started = time.perf_counter()
        with closing(sqlite3.connect(building)) as db:
            with db:
                counts, n = build_catalog_db(db, session, inputs)
        building.rename(final)
        run.register_output(final, "catalog_db")
        run.write_json("catalog_summary.json", {
            "status": "PASS", "object": session.config.object_id, "session": session.config.session_id,
            "rings": counts, "images": n, "pairs": exhaustive_pairs(n), "raw_and_png_hashes_checked": 2 * n,
            "foreign_key_errors": 0, "integrity": "ok", "database_sha256": sha256_file(final)}, "catalog_summary")
        rec.measure("images", n, "images")
        rec.measure("images_by_ring", counts, "images")
        rec.measure("pairs", exhaustive_pairs(n), "pairs")
        rec.measure("seconds", time.perf_counter() - started, "s")
        rec.validate("cross-artifact consistency, hashes, foreign keys, SQLite integrity", True)
    return run.attempt, session.state.status(S_CATALOG)


def run_catalog_verification(session, *, execution_class):
    """Independent check: re-derives every expectation from the upstream files, not the builder."""
    cfg, root = session.config, session.guard.root
    with stage_run(session, S_CATALOG_VERIFY, script=SCRIPT, upstream=list(L1_STAGES) + [S_CATALOG],
                   execution_class=execution_class, parameters={"mode": "read-only SQLite"}) as (run, rec):
        inputs = Inputs(session, run)
        db_path = inputs.path(S_CATALOG, "catalog_db")
        ing = inputs.rows(S_INGEST, "ingestion_manifest")
        n = len(ing)
        proc = {r["source_relative_path"]: r for r in inputs.rows(S_PREPROC, "preprocessing_manifest")}
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            v = rec.validate
            v("SQLite integrity_check", db.execute("PRAGMA integrity_check").fetchone()[0] == "ok")
            v("no foreign-key violations", not db.execute("PRAGMA foreign_key_check").fetchall())
            v("object row matches configuration",
              [tuple(r) for r in db.execute("SELECT object_id,name FROM objects")] == [(cfg.object_id, cfg.display_name)])
            v("session row matches configuration",
              [tuple(r) for r in db.execute("SELECT session_id,object_id FROM sessions")]
              == [(cfg.session_id, cfg.object_id)])
            images = {r["raw_path"]: dict(r) for r in db.execute("SELECT * FROM images")}
            processed = {r["image_id"]: dict(r) for r in db.execute("SELECT * FROM processed")}
            v("image count equals ingestion manifest", len(images) == n == len(processed),
              f"{len(images)}/{len(processed)} vs {n}")
            v("quality rows == images", db.execute("SELECT count(*) FROM quality").fetchone()[0] == n)
            v("ring counts equal ingestion ring counts",
              {r[0]: r[1] for r in db.execute("SELECT ring,count(*) FROM images GROUP BY ring")} == ring_counts(ing))
            v("rings are configured rings",
              {r[0] for r in db.execute("SELECT DISTINCT ring FROM images")} <= {x.name for x in cfg.rings})
            pair_rows = [tuple(r) for r in db.execute("SELECT image_a,image_b,hamming FROM pairs")]
            v("pairs == N(N-1)/2", len(pair_rows) == exhaustive_pairs(n), f"{len(pair_rows)} vs {exhaustive_pairs(n)}")
            v("pairs canonical and unique", all(a < b for a, b, _ in pair_rows)
              and len({(a, b) for a, b, _ in pair_rows}) == len(pair_rows))
            codes = {p["image_id"]: int(p["dhash"], 16) for p in processed.values()}
            v("stored Hamming distances recomputed", all((codes[a] ^ codes[b]).bit_count() == h for a, b, h in pair_rows))
            bad_files, bad_ids, bad_links = [], [], []
            for a in ing:
                raw = a["destination_relative_path"]
                row = images.get(raw)
                if row is None:
                    bad_links.append(raw)
                    continue
                if row["raw_sha256"] != a["destination_sha256"] or sha256_file(root / raw) != row["raw_sha256"]:
                    bad_files.append(raw)
                p = processed[row["image_id"]]
                if p["sha256"] != proc[raw]["output_sha256"] or sha256_file(root / p["path"]) != p["sha256"]:
                    bad_files.append(p["path"])
                if row["image_id"] != "IMG-" + stable_id(cfg.session_id, a["source_relative_path"], row["raw_sha256"]):
                    bad_ids.append(raw)
            v("every ingestion row is catalogued", not bad_links, bad_links[:5])
            v("raw and PNG files on disk match catalog hashes", not bad_files, bad_files[:5])
            v("image ids recomputed from session/source/hash", not bad_ids, bad_ids[:5])
            previews = [r["preview_id"] for r in db.execute("SELECT preview_id FROM images")]
            v("preview ids unique", len(set(previews)) == len(previews))
        rec.measure("images_verified", n, "images")
        rec.measure("files_hashed", 2 * n, "files")
        failed = [c for c in rec.validation if not c["passed"]]
        run.write_json("catalog_verification.json",
                       {"checks": rec.validation, "status": "FAIL" if failed else "PASS"}, "catalog_verification")
        if failed:
            rec.mark_failed("CatalogVerificationFailed", f"{len(failed)} check(s) failed",
                            [c["check"] for c in failed])
    return run.attempt, session.state.status(S_CATALOG_VERIFY)
