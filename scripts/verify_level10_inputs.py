"""Level 10.1 input and installed-COLMAP compatibility preflight.

Run with the existing project venv. A new empty CLI-created database and
COLMAP help banner must exist in the supplied new run directory.
No feature extraction, matching, reconstruction or real database writes.
"""
import argparse
import hashlib
import itertools
import json
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

import verify_level9_checkpoint as prior

v = prior.v
ROOT = prior.ROOT
FULL = prior.FULL
AUDIT = "runs/selector-audit-20261218-211247-319450"
AUDIT_SHA = "0413a8055ac07ce56dd32f7da768b59be02d7a3ad1830a536bb86553d2a1ce61"
EXPECTED_COUNTS = {"sift": 371946, "lightglue": 339043}
TABLES = {"rigs", "cameras", "frames", "images", "keypoints",
          "descriptors", "matches", "two_view_geometries"}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def save_new(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def check_source_text(rel, expected):
    # Only repository text files get line-ending equivalence; all run/data
    # artifacts are verified byte-for-byte, including JSON and CSV.
    p = v.safe(ROOT, rel)
    b = p.read_bytes()
    raw = hashlib.sha256(b).hexdigest()
    lf = hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()
    require(expected in (raw, lf), "Source hash mismatch: " + rel)
    return {"expected": expected, "raw": raw, "lf": lf,
            "match_kind": "raw" if raw == expected else "LF_equivalent"}


def compatibility(out):
    import pycolmap as pc

    banner = (out / "colmap_help.txt").read_text(encoding="utf-8-sig")
    first = next((line.strip() for line in banner.splitlines()
                  if re.search(r"COLMAP\s+4\.2\.1\b", line)), "")
    require(bool(first), "CLI banner does not establish COLMAP 4.2.1")
    require(pc.__version__ == "4.2.1", "Unexpected PyCOLMAP version: " + pc.__version__)
    print("COLMAP:", first)
    print("PyCOLMAP:", pc.__version__, "| CUDA:", pc.has_cuda)
    db_path = out / "compatibility.sqlite"
    require(db_path.is_file(), "Missing CLI-created compatibility.sqlite")
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as c:
        require(c.execute("PRAGMA integrity_check").fetchall() == [("ok",)],
                "Empty database integrity failure")
        schema = c.execute("SELECT type,name,tbl_name,sql FROM sqlite_master "
                           "ORDER BY type,name").fetchall()
        tables = {name for typ, name, _, _ in schema if typ == "table"
                  and not name.startswith("sqlite_")}
        require(TABLES <= tables, "Missing schema tables: " + str(TABLES - tables))
        columns = {}
        for name in sorted(tables):
            quoted = '"' + name.replace('"', '""') + '"'
            columns[name] = c.execute("PRAGMA table_info(" + quoted + ")").fetchall()
            require(c.execute("SELECT COUNT(*) FROM " + quoted).fetchone()[0] == 0,
                    "Compatibility database is not empty: " + name)
        require(not c.execute("PRAGMA foreign_key_check").fetchall(),
                "Foreign-key violation in empty schema")
        user_version = c.execute("PRAGMA user_version").fetchone()[0]
    info = {"sqlite_version": sqlite3.sqlite_version,
            "user_version": user_version, "sqlite_master": schema,
            "table_info": columns}
    save_new(out / "sqlite_schema.json", info)
    print("CLI-created schema / empty integrity: PASS")
    for name in sorted(tables):
        print("  " + name + ": " + ", ".join(row[1] for row in columns[name]))

    names = ("Database", "DatabaseTransaction", "Camera", "Image", "Rig",
             "Frame", "TwoViewGeometry", "TwoViewGeometryConfiguration",
             "DatabaseCache", "DatabaseCacheOptions",
             "image_pair_to_pair_id", "pair_id_to_image_pair",
             "estimate_two_view_geometry", "estimate_two_view_geometry_pose")
    members = {
        "Database": ("open", "close", "read_all_images", "read_all_cameras",
                     "read_all_rigs", "read_all_frames", "read_keypoints",
                     "read_matches", "read_two_view_geometry", "write_camera",
                     "write_image", "write_rig", "write_frame", "write_keypoints",
                     "write_matches", "write_two_view_geometry", "write_descriptors"),
        "Camera": ("create", "create_from_model_id", "has_prior_focal_length"),
        "Image": ("camera_id", "frame_id", "name"),
        "Rig": ("create_trivial", "add_ref_sensor", "add_sensor"),
        "Frame": ("add_data_id", "rig_id"),
        "TwoViewGeometry": ("config", "F", "E", "H", "inlier_matches",
                            "cam2_from_cam1"),
        "DatabaseCache": ("create", "load", "correspondence_graph"),
    }
    docs = {}
    for name in names:
        obj = getattr(pc, name, None)
        docs[name] = None if obj is None else {
            "doc": getattr(obj, "__doc__", None),
            "public_members": [x for x in dir(obj) if not x.startswith("_")],
            "selected_members": {m: (getattr(getattr(obj, m), "__doc__", None)
                                    if hasattr(obj, m) else None)
                                 for m in members.get(name, ())},
        }
    cfg = getattr(pc, "TwoViewGeometryConfiguration", None)
    enum = {}
    if cfg is not None:
        for name in ("UNDEFINED", "DEGENERATE", "CALIBRATED", "UNCALIBRATED",
                     "PLANAR", "PANORAMIC", "PLANAR_OR_PANORAMIC",
                     "WATERMARK", "MULTIPLE", "CALIBRATED_RIG"):
            if hasattr(cfg, name):
                e = getattr(cfg, name)
                enum[name] = int(e.value) if hasattr(e, "value") else int(e)
    save_new(out / "pycolmap_api.json", {"version": pc.__version__,
             "has_cuda": bool(pc.has_cuda), "members": docs, "configuration": enum})
    require(docs["Database"] is not None and hasattr(pc.Database, "open"),
            "Database.open not available: inspect pycolmap_api.json")
    # Open only the brand-new empty compatibility database, not an existing run.
    db = pc.Database.open(str(db_path))
    try:
        require(len(db.read_all_images()) == len(db.read_all_cameras()) == 0,
                "PyCOLMAP did not read empty camera/image tables")
    finally:
        if hasattr(db, "close"):
            db.close()
        del db
    require(hasattr(pc, "image_pair_to_pair_id") and
            hasattr(pc, "pair_id_to_image_pair"), "Pair-ID API missing")
    for a, b in ((1, 2), (96, 17), (1, 96)):
        pid = min(a, b) * 2147483647 + max(a, b)
        require(pc.image_pair_to_pair_id(a, b) == pid and
                tuple(pc.pair_id_to_image_pair(pid)) == tuple(sorted((a, b))),
                "Pair-ID convention differs")
    require("UNCALIBRATED" in enum, "UNCALIBRATED enum unavailable")
    print("PyCOLMAP readback / pair-ID formula: PASS")
    print("Geometry configuration values:", json.dumps(enum))
    for name in ("write_rig", "write_camera", "write_frame", "write_image",
                 "write_keypoints", "write_matches", "write_two_view_geometry",
                 "read_two_view_geometry"):
        method = getattr(pc.Database, name, None)
        doc = (getattr(method, "__doc__", "") or "").strip().splitlines()
        print(f"  {name}: {doc[0] if doc else ('PRESENT' if method else 'MISSING')}")
    return {"colmap_banner": first, "pycolmap": pc.__version__,
            "pycolmap_cuda": bool(pc.has_cuda), "configuration": enum,
            "tables": sorted(tables), "empty_database_readback": "PASS",
            "pair_id_api": "PASS"}


def verify_inputs(out):
    sources = {}
    for rel, digest in prior.PINS.items():
        if rel.startswith(("scripts/", "src/", "configs/")):
            sources[rel] = check_source_text(rel, digest)
        else:
            v.verified(ROOT, rel, digest)
    v.verified(ROOT, AUDIT + "/summary.json", AUDIT_SHA)
    a = v.js(AUDIT + "/summary.json")
    f = v.js(FULL + "/summary.json")
    require(a["status"] == a["independent_audit"] == f["status"] == "PASS" and
            a["stage"] == "9.5" and f["stage"] == "9.4" and
            a["source_run"] == FULL and
            a["source_full_summary_sha256"] == prior.PINS[FULL + "/summary.json"],
            "Selector audit lineage differs")
    for s in (a, f):
        require(s["strategy_counts"] == prior.COUNTS and
                s["export_groups"] == prior.EXPECTED_GROUPS and
                s["images"] == 96 and s["candidate_pairs"] == 934 and
                s["recovery_pairs_preserved"] == 3626, "Pinned summary totals differ")
    require(a["source_data_hashes_verified"] == 3950 and
            a["correspondence_archives_audited"] == 1726, "Audit totals differ")
    sources["scripts/verify_level9_checkpoint.py"] = check_source_text(
        "scripts/verify_level9_checkpoint.py", a["verifier_sha256"])
    # Verify the manifest-bearing run outputs from their already pinned summaries.
    for run in (FULL, prior.PILOT, prior.DESIGN, prior.ANALYSIS, AUDIT):
        prior.pin_outputs(run, v.js(run + "/summary.json"))
    print("Pinned selector summaries, source code and output hashes: PASS", flush=True)
    data = v.js(prior.ANALYSIS + "/source_hashes.json")["data"]
    used = v.js(FULL + "/source_hashes.json")
    require(len(data) == 4155 and len(used) == 3950, "Source hash count differs")
    require(all(data.get(rel) == digest for rel, digest in used.items()),
            "Full data hashes differ from Level 9.1")
    for rel, digest in v.PINS.items():
        require(data.get(rel) == digest, "Earlier pinned data hash differs: " + rel)
    for n, (rel, digest) in enumerate(sorted(data.items()), 1):
        v.verified(ROOT, rel, digest)
        if n % 1000 == 0:
            print(f"Source data hashes: {n}/{len(data)}", flush=True)
    print("Source data hashes: 4155/4155 (includes 3950 selector pins): PASS", flush=True)
    images = v.index(v.rows(v.INPUT), lambda r: r["image_id"])
    candidate = v.index(v.rows(v.CAND + "/candidate_pairs.csv"), v.pair)
    recovery = v.index(v.rows(v.CAND + "/recovery_pairs.csv"), v.pair)
    require((len(images), len(candidate), len(recovery)) == (96, 934, 3626)
            and not set(candidate) & set(recovery)
            and set(candidate) | set(recovery) == set(itertools.combinations(sorted(images), 2)),
            "Candidate/recovery partition changed")
    require(Counter(r["ring"] for r in images.values()) ==
            {"bottom":35, "mid":33, "top":28}, "Ring coverage differs")

    layouts = prior.check_layouts(used, images)
    totals = {b: sum(z["counts"][b] for z in layouts.values()) for b in EXPECTED_COUNTS}
    require(totals == EXPECTED_COUNTS, "Feature counts changed")
    image_root = (ROOT / "data/processed").resolve()
    inventory = []
    for i, r in sorted(images.items()):
        p = v.safe(ROOT, r["png_path"])
        m = v.safe(ROOT, r["mask_path"])
        require(data.get(r["png_path"]) == r["sha256"] and
                data.get(r["mask_path"]) == r["mask_sha256"], "Image/mask provenance differs")
        name = p.relative_to(image_root).as_posix()
        w, h = int(r["width"]), int(r["height"])
        require(0 < min(w,h) <= max(w,h) <= 2048, "Unexpected image dimensions")
        with Image.open(p) as im:
            im.load()
            require(im.format == "PNG" and im.size == (w,h), "Image grid differs: " + i)
        with Image.open(m) as im:
            mask = np.asarray(im).copy()
        require(mask.shape == (h,w) and mask.dtype == np.uint8 and
                set(np.unique(mask)) == {0,255}, "Mask grid or values differ: " + i)
        for b, coords in layouts[i]["source"].items():
            ix, iy = v.pixels(coords, w, h)
            require(np.all(mask[iy, ix] == 255), "Background keypoints: " + i + "/" + b)
        inventory.append(dict(project_image_id=i, working_name=name,
            png_path=r["png_path"], png_sha256=r["sha256"], mask_path=r["mask_path"],
            mask_sha256=r["mask_sha256"], width=w,height=h,ring=r["ring"],
            sift_count=layouts[i]["counts"]["sift"],
            lightglue_count=layouts[i]["counts"]["lightglue"]))
    require(len({x["working_name"].casefold() for x in inventory}) == 96,
            "Working names collide on Windows")
    print("96 decoded images, 96 binary masks, 192 feature archives and 96 layouts: PASS")
    # Exports are already authenticated and independently audited. Recheck the
    # exact group/index contract without refitting geometry or rerunning policy.
    manifest = v.index(v.rows(FULL + "/correspondence_manifest.csv"),
                       lambda r: (r["group"],r["pair_id"]))
    require(len(manifest) == 1726, "Export count changed")
    pairs = {v.pid(p): p for p in candidate}
    edge_counts, support = Counter(), Counter()
    for (group, pid), r in manifest.items():
        require(group in prior.GROUPS and pid in pairs, "Unexpected export key")
        a_id, b_id = pairs[pid]
        require((r["image_id_a"],r["image_id_b"]) == (a_id,b_id), "Pair orientation differs")
        branch = r["branch"]
        space = "unified" if group == "hybrid" else "native"
        require(r["index_space"] == space and branch in EXPECTED_COUNTS and
                (group != "sift_baseline" or branch == "sift") and
                (group != "learned_baseline" or branch == "lightglue"), "Branch/index mismatch")
        require(r["archive_sha256"] == f["output_sha256"][r["archive"]],
                "Manifest archive hash differs")
        with np.load(v.safe(ROOT, FULL + "/" + r["archive"]), allow_pickle=False) as z:
            require(z["coordinate_convention"].item() == "working_image_xy" and
                    z["index_space"].item() == space and z["branch"].item() == branch and
                    (z["pair_id"].item(),z["image_id_a"].item(),z["image_id_b"].item()) ==
                    (pid,a_id,b_id), "Archive identity differs")
            mm = z["matches"]
            require(mm.dtype.kind in "iu" and mm.shape == (int(r["unique_inliers"]),2)
                    and np.all(mm >= 0), "Invalid match indices")
            native, unified = z["native_matches"], z["unified_matches"]
            require(np.array_equal(mm, unified if space == "unified" else native),
                    "Active matches array differs")
            for j, i in enumerate((a_id,b_id)):
                layout = layouts[i]
                offset = layout["counts"]["sift"] if branch == "lightglue" else 0
                require(np.all(native[:,j] >= 0) and
                        np.all(native[:,j] < layout["counts"][branch]) and
                        np.array_equal(unified[:,j], native[:,j].astype(np.uint64)+offset),
                        "Offset or native index invalid")
                pts = layout["xy"] if space == "unified" else layout["source"][branch]
                require(np.all(mm[:,j] < len(pts)) and len(np.unique(mm[:,j])) == len(mm)
                        and np.array_equal(pts[mm[:,j]], z["xy_" + "ab"[j]]),
                        "Active index or coordinate mismatch")
            F = z["F"]
            require(F.shape == (3,3) and np.isfinite(F).all() and np.linalg.norm(F) > 0,
                    "Invalid F archive")
            edge_counts[group] += 1
            support[group] += len(mm)
    aggregate = {g:dict(pairs=edge_counts[g], unique_inliers=support[g]) for g in prior.GROUPS}
    require(aggregate == prior.EXPECTED_GROUPS, "Export totals changed")
    print("Export index spaces / shape / counts: PASS", json.dumps(aggregate))
    save_new(out / "image_inventory.json", inventory)
    save_new(out / "source_code_hashes.json", sources)
    return dict(images=96, masks=96, layouts=96, native_feature_totals=totals,
                candidate_pairs=934, recovery_pairs=3626, verified_source_data_hashes=len(data),
                verified_selector_source_hashes=len(used), correspondence_exports=len(manifest),
                groups=aggregate, full_summary_sha256=prior.PINS[FULL+"/summary.json"],
                audit_summary_sha256=AUDIT_SHA, proposed_image_root="data/processed",
                observed_dimension_counts=dict(Counter(f'{r["width"]}x{r["height"]}' for r in inventory)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    args = p.parse_args()
    out = args.run_dir.resolve()
    require(out.parent == (ROOT/"runs").resolve() and out.name.startswith("colmap-inputs-")
            and out.is_dir(), "Use the fresh colmap-inputs run directory from the instructions")
    require(not (out/"summary.json").exists() and not (out/"sqlite_schema.json").exists(),
            "Run already used; create a fresh run instead of overwriting")
    c = compatibility(out)
    i = verify_inputs(out)
    save_new(out/"summary.json", {"status":"PASS", "stage":"10.1",
        "object":"Buddha-S01", "compatibility":c, "inputs":i,
        "limitations":["Empty DB only; no test of populated two-view geometry yet.",
                       "Camera calibration and mask visual approval pending.",
                       "No actual reconstruction database created."],
        "output_sha256": {f.name:v.sha(f) for f in sorted(out.iterdir()) if f.is_file()}})
    print("===== LEVEL 10.1 PREFLIGHT: PASS =====")
    print("Working image root: data/processed")
    print("Dimension distribution:",json.dumps(i["observed_dimension_counts"]))
    print("Run:",out.relative_to(ROOT).as_posix())
    print("Summary SHA256:",v.sha(out/"summary.json"))
    print("No Buddha database or SfM created; populated pilot still required.")


if __name__ == "__main__":
    main()
