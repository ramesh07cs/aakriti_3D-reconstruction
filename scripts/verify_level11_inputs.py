"""Aakriti Level 11.1: read-only SfM input and mapper compatibility gate.

Run after capturing COLMAP help and mapper -h into a fresh sfm-inputs run.
No mapping, feature extraction, matching, or writes to original databases.
"""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import sys

from PIL import Image
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
PRE = RUNS / "colmap-inputs-20261218-215119-108922"
FULL = RUNS / "colmap-db-full-20261218-220816-896611"
AUDIT = RUNS / "colmap-db-audit-20261218-221637-654399"
IMAGE_ROOT = ROOT / "data/processed"
PINS = {
    PRE: "407ec02ec91e88c041156a53b42a09de8d12ee7f9273b381858cc8cb748172c2",
    FULL: "c5173fd4c9ac32746b5f0c601ce00084d0108c3c6cf9b243e5c0cd530e273fd0",
    AUDIT: "a883538e4a2819e3cd12605efe7a1ee062b794790f58e70a7231e65e4487fb42",
}
DB_PINS = {
    "sift_baseline": "0b79fdab04f39c0005e3839f98d9c1aa7bba1e6387dd8049be1f69927a314048",
    "learned_baseline": "823cda2ec305760881059482446ed37c7f61cc00c7170ba5618310fb78311bb1",
    "hybrid": "c032b9413e7238b0bafa9a76008083a6eb655944d551e2cc0e9715b3d165711c",
}
# keypoints, verified pairs, inliers, graph components, largest, isolated
EXPECTED = {
    "sift_baseline": (371946, 168, 14493, 7, 80, 5),
    "learned_baseline": (339043, 779, 498659, 1, 96, 0),
    "hybrid": (710989, 779, 454013, 1, 96, 0),
}
SOURCE = {
    "scripts/run_level10_database_pilot.py": "56c46d0a0f6b75aa7fe0eb24f5ad17338037b7a5130cb679e5d8984a8dbd17ac",
    "scripts/run_level10_database_full.py": "110f7d1aabdf0aa9b66a50089edb38f30ab58ccc61b72391b2773d859142ecbb",
}
MAX_ID = 2147483647
MIN_MATCHES = 15


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def checked(path, digest):
    path = path.resolve()
    require(path.is_relative_to(ROOT.resolve()), f"Unsafe path: {path}")
    require(path.is_file() and sha(path) == digest, f"SHA256 mismatch or missing: {path}")
    return path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def check_source(rel, digest):
    b = (ROOT / rel).read_bytes()
    variants = (hashlib.sha256(b).hexdigest(),
                hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest())
    require(digest in variants, f"Source code differs: {rel}")


def check_wal(path):
    wal = Path(str(path) + "-wal")
    journal = Path(str(path) + "-journal")
    require(not wal.exists() or wal.stat().st_size == 0,
            f"Nonempty WAL: {wal}; close database clients; do not delete it.")
    require(not journal.exists() or journal.stat().st_size == 0,
            f"Nonempty rollback journal: {journal}; do not delete it.")


def graph_stats(ids, edges):
    adj = {i: set() for i in ids}
    for a, b in edges:
        require(a in adj and b in adj and a < b, "Invalid pair ID")
        adj[a].add(b)
        adj[b].add(a)
    isolated = sorted(i for i in adj if not adj[i])
    seen = set()
    sizes = []
    for i in adj:
        if i in seen:
            continue
        queue = [i]
        seen.add(i)
        n = 0
        while queue:
            a = queue.pop()
            n += 1
            for b in adj[a] - seen:
                seen.add(b)
                queue.append(b)
        sizes.append(n)
    return sorted(sizes, reverse=True), isolated


def compatibility(out):
    # Both logs are collected by running help only, never the mapper itself.
    help_path = out / "colmap_help.txt"
    mapper_path = out / "mapper_help.txt"
    banner = help_path.read_text(encoding="utf-8-sig", errors="replace")
    mapper = mapper_path.read_text(encoding="utf-8-sig", errors="replace")
    version = next((s.strip() for s in banner.splitlines()
                    if re.search(r"COLMAP\s+4\.2\.1\b", s)), "")
    require(version, "CLI help does not establish COLMAP 4.2.1")
    require(pc.__version__ == "4.2.1", f"Unexpected PyCOLMAP: {pc.__version__}")
    options = {}
    for line in mapper.splitlines():
        m = re.match(r"\s*--([\w.]+)(?:\s|=|$)", line)
        if m:
            options[m.group(1)] = line.strip()
    for flag in ("database_path", "image_path", "output_path", "Mapper.min_num_matches"):
        require(flag in options, f"Missing expected mapper option: --{flag}")
    focus = ("min_num_matches", "multiple_models", "min_model_size",
             "max_num_models", "num_threads", "random_seed", "init_",
             "abs_pose_", "filter_", "ba_refine_", "ba_use_gpu", "ba_gpu",
             "ba_backend", "extract_colors", "ignore_two_view_tracks",
             "ignore_watermarks", "snapshot", "fix_existing")
    selected = [line for key, line in options.items() if any(s in key for s in focus)]
    print("CLI:", version)
    print("PyCOLMAP:", pc.__version__, "| CUDA:", pc.has_cuda)
    print("===== MAPPER OPTIONS (installed CLI) =====")
    for line in selected:
        print(line)
    return {"cli_banner": version, "pycolmap": pc.__version__,
            "pycolmap_has_cuda": bool(pc.has_cuda), "option_count": len(options),
            "options": options, "focus_options": selected,
            "colmap_help_sha256": sha(help_path), "mapper_help_sha256": sha(mapper_path)}


def verify_inventory(pre):
    files = read_json(checked(PRE / "image_inventory.json",
                              pre["output_sha256"]["image_inventory.json"]))
    require(len(files) == 96, "Unexpected image inventory size")
    require(Counter(r["ring"] for r in files) == {"bottom": 35, "mid": 33, "top": 28},
            "Image ring distribution changed")
    by_id = {r["project_image_id"]: r for r in files}
    require(len(by_id) == 96, "Duplicate project image ID")
    require(len({r["working_name"].casefold() for r in files}) == 96,
            "Case-insensitive image-name collision")
    result = {}
    for i, project_id in enumerate(sorted(by_id), 1):
        r = dict(by_id[project_id])
        p = checked(ROOT / r["png_path"], r["png_sha256"])
        require((IMAGE_ROOT / r["working_name"]).resolve() == p and
                p.is_relative_to(IMAGE_ROOT.resolve()),
                f"Wrong mapper image path: {r['working_name']}")
        require(p.relative_to(IMAGE_ROOT.resolve()).as_posix() == r["working_name"],
                f"Wrong image name convention: {r['working_name']}")
        with Image.open(p) as im:
            require(im.format == "PNG" and im.size == (r["width"], r["height"]),
                    f"Unexpected image format or size: {p}")
            im.load()
        result[i] = r
    print("96 image paths, PNG hashes, dimensions and decoding: PASS", flush=True)
    print("Sample mapper-relative image name:", result[1]["working_name"])
    return result


def verify_database(group, inventory, full, audit, out):
    path = FULL / (group + ".sqlite")
    pin = DB_PINS[group]
    check_wal(path)
    checked(path, pin)
    require(full["groups"][group]["sha256"] == full["output_sha256"][path.name]
            == audit["groups"][group]["database_sha256"] == pin,
            f"Inconsistent database provenance: {group}")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1",
                                 uri=True)) as c:
        require(c.execute("PRAGMA integrity_check").fetchall() == [("ok",)],
                f"SQLite integrity failure: {group}")
        require(not c.execute("PRAGMA foreign_key_check").fetchall(), "Foreign key failure")
        images = c.execute("SELECT image_id,name,camera_id FROM images ORDER BY image_id").fetchall()
        require(images == [(i, r["working_name"], i) for i, r in inventory.items()],
                f"Mapper image identity differs: {group}")
        cameras = c.execute("SELECT camera_id,width,height,prior_focal_length FROM cameras ORDER BY camera_id").fetchall()
        require(cameras == [(i, r["width"], r["height"], 0) for i, r in inventory.items()],
                f"Camera/image grid or focal prior differs: {group}")
        for table in ("rigs", "frames", "frame_data", "keypoints"):
            require(c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 96,
                    f"Invalid {table} coverage")
        for table in ("descriptors", "matches", "pose_priors"):
            require(c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0,
                    f"Unexpected records in {table}")
        keypoints = c.execute("SELECT SUM(rows) FROM keypoints").fetchone()[0]
        geom = c.execute("SELECT pair_id,rows,cols,config FROM two_view_geometries").fetchall()
    require(all(n >= MIN_MATCHES and cols == 2 and config == 3
                for _, n, cols, config in geom), f"Unexpected geometry configuration/support: {group}")
    pairs = {divmod(pid, MAX_ID): n for pid, n, _, _ in geom}
    require(len(pairs) == len(geom), "Duplicate pair")
    sizes, isolated = graph_stats(inventory, pairs)
    metrics = (keypoints, len(pairs), sum(pairs.values()), len(sizes), sizes[0], len(isolated))
    require(metrics == EXPECTED[group], f"Unexpected mapper inputs: {group}: {metrics}")

    # Exercise the installed PyCOLMAP cache on a disposable copy, not the pinned DB.
    copy = out / "cache_check_databases" / path.name
    shutil.copyfile(path, copy)
    require(sha(copy) == pin, f"Copy checksum mismatch: {group}")
    db = pc.Database.open(str(copy))
    try:
        opts = pc.DatabaseCacheOptions()
        opts.min_num_matches = MIN_MATCHES
        cache = pc.DatabaseCache.create(db, opts)
        graph = cache.correspondence_graph
        count_between = getattr(graph, "num_matches_between_images", None)
        if count_between is None:
            count_between = getattr(graph, "num_correspondences_between_images", None)
        require(count_between is not None, "Unknown correspondence graph API")
        for (a, b), n in pairs.items():
            require(count_between(a, b) == n, f"Cache lost correspondences: {group}, {a}/{b}")
        del count_between
        active_ids = sorted(i for i in inventory if i not in isolated)
        loaded_ids = [i for i in inventory if cache.exists_image(i)]
        require(cache.num_images() == len(loaded_ids) and loaded_ids == active_ids,
                f"Unexpected mapper cache inventory: {group}")
        del graph, cache
    finally:
        db.close()
    del db
    check_wal(path)
    checked(path, pin)
    counts = list(pairs.values())
    report = {"database_sha256": pin, "images": 96, "keypoints": keypoints,
              "verified_pairs": len(pairs), "verified_inliers": sum(counts),
              "component_sizes": sizes, "isolated_image_ids": isolated,
              "cache_min_num_matches": MIN_MATCHES, "cache_images": len(loaded_ids),
              "cache_image_ids": loaded_ids, "cache_pairs": len(pairs),
              "max_pair_support": max(counts),
              "pairs_with_at_least_100_inliers": sum(n >= 100 for n in counts),
              "cache_test": "PASS"}
    print(f"{group}: hash/SQL/paths/cache PASS | images=96 | cache={len(loaded_ids)} "
          f"| pairs={len(pairs)} | inliers={sum(counts)} | components={sizes} "
          f"| pairs >=100 inliers={report['pairs_with_at_least_100_inliers']}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    out = parser.parse_args().run_dir.resolve()
    require(out.parent == RUNS.resolve() and out.name.startswith("sfm-inputs-") and out.is_dir(),
            "Use a fresh runs/sfm-inputs-* directory")
    require(not (out / "summary.json").exists() and not (out / "cache_check_databases").exists(),
            "Run already used; create a new directory rather than overwriting")
    compat = compatibility(out)
    pre, full, audit = [read_json(checked(p / "summary.json", PINS[p])) for p in (PRE, FULL, AUDIT)]
    require(all(x["status"] == "PASS" for x in (pre, full, audit)), "Upstream status differs")
    require(audit["full_run"] == FULL.relative_to(ROOT).as_posix() and
            audit["source_summary_sha256"] == PINS[FULL] and
            full["source_preflight_sha256"] == audit["source_preflight_sha256"] == PINS[PRE],
            "Level 10 source lineage differs")
    require(audit["source_scripts"] == SOURCE, "Audit source-script pins differ")
    for rel, digest in SOURCE.items():
        check_source(rel, digest)
    check_source("scripts/verify_level10_checkpoint.py", audit["auditor_sha256"])
    print("Pinned Level 10 summaries and source scripts: PASS")
    inventory = verify_inventory(pre)
    save_json(out / "mapper_image_inventory.json",
              [{"image_id": i, **r} for i, r in inventory.items()])
    (out / "cache_check_databases").mkdir()
    groups = {g: verify_database(g, inventory, full, audit, out) for g in DB_PINS}
    # Confirm originals once more after all read and copy operations.
    for group, pin in DB_PINS.items():
        path = FULL / (group + ".sqlite")
        check_wal(path)
        checked(path, pin)
    result = {
        "status": "PASS", "stage": "11.1", "object": "Buddha-S01",
        "image_root": IMAGE_ROOT.relative_to(ROOT).as_posix(),
        "source_summaries": {p.relative_to(ROOT).as_posix(): h for p, h in PINS.items()},
        "source_scripts": SOURCE,
        "verifier_sha256": sha(Path(__file__)),
        "compatibility": compat,
        "groups": groups,
        "output_sha256": {p.name: sha(p) for p in out.iterdir() if p.is_file()},
        "limitations": [
            "CLI help and PyCOLMAP cache tested; actual CLI mapping not yet run.",
            "Input hashes establish equality with the previously audited snapshot.",
            "No calibration, pose, triangulation, mask visual approval or reconstruction quality established.",
            "Pairs with >=100 inliers are support diagnostics only, not verified initialization candidates.",
        ],
    }
    save_json(out / "summary.json", result)
    print("===== LEVEL 11.1 PREFLIGHT: PASS =====")
    print("Run:", out.relative_to(ROOT).as_posix())
    print("Summary SHA256:", sha(out / "summary.json"))
    print("Original database hashes unchanged. No SfM performed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("===== LEVEL 11.1 PREFLIGHT: FAIL =====", file=sys.stderr)
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        raise
