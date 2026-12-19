"""Baseline manifest verification (separate from the frozen Phase 1A verifier).

Re-hashes every file in a frozen manifest, and classifies files not in the manifest as
*authorized additions* (explicit inventory entry, or inside a pipeline object/session
namespace) or *unauthorized additions*. Missing or modified protected files fail.
The manifest directory itself is never modified; reports go to ``--report-dir``.

CLI:
  python -m aakriti_pipeline.baseline verify  <manifest_dir> [--inventory F] [--report-dir D]
  python -m aakriti_pipeline.baseline inventory <manifest_dir> --out F [--note TEXT]
"""
import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import ID_RE, LEGACY_RUN_RE
from .fileio import read_json, sha256_file, write_json_exclusive

EXCLUDED_DIRS = {".git", ".venv", "__pycache__", "baseline_protection"}
DATA_NAMESPACE_PREFIX = "data/objects/"


def load_manifest(manifest_dir):
    """Return (rows {relative_path: (sha256, size)}, summary dict)."""
    mdir = Path(manifest_dir)
    summary = read_json(mdir / "summary.json")
    rows = {}
    with open(mdir / "manifest.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows[row["relative_path"]] = (row["sha256"], int(row["size_bytes"]))
    return rows, summary


def present_files(root):
    found = set()
    stack = [str(root)]
    while stack:
        cur = stack.pop()
        with os.scandir(cur) as it:
            for e in it:
                if e.is_symlink():
                    continue
                if e.is_dir(follow_symlinks=False):
                    if e.name not in EXCLUDED_DIRS:
                        stack.append(e.path)
                elif e.is_file(follow_symlinks=False):
                    found.add(os.path.relpath(e.path, root).replace("\\", "/"))
    return found


def in_pipeline_namespace(root, rel):
    """runs/<obj>/<sess>/... with a pipeline_state.json, or data/objects/..."""
    if rel.startswith(DATA_NAMESPACE_PREFIX):
        return True
    parts = rel.split("/")
    if len(parts) >= 5 and parts[0] == "results":  # results/<experiment>/<object>/<session>/...
        exp, obj, sess = parts[1], parts[2], parts[3]
        return (all(ID_RE.match(x) for x in (exp, obj, sess)) and not LEGACY_RUN_RE.search(obj)
                and (Path(root) / "runs" / obj / sess / "pipeline_state.json").is_file())
    if len(parts) < 4 or parts[0] != "runs":
        return False
    obj, sess = parts[1], parts[2]
    if not (ID_RE.match(obj) and ID_RE.match(sess)) or LEGACY_RUN_RE.search(obj):
        return False
    return (Path(root) / "runs" / obj / sess / "pipeline_state.json").is_file()


def verify_baseline(manifest_dir, root, inventory_path=None, report_dir=None):
    mdir = Path(manifest_dir)
    root = Path(root)
    rows, summary = load_manifest(mdir)
    problems = []
    for name, key in (("manifest.csv", "manifest_sha256"), ("git_state.txt", "git_state_sha256"),
                      ("tracked_inventory.txt", "tracked_inventory_sha256")):
        if sha256_file(mdir / name) != summary.get(key):
            problems.append(f"manifest file altered: {name}")
    if len(rows) != summary.get("protected_files"):
        problems.append(f"manifest rows {len(rows)} != summary protected_files "
                        f"{summary.get('protected_files')}")

    missing, modified, size_changed, rehashed = [], [], [], 0
    for rel, (sha, size) in rows.items():
        p = root / rel
        if not p.is_file():
            missing.append(rel)
            continue
        if p.stat().st_size != size:
            size_changed.append(rel)
        if sha256_file(p) != sha:
            modified.append(rel)
        rehashed += 1

    inventory, deletions = {}, {}
    if inventory_path:
        inv = read_json(inventory_path)
        inventory = {e["path"]: e["sha256"] for e in inv["files"]}
        deletions = {e["path"]: e for e in inv.get("authorized_deletions", [])}
    # A missing protected file is acceptable only if the inventory explicitly records its
    # deletion for exactly the manifest entry (same sha256); anything else stays a failure.
    authorized_deleted = [r for r in missing if r in deletions and deletions[r]["sha256"] == rows[r][0]]
    missing = [r for r in missing if r not in authorized_deleted]
    authorized, authorized_modified, unauthorized = [], [], []
    for rel in sorted(present_files(root) - set(rows)):
        if rel in inventory:
            (authorized if sha256_file(root / rel) == inventory[rel] else authorized_modified).append(rel)
        elif in_pipeline_namespace(root, rel):
            authorized.append(rel)
        else:
            unauthorized.append(rel)
    inventory_missing = sorted(p for p in inventory if not (root / p).is_file())

    ok = not (problems or missing or modified or size_changed or unauthorized
              or authorized_modified or inventory_missing)
    result = {
        "verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest": str(mdir), "status": "PASS" if ok else "FAIL",
        "expected_files": summary.get("protected_files"), "recorded_files": len(rows),
        "files_rehashed": rehashed, "missing": missing, "authorized_deletions": authorized_deleted,
        "modified": modified,
        "size_changed": size_changed, "manifest_problems": problems,
        "authorized_additions": authorized, "authorized_modified": authorized_modified,
        "inventory_missing": inventory_missing, "unauthorized_additions": unauthorized,
        "inventory": str(inventory_path) if inventory_path else None,
    }
    if report_dir:
        out = Path(report_dir) / ("baseline-verification-" +
                                  datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".json")
        write_json_exclusive(out, result)
        result["report"] = str(out)
    return result


def build_inventory(manifest_dir, root, out_path, note="", deletions=()):
    """Record every non-manifest file currently present (explicit, hashed, write-once)."""
    rows, _ = load_manifest(manifest_dir)
    entries = []
    for rel in sorted(present_files(root) - set(rows)):
        if in_pipeline_namespace(root, rel):
            continue
        entries.append({"path": rel, "sha256": sha256_file(Path(root) / rel),
                        "size_bytes": (Path(root) / rel).stat().st_size})
    recorded = []
    for rel, reason, by in deletions:
        if rel not in rows:
            raise ValueError(f"not a protected manifest file: {rel}")
        if (Path(root) / rel).exists():
            raise ValueError(f"cannot record deletion, file still exists: {rel}")
        recorded.append({"path": rel, "sha256": rows[rel][0], "size_bytes": rows[rel][1],
                         "reason": reason, "authorized_by": by})
    write_json_exclusive(out_path, {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest": str(manifest_dir), "note": note, "files": entries,
        "authorized_deletions": recorded})
    return entries


def main(argv=None):
    ap = argparse.ArgumentParser(prog="aakriti_pipeline.baseline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    root_default = str(Path(__file__).resolve().parents[2])
    v = sub.add_parser("verify")
    v.add_argument("manifest_dir")
    v.add_argument("--root", default=root_default)
    v.add_argument("--inventory")
    v.add_argument("--report-dir")
    i = sub.add_parser("inventory")
    i.add_argument("manifest_dir")
    i.add_argument("--root", default=root_default)
    i.add_argument("--out", required=True)
    i.add_argument("--note", default="")
    i.add_argument("--authorize-deletion", nargs=3, action="append", default=[],
                   metavar=("PATH", "REASON", "AUTHORIZED_BY"))
    a = ap.parse_args(argv)
    if a.cmd == "verify":
        r = verify_baseline(a.manifest_dir, a.root, a.inventory, a.report_dir)
        print(json.dumps({k: (len(v_) if isinstance(v_, list) else v_) for k, v_ in r.items()}, indent=2))
        return 0 if r["status"] == "PASS" else 1
    entries = build_inventory(a.manifest_dir, a.root, a.out, a.note, a.authorize_deletion)
    print(f"inventoried {len(entries)} authorized additions -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
