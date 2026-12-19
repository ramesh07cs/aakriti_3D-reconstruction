"""Phase 1A: independent baseline integrity verifier (read-only).

Re-hashes every file listed in a baseline manifest and compares it with the recorded
SHA-256 and size, checks the manifest files against summary.json, and reports files
that are missing, modified, or newly added inside the protected tree. It does not
import the generator. Exit code 0 only if nothing is missing or modified.
Newly added files are reported (not a failure) unless --strict-added is given.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

CHUNK = 8 * 1024 * 1024
EXCLUDED_DIRS = {".git", ".venv", "__pycache__", "baseline_protection"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest_dir")
    p.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    p.add_argument("--strict-added", action="store_true")
    args = p.parse_args()
    root = Path(args.root).resolve()
    mdir = Path(args.manifest_dir).resolve()
    summary = json.loads((mdir / "summary.json").read_text(encoding="utf-8"))

    problems = []
    for name, key in (("manifest.csv", "manifest_sha256"), ("git_state.txt", "git_state_sha256"),
                      ("tracked_inventory.txt", "tracked_inventory_sha256")):
        if sha256_file(mdir / name) != summary[key]:
            problems.append(f"manifest file altered: {name}")

    missing, modified, size_changed = [], [], []
    count, total = 0, 0
    recorded = set()
    with open(mdir / "manifest.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rel = row["relative_path"]
            recorded.add(rel)
            path = root / rel
            if not path.is_file():
                missing.append(rel)
                continue
            size = path.stat().st_size
            if size != int(row["size_bytes"]):
                size_changed.append(rel)
            if sha256_file(path) != row["sha256"]:
                modified.append(rel)
            count += 1
            total += size

    added = sorted(present_files(root) - recorded)
    expected_files = summary["protected_files"]
    ok = not (problems or missing or modified or size_changed or len(recorded) != expected_files
              or (args.strict_added and added))
    result = {
        "verified_at": datetime.now().isoformat(timespec="seconds"),
        "manifest": str(mdir),
        "status": "PASS" if ok else "FAIL",
        "recorded_files": len(recorded),
        "expected_files": expected_files,
        "files_rehashed": count,
        "bytes_rehashed": total,
        "missing": missing,
        "modified": modified,
        "size_changed": size_changed,
        "manifest_problems": problems,
        "added_unprotected_files": added,
        "verifier_sha256": sha256_file(Path(__file__)),
    }
    out = mdir / ("verification-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".json")
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("status:", result["status"], "| rehashed:", count, "of", len(recorded),
          "| missing:", len(missing), "| modified:", len(modified),
          "| added:", len(added))
    print("report:", out)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
