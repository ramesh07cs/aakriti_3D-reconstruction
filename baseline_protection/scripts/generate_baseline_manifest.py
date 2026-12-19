"""Phase 1A: SHA-256 baseline manifest generator (read-only on the protected tree).

Walks the project root, streams every file through SHA-256 and writes a manifest
under baseline_protection/manifests/<label>-<timestamp>/ . Excluded: .git, .venv,
__pycache__, and the baseline_protection directory itself. Nothing in the protected
tree is modified. Uses only the standard library.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

CHUNK = 8 * 1024 * 1024
EXCLUDED_DIRS = {".git", ".venv", "__pycache__", "baseline_protection"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(CHUNK)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def walk(root):
    """Deterministic walk; yields (relative posix path, absolute path)."""
    stack = [Path(root)]
    while stack:
        current = stack.pop()
        with os.scandir(current) as it:
            entries = sorted(it, key=lambda e: e.name)
        dirs = []
        for e in entries:
            if e.is_symlink():
                continue
            if e.is_dir(follow_symlinks=False):
                if e.name not in EXCLUDED_DIRS:
                    dirs.append(Path(e.path))
            elif e.is_file(follow_symlinks=False):
                yield Path(e.path).relative_to(root).as_posix(), Path(e.path)
        stack.extend(reversed(dirs))


def git(root, *args):
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True,
                              text=True, check=False).stdout
    except OSError as exc:
        return f"git unavailable: {exc}\n"


def group_of(rel):
    return rel.split("/", 1)[0] if "/" in rel else "(root files)"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    p.add_argument("--label", default="buddha-baseline")
    p.add_argument("--out-base", default=None)
    args = p.parse_args()
    root = Path(args.root).resolve()
    base = Path(args.out_base) if args.out_base else root / "baseline_protection" / "manifests"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = base / f"{args.label}-{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    git_text = (
        "HEAD: " + git(root, "rev-parse", "HEAD")
        + "branch: " + git(root, "rev-parse", "--abbrev-ref", "HEAD")
        + "\n--- git log -5 ---\n" + git(root, "log", "-5", "--format=%H %ad %s", "--date=iso")
        + "\n--- git status --porcelain (untracked shown) ---\n" + git(root, "status", "--porcelain")
        + "\n--- git status --short --ignored (top level) ---\n" + git(root, "status", "--short", "--ignored")
    )
    (out / "git_state.txt").write_text(git_text, encoding="utf-8")
    tracked = git(root, "ls-files")
    (out / "tracked_inventory.txt").write_text(tracked, encoding="utf-8")

    groups = {}
    total_files = 0
    total_bytes = 0
    with open(out / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sha256", "size_bytes", "relative_path"])
        for rel, absolute in walk(root):
            size = absolute.stat().st_size
            w.writerow([sha256_file(absolute), size, rel])
            g = groups.setdefault(group_of(rel), [0, 0])
            g[0] += 1
            g[1] += size
            total_files += 1
            total_bytes += size

    summary = {
        "label": args.label,
        "created": datetime.now().isoformat(timespec="seconds"),
        "root": str(root),
        "hash_algorithm": "SHA-256 (streamed, %d-byte chunks)" % CHUNK,
        "excluded_directories": sorted(EXCLUDED_DIRS),
        "symlinks": "skipped",
        "protected_files": total_files,
        "protected_bytes": total_bytes,
        "groups": {k: {"files": v[0], "bytes": v[1]} for k, v in sorted(groups.items())},
        "git_head": git(root, "rev-parse", "HEAD").strip(),
        "git_tracked_files": len([x for x in tracked.splitlines() if x]),
        "manifest_sha256": sha256_file(out / "manifest.csv"),
        "git_state_sha256": sha256_file(out / "git_state.txt"),
        "tracked_inventory_sha256": sha256_file(out / "tracked_inventory.txt"),
        "generator_sha256": sha256_file(Path(__file__)),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("manifest:", out)
    print("files:", total_files, "bytes:", total_bytes)


if __name__ == "__main__":
    main()
