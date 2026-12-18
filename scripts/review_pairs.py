"""Compare every unordered pair in one processed run. All output is review-only."""
import argparse
import csv
import hashlib
import json
import sys
import zipfile
from collections import Counter
from datetime import datetime
from itertools import combinations
from math import comb
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import PIL
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aakriti.similarity import difference_hash, hamming_distance


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(run_id, side, take):
    cfg = read_json(ROOT / "config.json")
    reports = (ROOT / cfg["report_folder"]).resolve()
    if ROOT not in reports.parents or any(reports.is_relative_to((ROOT / cfg[k]).resolve())
                                          for k in ("raw_folder", "processed_folder")):
        raise ValueError("Check report folder")
    if Path(run_id).name != run_id or not run_id.startswith("preprocessing-"):
        raise ValueError("Provide a preprocessing run ID")
    folder = reports / run_id
    summary = read_json(folder / "preprocessing_summary.json")
    manifest = folder / "preprocessing_manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not (summary["status"] == "PASS" and summary["run_id"] == run_id
            and len(rows) == summary["verified_pngs"] == summary["planned"] >= 2
            and Counter(r["ring"] for r in rows) == summary["by_ring"]):
        raise ValueError("Incomplete or mismatched preprocessing run")
    base = (ROOT / cfg["processed_folder"] / run_id).resolve()
    if ROOT not in base.parents or base != (ROOT / summary["output_directory"]).resolve():
        raise ValueError("Check processed folder")

    # Reproduce the contact sheet order within each ring.
    items, paths, thumbs, codes = [], {}, {}, {}
    counts = Counter()
    for r in sorted(rows, key=lambda x: (x["ring"], Path(x["source_relative_path"]).name)):
        ring = r["ring"]
        path = (ROOT / r["output_relative_path"]).resolve()
        if (path.parent != base / summary["object"] / ring or base not in path.parents
                or path in paths.values() or r["pixel_verification"] != "True"
                or digest(path) != r["output_sha256"]):
            raise ValueError(f"Unexpected or changed file: {path}")
        counts[ring] += 1
        key = f"{ring.upper()}-{counts[ring]:03d}"
        paths[key] = path
        with Image.open(path) as im:
            codes[key] = difference_hash(im, side)
            im.thumbnail((180, 210), Image.Resampling.LANCZOS)
            thumbs[key] = im.convert("RGB")
        items.append(dict(preview_id=key, ring=ring, path=r["output_relative_path"],
                          sha256=r["output_sha256"], dhash_hex=format(codes[key], "x")))
        if len(items) % 10 == 0:
            print("Hashed", len(items), "of", len(rows))

    pairs = []
    for a, b in combinations(items, 2):
        left, right = a["preview_id"], b["preview_id"]
        distance = hamming_distance(codes[left], codes[right])
        pairs.append(dict(left=left, right=right, ring_a=a["ring"], ring_b=b["ring"],
                          hamming_bits=distance, differing_fraction=distance / (side * side)))
    pairs.sort(key=lambda p: (p["hamming_bits"], p["left"], p["right"]))
    if len(pairs) != comb(len(rows), 2):
        raise RuntimeError("Pair count mismatch")
    chosen = []
    for ring in sorted(counts):
        group = [p for p in pairs if p["ring_a"] == p["ring_b"] == ring]
        chosen.extend(group[:take])
    if not chosen:
        raise ValueError("At least two images from one ring are needed")
    out = reports / datetime.now().strftime("similarity-%Y%m%d-%H%M%S-%f")
    out.mkdir(exist_ok=False)
    save_rows(out / "hashes.csv", items)
    save_rows(out / "all_pairs.csv", pairs)
    save_rows(out / "review_pairs.csv", chosen)
    board = Image.new("RGB", (400 * take, 270 * len(counts)), "#162631")
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=16)
    for y, ring in enumerate(sorted(counts)):
        for x, pair in enumerate(p for p in chosen if p["ring_a"] == ring):
            x0, y0 = 400*x, 270*y
            draw.text((x0+10,y0+5), f"Hamming distance: {pair['hamming_bits']} / {side*side}",
                      font=font, fill="#7CE1C5")
            for j, key in enumerate((pair["left"], pair["right"])):
                im = thumbs[key]
                board.paste(im, (x0+190*j+100-im.width//2, y0+30+(210-im.height)//2))
                draw.text((x0+190*j+20,y0+243),key,font=font,fill="white")
    board.save(out / "review.jpg", quality=94)
    info = dict(preprocessing_run=run_id, manifest_sha256=digest(manifest), images=len(items),
                rings=dict(counts), pairs=len(pairs), within_ring=sum(comb(n,2) for n in counts.values()),
                method="horizontal dHash, whole image", hash_bits=side*side, examples_per_ring=take,
                review_pairs=len(chosen), automatic_exclusions=0, pillow=PIL.__version__, numpy=np.__version__)
    (out / "summary.json").write_text(json.dumps(info,indent=2), encoding="utf-8")
    archive = out / "similarity_reports.zip"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("hashes.csv","all_pairs.csv","review_pairs.csv","review.jpg","summary.json"):
            z.write(out / name, name)
    print(json.dumps(info, indent=2))
    print("Upload:", archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--side", type=int, choices=[8, 16, 32], default=16)
    parser.add_argument("--take", type=int, choices=range(1, 7), default=3)
    args = parser.parse_args()
    run(args.run, args.side, args.take)
