"""Read-only photo inventory. No external packages or network needed."""
from collections import Counter
from pathlib import Path
from datetime import datetime
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
FORMATS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic", ".heif", ".webp", ".avif", ".dng"}

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8-sig"))
    raw = ROOT / cfg["raw_folder"]
    if not raw.is_dir():
        raise SystemExit("Missing data/raw. Check the extracted project folder.")
    run = ROOT / cfg["report_folder"] / datetime.now().strftime("inventory-%Y%m%d-%H%M%S-%f")
    run.mkdir(parents=True, exist_ok=False)
    results = {}
    warnings = []
    for p in raw.iterdir():
        if p.name not in cfg["objects"]:
            warnings.append("Check unrecognized entry under raw: " + p.name)
    with (run / "files.csv").open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["object", "ring", "relative_path", "bytes", "sha256", "status", "first_copy"])
        for obj in cfg["objects"]:
            folder = raw / obj
            counts = dict.fromkeys(cfg["rings"], 0)
            first = {}
            states = Counter()
            if folder.exists():
                for f in sorted(folder.rglob("*")):
                    if not f.is_file() or f.name.startswith("._") or f.name.lower() in ("thumbs.db","desktop.ini"):
                        continue
                    rel = f.relative_to(folder)
                    ring = rel.parts[0] if len(rel.parts)>1 else ""
                    if ring == "centered":
                        ring = "mid"
                    fp = rel.as_posix()
                    key, original, size = "", "", ""
                    if ring not in counts:
                        state = "check folder"
                    elif f.suffix.lower() not in FORMATS:
                        state = "other format"
                    else:
                        try:
                            size = f.stat().st_size
                            if not size:
                                state = "empty file"
                            else:
                                key = digest(f)
                                original = first.get(key, "")
                                if original:
                                    state = "byte duplicate"
                                else:
                                    state = "unique file"
                                    first[key] = fp
                                counts[ring] += 1
                        except OSError as e:
                            state = "read failed"
                            warnings.append(obj + "/" + fp + " " + str(e))
                    states[state] += 1
                    writer.writerow([obj, ring, fp, size, key, state, original])
            results[obj] = {"files_by_ring_including_duplicates":counts, "unique_by_bytes":len(first), "states":dict(states)}
            print(obj, counts, "unique by bytes",len(first))
            if sum(counts.values()):
                for r in ("top","mid","bottom"):
                    if not counts.get(r):
                        warnings.append(obj + " has no recognized files in " + r)
            for k,v in states.items():
                if k != "unique file":
                    warnings.append(f"{obj} | {k} | {v}")
    report = {"objects":results,"warnings":warnings,"note":"Counts do not establish image validity, angular coverage, or reconstruction quality."}
    (run / "counts.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    for warning in warnings:
        print("Review:",warning)
    print("Saved",run)
if __name__ == "__main__":
    main()
