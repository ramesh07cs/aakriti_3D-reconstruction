"""Level 9.3: same 16 diagnostic pairs as Level 8.2, with real branch decisions.

Read pinned artifacts; export separate baseline and hybrid inliers, audit index
mapping and readback; never edit source runs, masks, photos or COLMAP databases.
No new geometry fitting, no union/intersection, no threshold tuning.
"""
import argparse
import csv
import itertools
import json
import math
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

import verify_level8_inputs as v
import verify_level8_checkpoint as a8
import test_level9_selector as design

ROOT = v.ROOT
from aakriti.selector import (BRANCHES, build_layout, evaluate_branch, load_config,
                              select_pair, selected_geometry)

DESIGN = "runs/selector-design-20261218-204219-076432"
DESIGN_SHA = "f4f6e5fb75edf2bc161b5ec1b8a08938b82f5a99154e9a733f24cfebce10cce3"
FULL, PILOT = a8.FULL, a8.PILOT
RUNS = {"sift": v.SIFT, "lightglue": v.SP}
CONFIG = design.CONFIG


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def csv_write(path, rows):
    check(bool(rows), "Empty table: " + str(path))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def same_arrays(a, b, label):
    check(set(a) == set(b), label + ": different array names")
    for k in a:
        check(a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]),
              label + ": array differs " + k)


def save_npz(path, payload):
    check(not path.exists(), "Refusing to overwrite " + str(path))
    np.savez_compressed(path, **payload)
    same_arrays(payload, npz(path), str(path))


def scalar_string(a, key):
    x = a[key]
    check(x.size == 1, "Not scalar: " + key)
    return str(x.item())


class Pins:
    """A consumed data file must match the independently pinned 9.1 hash map."""
    def __init__(self, known):
        self.known = known
        self.used = {}

    def get(self, rel, expected=None):
        check(rel in self.known, "Missing Level 9.1 data pin: " + rel)
        digest = self.known[rel]
        check(expected is None or expected == digest, "Conflicting source hash: " + rel)
        p = v.verified(ROOT, rel, digest)
        self.used[rel] = digest
        return p

    def recheck(self):
        for rel, digest in self.used.items():
            v.verified(ROOT, rel, digest)


def inputs_for_pilot():
    cfg = load_config(CONFIG)
    analysis = design.verify_analysis(cfg)  # hashes 9.1 summary and eight outputs
    dpath = v.verified(ROOT, DESIGN + "/summary.json", DESIGN_SHA)
    d = json.loads(dpath.read_text(encoding="utf-8-sig"))
    checks = dict(status="PASS", stage="9.2", analysis_run=design.ANALYSIS,
                  analysis_summary_sha256=design.ANALYSIS_SHA, source_full_run=FULL,
                  source_full_summary_sha256=design.FULL_SHA,
                  policy_version=cfg["policy_version"], synthetic_checks_passed=50,
                  real_data_decisions="NOT_RUN", real_correspondence_exports="NOT_RUN",
                  recovery_pairs_preserved=3626, supported_strategies=cfg["enabled_strategies"],
                  deferred_strategies=cfg["deferred_strategies"], acceptance_gates=cfg["gates"],
                  scoring=cfg["scoring"], analysis_output_sha256=analysis["output_sha256"])
    for k, val in checks.items():
        check(d.get(k) == val, "Level 9.2 design summary mismatch: " + k)
    check(len(d["synthetic_checks"]) == len(set(d["synthetic_checks"])) == 50,
          "Synthetic checkpoint test list mismatch")
    for path, key in ((CONFIG, "config_sha256"),
                      (ROOT / "src/aakriti/selector.py", "selector_module_sha256"),
                      (Path(design.__file__), "test_script_sha256")):
        check(v.sha(path) == d[key], "Level 9.2 source changed: " + str(path))
    check(d["output_sha256"] == {"selector_config.json": d["config_sha256"]},
          "Level 9.2 design output mismatch")
    v.verified(ROOT, DESIGN + "/selector_config.json", d["config_sha256"])
    source = v.js(design.ANALYSIS + "/source_hashes.json")
    pins = Pins(source["data"])
    check(len(pins.known) == analysis["verified_data_files"] == 4155, "9.1 pin count mismatch")

    # Read verified data outputs and compare the pilot records to the full records.
    for run in (FULL, PILOT):
        p = pins.get(run + "/summary.json")
        summary = json.loads(p.read_text(encoding="utf-8-sig"))
        check(summary["status"] == "PASS" and summary["pair_acceptance"] == "NOT_ASSESSED",
              "Unexpected Level 8 summary")
        check(set(summary["output_sha256"]) == a8.FILES, "Incomplete Level 8 outputs")
        for name, digest in summary["output_sha256"].items():
            pins.get(run + "/" + name, digest)
    fs, ps = v.js(FULL + "/summary.json"), v.js(PILOT + "/summary.json")
    check(fs["stage"] == "8.3" and fs["mode"] == "full" and fs["pilot_run"] == PILOT
          and ps["stage"] == "8.2" and ps["mode"] == "pilot", "Incorrect pilot/full lineage")
    schema = v.js(FULL + "/feature_schema.json")
    check(len(schema["fields"]) == 215, "Unexpected feature schema")
    branch = v.index(v.js(FULL + "/branch_features.json"), lambda r: (r["branch"], r["pair_id"]))
    paired = v.index(v.js(FULL + "/paired_features.json"), lambda r: r["pair_id"])
    pb = v.index(v.js(PILOT + "/branch_features.json"), lambda r: (r["branch"], r["pair_id"]))
    pp = v.index(v.js(PILOT + "/paired_features.json"), lambda r: r["pair_id"])
    check((len(branch), len(paired), len(pb), len(pp)) == (1868, 934, 32, 16), "Table counts")
    for key, row in pb.items():
        a8.same(branch[key], row, "Level 8 pilot/full branch")
        a8.schema_check(row, schema)
    for pid, row in pp.items():
        a8.same(paired[pid], row, "Level 8 pilot/full pair")
        a8.same(row, a8.pair_expected(pb["sift", pid], pb["lightglue", pid], schema),
                "Level 8 paired features")
        check(len(row) == 410, "Paired schema width")
    for rel in (v.INPUT, v.CAND + "/candidate_pairs.csv", v.CAND + "/recovery_pairs.csv",
                v.GEOM + "/geometry_manifest.csv", v.MATCH + "/sift/match_manifest.csv",
                v.MATCH + "/lightglue/match_manifest.csv", v.SIFT + "/feature_manifest.csv",
                v.SP + "/feature_manifest.csv"):
        pins.get(rel, v.PINS[rel])
    images = v.index(v.rows(v.INPUT), lambda r: r["image_id"])
    candidates = v.index(v.rows(v.CAND + "/candidate_pairs.csv"), v.pair)
    recovery = v.index(v.rows(v.CAND + "/recovery_pairs.csv"), v.pair)
    check((len(images), len(candidates), len(recovery)) == (96, 934, 3626)
          and not set(candidates) & set(recovery)
          and set(candidates) | set(recovery) == set(itertools.combinations(sorted(images), 2)),
          "Candidate/recovery partition mismatch")
    ids = {v.pid(p): p for p in candidates}
    check(set(branch) == {(b, pid) for b in BRANCHES for pid in ids}
          and set(paired) == set(ids), "Full record coverage mismatch")
    selected = v.index(v.rows(PILOT + "/selected_pairs.csv"), lambda r: r["pair_id"])
    check(set(selected) == set(pp) and set(pb) == {(b, pid) for b in BRANCHES for pid in selected},
          "Pilot coverage mismatch")

    manifest = {b: v.index(v.rows(RUNS[b] + "/feature_manifest.csv"), lambda r: r["image_id"])
                for b in BRANCHES}
    matching = {b: v.index(v.rows(v.MATCH + "/" + b + "/match_manifest.csv"), v.pair)
                for b in BRANCHES}
    geometry = v.index(v.rows(v.GEOM + "/geometry_manifest.csv"), lambda r: (r["branch"], r["pair_id"]))
    check(set(geometry) == set(branch) and all(set(m) == set(candidates) for m in matching.values())
          and all(set(m) == set(images) for m in manifest.values()), "Manifest coverage mismatch")

    layouts, layout_rows = {}, []
    endpoints = sorted({i for pid in selected for i in ids[pid]})
    for image_id in endpoints:
        xy = {}
        inp = images[image_id]
        entry = dict(image_id=image_id, ring=inp["ring"], width=int(inp["width"]), height=int(inp["height"]))
        for b in BRANCHES:
            f = manifest[b][image_id]
            rel = RUNS[b] + "/" + f["feature_file"] if b == "sift" else f["feature_path"]
            p = pins.get(rel, f["feature_sha256"])
            with np.load(p, allow_pickle=False) as z:
                coords = z["xy"]
            check(len(coords) == int(f["retained"]), "Feature count mismatch")
            v.pixels(coords, entry["width"], entry["height"])
            xy[b] = coords
            entry.update({b + "_feature_path": rel, b + "_feature_sha256": f["feature_sha256"],
                          b + "_count": len(coords)})
        layout = build_layout(image_id, xy["sift"], xy["lightglue"])
        layouts[image_id] = layout
        entry.update(sift_offset=0, lightglue_offset=layout.sift_count, unified_count=len(layout.xy))
        layout_rows.append(entry)
    print(f"Pinned 9.1/9.2, Level 8 tables and manifests: PASS; {len(endpoints)} pilot images", flush=True)
    return cfg, pins, selected, ids, candidates, pb, layouts, layout_rows, matching, geometry


def audit_geometry(row, branch, g, m, la, lb):
    """Cross-check archived inlier support, original native coordinates, model and residuals."""
    check(set(m) == v.MATCH_KEYS[branch] and set(g) == v.GEO_KEYS, "Archive schema differs")
    check(all(np.array_equal(m[k], g[k]) for k in v.BASE), "Matching/geometry lineage differs")
    check(scalar_string(g, "image_id_a") == la.image_id and scalar_string(g, "image_id_b") == lb.image_id,
          "Geometry image order differs")
    raw = g["matches"]
    check(raw.ndim == 2 and raw.shape[1] == 2 and raw.dtype.kind in "iu", "Invalid raw index array")
    n = len(raw)
    for j, (side, layout) in enumerate((("a", la), ("b", lb))):
        off, count = layout.bounds(branch)
        check(np.all(raw[:, j] >= 0) and np.all(raw[:, j] < count), "Native index out of bounds")
        check(np.array_equal(layout.xy[raw[:, j].astype(np.int64) + off], g["xy_" + side]),
              "Native coordinate mismatch")
        check(row["features_" + side] == count, "Feature count inconsistent")
    k, mask, res = g["estimation_indices"], g["inlier_mask"], g["sampson_px"]
    check(k.ndim == 1 and k.dtype.kind in "iu" and len(np.unique(k)) == len(k)
          and np.all(k >= 0) and np.all(k < n), "Invalid unique estimation subset")
    check(mask.shape == (n,) and mask.dtype == np.bool_ and res.shape == (n,) and res.dtype.kind == "f",
          "Invalid geometry mask/residual contract")
    check(np.array_equal(mask, np.isfinite(res) & (res >= 0) & (res <= 2)), "Common inlier mask differs")
    good = k[mask[k]]
    for key, val in (("raw_matches", n), ("unique_matches", len(k)), ("raw_inliers", int(mask.sum())),
                     ("unique_inliers", len(good))):
        check(row[key] == val, "Archived count differs: " + key)
    F = g["F"]
    check(F.shape == (3, 3) and bool(np.isfinite(F).all()) == row["f_valid"], "Model validity differs")
    if row["f_valid"]:
        sv = np.linalg.svd(F, compute_uv=False)
        check(np.isclose(np.linalg.norm(F), 1, rtol=1e-6, atol=1e-8) and sv[1] > 0 and
              sv[2]/sv[1] < 1e-6 and sv[1]/sv[0] > 1e-12, "Invalid fundamental matrix")
        for key, value in (("f_sv3_over_sv2", sv[2]/sv[1]), ("f_sv2_over_sv1", sv[1]/sv[0])):
            check(math.isclose(row[key], value, abs_tol=1e-10, rel_tol=1e-8), "F diagnostic mismatch")
        # Recompute residuals for the selected inlier subset only, not a model refit.
        x = np.column_stack((g["xy_a"][good], np.ones(len(good))))
        y = np.column_stack((g["xy_b"][good], np.ones(len(good))))
        u, w = x @ F.T, y @ F
        den = np.sum(u[:, :2]**2 + w[:, :2]**2, axis=1)
        rr = np.sqrt(np.divide(np.sum(y*u, axis=1)**2, den,
                              out=np.full(len(good), np.inf), where=den > 1e-30))
        check(np.allclose(rr, res[good], rtol=1e-7, atol=1e-8), "Stored Sampson residual differs")
    else:
        check(np.isnan(F).all() and np.isnan(res).all() and not len(good), "Invalid absent model")
    for key, q in (("median", 50), ("p90", 90)):
        val = row["sampson_px_unique_inlier_" + key]
        check((len(good) == 0 and val is None) or (len(good) > 0 and val is not None and
              math.isclose(val, float(np.percentile(res[good], q)), rel_tol=1e-8, abs_tol=1e-10)),
              "Inlier residual quantile mismatch")
    return good


def mapped_export(branch, g, la, lb, good):
    payload = selected_geometry(branch, g, la, lb)
    again = selected_geometry(branch, g, la, lb)
    same_arrays(payload, again, "Repeat mapping")
    native = g["matches"][good]
    offsets = np.array([la.bounds(branch)[0], lb.bounds(branch)[0]], dtype=np.uint64)
    expected = native.astype(np.uint64) + offsets
    check(np.array_equal(payload["original_rows"], good)
          and np.array_equal(payload["native_matches"], native)
          and np.array_equal(payload["unified_matches"], expected)
          and np.array_equal(payload["xy_a"], g["xy_a"][good])
          and np.array_equal(payload["xy_b"], g["xy_b"][good])
          and np.array_equal(payload["sampson_px"], g["sampson_px"][good])
          and np.array_equal(payload["F"], g["F"]), "Independent export comparison failed")
    return payload


def archive_payload(payload, decision, branch, index_space):
    # Explicit active matches array; native and unified diagnostic arrays are retained.
    return dict(**payload, matches=payload["native_matches"] if index_space == "native" else payload["unified_matches"],
                pair_id=np.array(decision["pair_id"]), image_id_a=np.array(decision["image_id_a"]),
                image_id_b=np.array(decision["image_id_b"]), branch=np.array(branch),
                index_space=np.array(index_space), coordinate_convention=np.array("working_image_xy"))


def main():
    cfg, pins, selected, ids, candidates, pb, layouts, layout_rows, matching, geometry = inputs_for_pilot()
    out = ROOT / "runs" / ("selector-pilot-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(exist_ok=False)
    for dirname in ("layouts", "sift_baseline", "learned_baseline", "hybrid"):
        (out / dirname).mkdir()
    (out / "selector_config.json").write_bytes(CONFIG.read_bytes())
    for entry in layout_rows:
        la = layouts[entry["image_id"]]
        # Fixed image layouts use original detector order; no per-pair remapping.
        rel = "layouts/" + la.image_id + ".npz"
        check(Path(rel).name == la.image_id + ".npz" and "/" not in la.image_id and
              "\\" not in la.image_id, "Unsafe image id")
        save_npz(out / rel, dict(image_id=np.array(la.image_id), xy=la.xy,
                                sift_count=np.array(la.sift_count, dtype=np.int64),
                                lightglue_count=np.array(la.learned_count, dtype=np.int64)))
        entry.update(archive=rel, archive_sha256=v.sha(out / rel))
    csv_write(out / "layout_manifest.csv", layout_rows)
    decisions, flat, exports = [], [], []
    eligibility = Counter()
    reject_reasons = {b: Counter() for b in BRANCHES}
    warning_counts = {b: Counter() for b in BRANCHES}
    for j, pid in enumerate(sorted(selected), 1):
        pair = ids[pid]
        c, s = candidates[pair], selected[pid]
        check(all(s[k] == c[k] for k in ("image_id_a", "image_id_b", "preview_id_a", "preview_id_b"))
              and bool(s["reason"]), "Diagnostic selection context mismatch")
        rows = {b: pb[b, pid] for b in BRANCHES}
        d = select_pair(rows["sift"], rows["lightglue"], cfg)
        check(d == select_pair(rows["sift"], rows["lightglue"], cfg), "Non-deterministic decision")
        check((d["image_id_a"], d["image_id_b"]) == pair, "Pair identity mismatch")
        d.update(pilot_case=s["reason"], ring_pair=c["ring_pair"])
        la, lb = (layouts[i] for i in pair)
        payloads = {}
        for b in BRANCHES:
            row, ev = rows[b], d[b]
            check(ev == evaluate_branch(row, cfg), "Baseline and hybrid eligibility differ")
            g, m = geometry[b, pid], matching[b][pair]
            mp = pins.get(v.MATCH + "/" + m["archive"], m["archive_sha256"])
            gp = pins.get(v.GEOM + "/" + g["archive"], g["archive_sha256"])
            check(g["source_sha256"] == m["archive_sha256"]
                  and row["matching_archive"] == mp.relative_to(ROOT).as_posix()
                  and row["geometry_archive"] == gp.relative_to(ROOT).as_posix()
                  and row["matching_archive_sha256"] == m["archive_sha256"]
                  and row["geometry_archive_sha256"] == g["archive_sha256"]
                  and row["matching_status"] == m["status"] and row["estimation_status"] == g["status"],
                  "Input branch provenance differs")
            for side, layout in (("a", la), ("b", lb)):
                # These archives were already checked against the 9.1 data pins.
                entry = next(x for x in layout_rows if x["image_id"] == layout.image_id)
                check(row["feature_path_" + side] == entry[b + "_feature_path"] and
                      row["feature_sha256_" + side] == entry[b + "_feature_sha256"],
                      "Feature provenance differs")
            ga, ma = npz(gp), npz(mp)
            good = audit_geometry(row, b, ga, ma, la, lb)
            reject_reasons[b].update(ev["rejection_reasons"])
            warning_counts[b].update(ev["diagnostic_warnings"])
            if ev["eligible"]:
                eligibility[b] += 1
                payloads[b] = mapped_export(b, ga, la, lb, good)

        def export(group, b, space):
            rel = group + "/" + pid + ".npz"
            arrays = archive_payload(payloads[b], d, b, space)
            save_npz(out / rel, arrays)
            exports.append(dict(group=group, pair_id=pid, image_id_a=pair[0], image_id_b=pair[1],
                                branch=b, index_space=space, unique_inliers=len(arrays["matches"]),
                                archive=rel, archive_sha256=v.sha(out / rel),
                                source_geometry_sha256=rows[b]["geometry_archive_sha256"]))
            return rel

        baseline_rel = {b: export("sift_baseline" if b == "sift" else "learned_baseline", b, "native")
                        if b in payloads else None for b in BRANCHES}
        chosen = d["selected_branch"]
        check((chosen is None) == (not payloads), "Invalid rejection")
        check(chosen is None or chosen in payloads, "Selected ineligible branch")
        hybrid_rel = export("hybrid", chosen, "unified") if chosen else None
        d.update(baseline_archives=baseline_rel, hybrid_archive=hybrid_rel,
                 selected_unique_inliers=len(payloads[chosen]["native_matches"]) if chosen else 0)
        decisions.append(d)
        row = dict(pair_id=pid, image_id_a=pair[0], image_id_b=pair[1], pilot_case=s["reason"],
                   ring_pair=c["ring_pair"], strategy=d["strategy"], reason=d["reason"],
                   selected_unique_inliers=d["selected_unique_inliers"], score_gap=d["score_gap"],
                   hybrid_archive=hybrid_rel)
        for b in BRANCHES:
            ev = d[b]
            row.update({b + "_eligible": ev["eligible"], b + "_score": ev["quality_score"],
                        b + "_inliers": ev["inputs"]["unique_inliers"],
                        b + "_rejection_reasons": "|".join(ev["rejection_reasons"]),
                        b + "_warnings": "|".join(ev["diagnostic_warnings"])})
        flat.append(row)
        print(f"{j:2}/16 {pair[0]} / {pair[1]} | {s['reason']} | {d['strategy']} | {d['selected_unique_inliers']} inliers", flush=True)

    dump(out / "decisions.json", decisions)
    csv_write(out / "decisions.csv", flat)
    # The archive manifest can legitimately have zero accepted rows.
    if exports:
        csv_write(out / "correspondence_manifest.csv", exports)
    else:
        (out / "correspondence_manifest.csv").write_text(
            "group,pair_id,image_id_a,image_id_b,branch,index_space,unique_inliers,archive,archive_sha256,source_geometry_sha256\n",
            encoding="utf-8")
    counts = {k: sum(d["strategy"] == k for d in decisions) for k in cfg["enabled_strategies"]}
    groups = {group: {"pairs": sum(e["group"] == group for e in exports),
                      "unique_inliers": sum(e["unique_inliers"] for e in exports if e["group"] == group)}
              for group in ("sift_baseline", "learned_baseline", "hybrid")}
    check(len(decisions) == sum(counts.values()) == 16
          and groups["hybrid"]["pairs"] == counts["SIFT"] + counts["LEARNED"]
          and groups["sift_baseline"]["pairs"] == eligibility["sift"]
          and groups["learned_baseline"]["pairs"] == eligibility["lightglue"]
          and groups["hybrid"]["unique_inliers"] == sum(d["selected_unique_inliers"] for d in decisions)
          and len(exports) == sum(g["pairs"] for g in groups.values()), "Export count mismatch")
    check(groups["hybrid"]["pairs"] == sum(d["sift"]["eligible"] or d["lightglue"]["eligible"] for d in decisions),
          "Hybrid must cover exactly the eligible branch graph union")
    pins.recheck()  # prove consumed source files were unchanged
    dump(out / "source_hashes.json", pins.used)
    summary = dict(status="PASS", stage="9.3", mode="pilot", policy_version=cfg["policy_version"],
                   design_run=DESIGN, design_summary_sha256=DESIGN_SHA, analysis_run=design.ANALYSIS,
                   analysis_summary_sha256=design.ANALYSIS_SHA, source_full_run=FULL,
                   source_full_summary_sha256=design.FULL_SHA, source_pilot_run=PILOT,
                   diagnostic_pairs=16, branch_records=32, pilot_images=len(layouts),
                   recovery_pairs_preserved=3626, strategy_counts=counts, export_groups=groups,
                   rejection_reasons={b: dict(reject_reasons[b]) for b in BRANCHES},
                   diagnostic_warnings={b: dict(warning_counts[b]) for b in BRANCHES},
                   layouts_audited=len(layouts), correspondence_archives_readback=len(exports),
                   source_data_files_hash_verified_and_rechecked=len(pins.used),
                   repeated_decisions=16, source_archive_modifications=0,
                   graph_acceptance="PILOT_ONLY", calibration="PROVISIONAL_SINGLE_OBJECT_NOT_VALIDATED",
                   visual_match_review="PENDING", mask_review="PENDING", camera_poses="NOT_ESTIMATED",
                   colmap_database="NOT_CREATED", deferred_strategies=cfg["deferred_strategies"],
                   config_sha256=v.sha(CONFIG), selector_module_sha256=v.sha(ROOT/"src/aakriti/selector.py"),
                   runner_sha256=v.sha(Path(__file__)), numpy=np.__version__, python=sys.version.split()[0],
                   output_sha256={p.relative_to(out).as_posix(): v.sha(p)
                                  for p in sorted(out.rglob("*")) if p.is_file()})
    dump(out / "summary.json", summary)
    print("\n===== LEVEL 9.3 DIAGNOSTIC PILOT: PASS =====")
    print("Pairs / branch records:", len(decisions), "/", 2*len(decisions))
    print("Strategies:", json.dumps(counts))
    print("Export groups:", json.dumps(groups))
    print("Layouts / correspondence archive readbacks:", len(layouts), "/", len(exports))
    print("Rejection reasons:", json.dumps(summary["rejection_reasons"]))
    print("Diagnostic warnings:", json.dumps(summary["diagnostic_warnings"]))
    print("Source files verified and rechecked:", len(pins.used))
    print("Deterministic decision and mapping checks: PASS")
    print("Recovery pairs preserved: 3626")
    print("No database writes, camera poses, full selection or fusion performed.")
    print("Run:", out.relative_to(ROOT).as_posix())
    print("Summary SHA256:", v.sha(out / "summary.json"))


def self_test():
    """Exercise new archive audit/export/readback without real data or previous runs."""
    cfg = load_config(CONFIG)
    a = np.column_stack((np.arange(20, dtype=np.float32), np.arange(20, dtype=np.float32) % 4))
    b = a + np.array([2, 0], dtype=np.float32)
    la = build_layout("synthetic-a", a[:3] + 1, a)
    lb = build_layout("synthetic-b", b[:5] + 1, b)
    raw = np.column_stack((np.arange(20), np.arange(20))).astype(np.int64)
    base = dict(matches=raw, xy_a=a, xy_b=b, scores=np.ones(20),
                image_id_a=np.array(la.image_id), image_id_b=np.array(lb.image_id))
    m = dict(base, matches0=np.arange(20), matches1=np.arange(20),
             matching_scores0=np.ones(20), matching_scores1=np.ones(20), stop=np.array(1))
    F = np.array([[0., 0., 0.], [0., 0., -1.], [0., 1., 0.]])/np.sqrt(2.)
    g = dict(base, F=F, H=np.full((3,3), np.nan), estimation_indices=np.arange(20),
             native_inlier_mask=np.ones(20, bool), inlier_mask=np.ones(20, bool),
             sampson_px=np.zeros(20), homography_mask=np.zeros(20, bool))
    row = design.fixture("lightglue", n=20, total=20, coverage=.5, p90=0.)
    row.update(raw_matches=20, raw_inliers=20, features_a=20, features_b=20,
               f_sv3_over_sv2=0., f_sv2_over_sv1=1.)
    good = audit_geometry(row, "lightglue", g, m, la, lb)
    p = mapped_export("lightglue", g, la, lb, good)
    check(np.array_equal(p["unified_matches"], raw + [3,5]), "Offset check")
    d = select_pair(dict(design.fixture("sift"), f_valid=False, estimation_status="NO_MODEL"), row, cfg)
    check(d["strategy"] == "LEARNED", "Selection check")
    with tempfile.TemporaryDirectory() as tmp:
        for space in ("native", "unified"):
            payload = archive_payload(p, d, "lightglue", space)
            save_npz(Path(tmp) / (space + ".npz"), payload)
            check(np.array_equal(payload["matches"], raw if space == "native" else raw + [3,5]),
                  "Active index space check")
    try:
        audit_geometry(dict(row, unique_inliers=19), "lightglue", g, m, la, lb)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Count mismatch accepted")
    # Verify SIFT indices remain unchanged even with learned features in the layout.
    sa = build_layout("synthetic-a", a, a[:3])
    sb = build_layout("synthetic-b", b, b[:5])
    ms = dict(base, distance=np.ones(20), second_distance=np.ones(20)*2, ratio=np.ones(20)*.5,
              knn_indices=np.zeros((20,2), dtype=int), knn_distances=np.ones((20,2)),
              knn_ratios=np.ones(20)*.5, ratio_pass_count=np.array(20))
    sr = dict(row, branch="sift")
    sg = audit_geometry(sr, "sift", g, ms, sa, sb)
    sp = mapped_export("sift", g, sa, sb, sg)
    check(np.array_equal(sp["unified_matches"], raw), "SIFT index identity check")
    # A failed model with zero matches must be audited, but must not be exported.
    empty_base = dict(base, matches=raw[:0], xy_a=a[:0], xy_b=b[:0], scores=np.empty(0))
    em = dict(m, **empty_base)
    eg = dict(g, **empty_base)
    eg.update(F=np.full((3,3), np.nan), estimation_indices=np.empty(0, dtype=int),
              native_inlier_mask=np.empty(0, dtype=bool), inlier_mask=np.empty(0, dtype=bool),
              sampson_px=np.empty(0), homography_mask=np.empty(0, dtype=bool))
    er = dict(row, raw_matches=0, raw_inliers=0, unique_matches=0, unique_inliers=0,
              f_valid=False, estimation_status="INSUFFICIENT", unique_inlier_ratio=None,
              sampson_px_unique_inlier_median=None, sampson_px_unique_inlier_p90=None)
    check(len(audit_geometry(er, "lightglue", eg, em, la, lb)) == 0 and
          not evaluate_branch(er, cfg)["eligible"], "Zero-match rejection check")
    print("Level 9.3 synthetic archive audit, deterministic mapping and NPZ readback: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test() if args.self_test else main()
