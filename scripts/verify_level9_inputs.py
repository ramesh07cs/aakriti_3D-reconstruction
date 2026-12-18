"""Aakriti Level 9.1: verify pinned Level 8 artifacts and explore measured pair quality.

Copy into Aakriti/scripts. Uses the existing NumPy/SciPy/Pillow environment and
Level 8 verification helpers. Reads, hashes and checks prior artifacts; writes
only a new timestamped run. No fitting, selector decisions, or training labels.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

import verify_level8_inputs as v
import verify_level8_checkpoint as audit

ROOT = v.ROOT
FULL = "runs/pair-quality-full-20261218-195809-989940"
PILOT = "runs/pair-quality-pilot-20261218-195535-736736"
INPUT = "runs/pair-quality-inputs-20261218-194148-051903"
AUDIT = "runs/pair-quality-audit-20261218-200827-198321/summary.json"
BRANCHES = ("sift", "lightglue")
SOURCE_PINS = {
    "scripts/verify_level8_inputs.py": "b0c01b74be458096a6c6cdf186c215e7b5b8dffa036cca341f98d8a2621d3188",
    "scripts/run_level8_pair_quality.py": "836b968e4e8768534d0c7302ce5328ca8df4484ce95018e97cbbec384da366c0",
    "src/aakriti/pair_quality.py": "cf9fd113ebc042b1e23232929a6b1c75e1f3129449ad59d3abe3b4499618e516",
    "scripts/verify_level8_checkpoint.py": "05537f57b9549cc567c627ff3c31afa1f9c297fa02cb9fc4c99e9bb1c19012be",
}
DATA_PINS = {
    FULL + "/summary.json": "688aceb711fc83cfc137586c0ace352f79f86ca95920f6e46fd69b13f81ce0b3",
    INPUT + "/summary.json": "7f180ed81dbf2d62ad5e8a5f9ff6af37b232aa2fc2207eb70ca626793d51518d",
    INPUT + "/feature_schema.json": "3b85525fadda7772b50e2ae4bb7569d6c2bfba6653322fe368726c4942786fe9",
}
EXPECTED_TOTALS = {
    "sift": dict(totals=dict(raw=34608, unique=33228, raw_inliers=20041,
                            unique_inliers=19030, native_common_disagreements=0,
                            nonfinite_residuals=4783, zero_matches=0),
                 statuses=dict(ESTIMATED=666, NO_MODEL=257, INSUFFICIENT=11)),
    "lightglue": dict(totals=dict(raw=717917, unique=717917, raw_inliers=499644,
                                unique_inliers=499644, native_common_disagreements=5,
                                nonfinite_residuals=689, zero_matches=1),
                     statuses=dict(ESTIMATED=867, NO_MODEL=16, INSUFFICIENT=51)),
}
SUPPORT_FIELD_MAP = {
    "raw": "raw_matches", "unique": "unique_matches", "raw_inliers": "raw_inliers",
    "unique_inliers": "unique_inliers", "native_common_disagreements": "native_common_disagreement_count",
    "nonfinite_residuals": "nonfinite_residual_count",
}
SUPPORT_GRID = (8, 12, 15, 20, 30, 50, 100)
# Exploratory slices only, not a policy or validated cutoff.
RATIO_GRID = (0.0, 0.10, 0.25, 0.50)
COVERAGE_GRID = (0.0, 0.10, 0.20, 0.30, 0.50)
MIN_SUPPORT = 15  # diagnostic reference inherited from Level 7

# A smaller common feature panel for correlations, without IDs or runtimes.
PANEL = (
    "unique_inliers", "unique_inlier_ratio", "sampson_px_unique_inlier_median",
    "sampson_px_unique_inlier_p90", "fg_grid_occupancy_min", "grid_occupancy_min",
    "hull_coverage_min", "bbox_coverage_min", "grid_entropy_min",
    "grid_concentration_max", "near_duplicate_fraction_max", "boundary_risk_fraction_max",
    "homography_unique_ratio", "duplicate_coordinate_fraction", "combined_similarity",
    "sharpness_min", "brightness_min", "contrast_min",
)
DERIVED = {
    "fg_grid_occupancy_min": ("fg_grid_occupancy", min),
    "grid_occupancy_min": ("grid_occupancy", min),
    "hull_coverage_min": ("hull_coverage", min),
    "bbox_coverage_min": ("bbox_coverage", min),
    "grid_entropy_min": ("grid_entropy", min),
    "grid_concentration_max": ("grid_concentration", max),
    "near_duplicate_fraction_max": ("near_duplicate_fraction", max),
    "boundary_risk_fraction_max": ("boundary_risk_fraction", max),
    "sharpness_min": ("sharpness", min),
    "brightness_min": ("brightness", min),
    "contrast_min": ("contrast", min),
}


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    check(bool(rows), f"Empty output: {path.name}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def add_derived(row):
    out = dict(row)
    for name, (base, reduce) in DERIVED.items():
        vals = [row[base + "_" + s] for s in "ab"]
        out[name] = None if any(x is None for x in vals) else reduce(vals)
    return out


def describe(values):
    # Nulls stay null. True numerical zeros are not treated as missing.
    values = list(values)
    x = np.asarray([x for x in values if x is not None], dtype=float)
    check(np.isfinite(x).all(), "Nonfinite non-null feature encountered")
    names = ("min", "p10", "p25", "median", "p75", "p90", "p95", "max")
    d = {k: None for k in names}
    if len(x):
        d = dict(zip(names, map(float, np.percentile(x, [0, 10, 25, 50, 75, 90, 95, 100]))))
    return dict(n_total=len(values), n_present=len(x), n_missing=len(values)-len(x),
                n_zero=int(np.count_nonzero(x == 0)),
                n_distinct=int(len(np.unique(x))),
                mean=float(np.mean(x)) if len(x) else None,
                std=float(np.std(x)) if len(x) else None, **d)


def rho(rows, a, b):
    pairs = [(r[a], r[b]) for r in rows if r[a] is not None and r[b] is not None]
    if len(pairs) < 3:
        return len(pairs), None
    x, y = np.asarray(pairs, dtype=float).T
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return len(pairs), None
    return len(pairs), float(np.clip(np.corrcoef(rankdata(x), rankdata(y))[0, 1], -1, 1))


def graph(nodes, edges, rings):
    """Undirected simple image graph including all isolated images; Tarjan bridges."""
    adj = {n: set() for n in nodes}
    for a, b in edges:
        check(a in adj and b in adj and a != b, "Invalid graph edge")
        adj[a].add(b)
        adj[b].add(a)
    seen, low, sizes, bridges, articulation = {}, {}, [], [], set()

    def visit(u, parent, component):
        seen[u] = low[u] = len(seen)
        component.append(u)
        children = 0
        for w in sorted(adj[u]):
            if w == parent:
                continue
            if w in seen:
                low[u] = min(low[u], seen[w])
            else:
                children += 1
                visit(w, u, component)
                low[u] = min(low[u], low[w])
                if low[w] > seen[u]:
                    bridges.append(tuple(sorted((u, w))))
                if parent is not None and low[w] >= seen[u]:
                    articulation.add(u)
        if parent is None and children > 1:
            articulation.add(u)

    for u in sorted(adj):
        if u not in seen:
            component = []
            visit(u, None, component)
            sizes.append(len(component))
    deg = [len(adj[u]) for u in adj]
    hist = Counter(deg)
    ring_edges = Counter("|".join(sorted((rings[a], rings[b]))) for a, b in edges)
    return dict(edges=len(edges), components=len(sizes),
                largest_component=max(sizes), component_sizes=sorted(sizes, reverse=True),
                isolated_images=sum(d == 0 for d in deg), isolated_ids=sorted(u for u in adj if not adj[u]),
                degree_min=min(deg), degree_median=float(np.median(deg)), degree_mean=float(np.mean(deg)),
                degree_max=max(deg), degree_histogram=dict(sorted(hist.items())),
                degree_by_image={u: len(adj[u]) for u in sorted(adj)},
                bridges=len(bridges), bridge_edges=sorted(bridges), articulation_points=len(articulation),
                articulation_ids=sorted(articulation),
                cross_ring_edges=sum(rings[a] != rings[b] for a, b in edges),
                ring_pair_edges=dict(sorted(ring_edges.items())))


def verify_inputs():
    source_hashes = {}
    for rel, expected in SOURCE_PINS.items():
        raw = v.safe(ROOT, rel).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        lf = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
        check(expected in (actual, lf), f"Source content mismatch beyond CRLF normalization: {rel}")
        source_hashes[rel] = dict(expected=expected, raw=actual, lf=lf,
                                  raw_match=actual == expected)
        if actual != expected:
            print(f"NOTE: source matches only after CRLF normalization: {rel}")
    hashes = {}

    def pin(rel, expected):
        p = v.safe(ROOT, rel)
        key = p.relative_to(ROOT).as_posix()
        if key in hashes:
            check(hashes[key] == expected, f"Conflicting source hashes: {key}")
        else:
            actual = v.sha(p)
            check(actual == expected, f"Hash mismatch: {key}")
            hashes[key] = actual
        return key

    for rel, digest in DATA_PINS.items():
        pin(rel, digest)
    prior = v.js(INPUT + "/summary.json")
    check(prior["status"] == "PASS" and prior["schema_sha256"] == DATA_PINS[INPUT + "/feature_schema.json"]
          and prior["verifier_sha256"] == SOURCE_PINS["scripts/verify_level8_inputs.py"],
          "Level 8.1 summary mismatch")
    for rel, digest in v.PINS.items():
        check(prior["pinned_hashes"].get(rel) == digest, f"Level 8.1 pin mismatch: {rel}")
    for rel, digest in prior["pinned_hashes"].items():
        pin(rel, digest)
    full = audit.check_run(FULL)
    pilot = audit.check_run(PILOT)
    check(full["mode"] == "full" and full["stage"] == "8.3" and full["pilot_run"] == PILOT
          and pilot["mode"] == "pilot" and pilot["stage"] == "8.2", "Pilot/full lineage mismatch")
    for run, summary in ((FULL, full), (PILOT, pilot)):
        for filename, digest in summary["output_sha256"].items():
            pin(run + "/" + filename, digest)
        check(summary["output_sha256"]["feature_schema.json"] == DATA_PINS[INPUT + "/feature_schema.json"],
              "Run schema hash mismatch")
    pin(PILOT + "/summary.json", v.sha(v.safe(ROOT, PILOT + "/summary.json")))
    verified_audit = v.js(AUDIT)
    expected_audit = dict(status="PASS", stage="8.4", source_run=FULL, pilot_run=PILOT, input_run=INPUT,
        branch_records_audited=1868, paired_records_audited=934, fields_per_branch=215,
        fields_per_paired=410, branch_fields_checked=401620, paired_fields_checked=382940,
        matching_archives_audited=1868, geometry_archives_audited=1868, feature_archives_audited=192,
        masks_audited=96, pilot_branch_records_compared=32, pilot_paired_records_compared=16,
        recovery_pairs_preserved=3626, verifier_sha256=SOURCE_PINS["scripts/verify_level8_checkpoint.py"],
        full_summary_sha256=DATA_PINS[FULL + "/summary.json"], output_sha256=full["output_sha256"],
        branches=EXPECTED_TOTALS, pair_acceptance="NOT_ASSESSED")
    for k, expected in expected_audit.items():
        check(verified_audit.get(k) == expected, f"Level 8.4 audit mismatch: {k}")
    # No independently supplied digest for this audit summary: record observed hash
    # after checking its internal lineage against the independently pinned full run.
    pin(AUDIT, v.sha(v.safe(ROOT, AUDIT)))
    check(full["branches"] == prior["branches"] == EXPECTED_TOTALS, "Level 8 branch totals mismatch")
    schema = v.js(INPUT + "/feature_schema.json")
    check(len(schema["fields"]) == 215, "Unexpected schema width")
    br = audit.table(FULL, "branch_features", ["branch", "pair_id"])
    pr = audit.table(FULL, "paired_features", ["pair_id"])
    pb = audit.table(PILOT, "branch_features", ["branch", "pair_id"])
    pp = audit.table(PILOT, "paired_features", ["pair_id"])
    check((len(br), len(pr), len(pb), len(pp)) == (1868, 934, 32, 16), "Unexpected record counts")
    for key, row in pb.items():
        audit.same(br[key], row, f"Pilot/full branch {key}")
    for key, row in pp.items():
        audit.same(pr[key], row, f"Pilot/full paired {key}")

    inputs = v.index(v.rows(v.INPUT), lambda r: r["image_id"])
    candidates = v.index(v.rows(v.CAND + "/candidate_pairs.csv"), v.pair)
    recovery = v.index(v.rows(v.CAND + "/recovery_pairs.csv"), v.pair)
    check((len(inputs), len(candidates), len(recovery)) == (96, 934, 3626), "Image/pair count")
    check(not set(candidates) & set(recovery) and set(candidates) | set(recovery) ==
          set(itertools.combinations(sorted(inputs), 2)), "Invalid candidate and recovery partition")
    ids = {v.pid(p): p for p in candidates}
    check(set(br) == {(b, pid) for b in BRANCHES for pid in ids}
          and set(pr) == {(pid,) for pid in ids}
          and set(pb) == {(b, pid) for b in BRANCHES for (pid,) in pp}, "Incomplete branch/pair coverage")
    for run, keys in ((FULL, set(pr)), (PILOT, set(pp))):
        sel = audit.index(v.rows(run + "/selected_pairs.csv"), ["pair_id"])
        check(set(sel) == keys, f"Incomplete selection list: {run}")
        for (pid,), s in sel.items():
            c = candidates[ids[pid]]
            check(all(s[k] == c[k] for k in ("image_id_a", "image_id_b", "preview_id_a", "preview_id_b"))
                  and bool(s["reason"]), "Selection context mismatch")
    print("Pinned summaries, schemas, CSV/JSON, Level 8 audit and pair partition: PASS", flush=True)

    geometry = v.index(v.rows(v.GEOM + "/geometry_manifest.csv"), lambda r: (r["branch"], r["pair_id"]))
    matching = {b: v.index(v.rows(v.MATCH + "/" + b + "/match_manifest.csv"), v.pair) for b in BRANCHES}
    runs = {"sift": v.SIFT, "lightglue": v.SP}
    features = {b: v.index(v.rows(run + "/feature_manifest.csv"), lambda r: r["image_id"])
                for b, run in runs.items()}
    check(set(geometry) == set(br) and all(set(m) == set(candidates) for m in matching.values())
          and all(set(f) == set(inputs) for f in features.values()), "Incomplete source manifests")
    provenance = {}
    for i, inp in inputs.items():
        png = pin(inp["png_path"], inp["sha256"])
        mask = pin(inp["mask_path"], inp["mask_sha256"])
        for b in BRANCHES:
            f = features[b][i]
            fp = pin(runs[b] + "/" + f["feature_file"] if b == "sift" else f["feature_path"], f["feature_sha256"])
            provenance[b, i] = {
                "feature_path": fp, "feature_sha256": f["feature_sha256"], "features": int(f["retained"]),
                "mask_path": mask, "mask_sha256": inp["mask_sha256"], "png_path": png, "png_sha256": inp["sha256"],
            }
    print("96 working images, 96 masks and 192 feature archives hash-verified", flush=True)
    for j, (pid, p) in enumerate(sorted(ids.items()), 1):
        c = candidates[p]
        for b in BRANCHES:
            r = br[b, pid]
            audit.schema_check(r, schema)
            m, g = matching[b][p], geometry[b, pid]
            mp = pin(v.MATCH + "/" + m["archive"], m["archive_sha256"])
            gp = pin(v.GEOM + "/" + g["archive"], g["archive_sha256"])
            check(g["source_sha256"] == m["archive_sha256"], "Geometry lineage mismatch")
            expected = dict(pair_id=pid, branch=b, image_id_a=p[0], image_id_b=p[1],
                preview_id_a=c["preview_id_a"], preview_id_b=c["preview_id_b"], ring_pair=c["ring_pair"],
                combined_similarity=float(c["combined_similarity"]), matching_status=m["status"],
                estimation_status=g["status"], matching_archive=mp, geometry_archive=gp,
                matching_archive_sha256=m["archive_sha256"], geometry_archive_sha256=g["archive_sha256"],
                candidate_run=v.CAND, mask_run=v.MASK, matching_run=v.MATCH, geometry_run=v.GEOM,
                feature_run=runs[b], catalog_sha256=v.PINS[v.CAT],
                raw_matches=int(g["raw"]), unique_matches=int(g["unique"]), raw_inliers=int(g["inliers"]),
                unique_inliers=int(g["unique_inliers"]), f_valid=g["status"] == "ESTIMATED")
            for side, i in zip("ab", p):
                for k, value in provenance[b, i].items():
                    expected[f"{k}_{side}"] = value
            for k, value in expected.items():
                audit.eq(r[k], value, f"{b}/{pid}/{k}")
            check(0 <= r["unique_inliers"] <= r["unique_matches"] <= r["raw_matches"]
                  and 0 <= r["unique_inliers"] <= r["raw_inliers"] <= r["raw_matches"],
                  "Invalid match/inlier counts")
            check(r["f_valid"] or r["unique_inliers"] == 0, "Failed models have nonzero support")
        check(len(pr[pid,]) == 410, "Paired field count")
        audit.same(pr[pid,], audit.pair_expected(br["sift", pid], br["lightglue", pid], schema),
                   "Paired record " + pid)
        if j % 200 == 0 or j == len(ids):
            print(f"Source hashes and manifest cross-check: {j}/934 pairs", flush=True)

    totals = {}
    for b in BRANCHES:
        rr = [r for (branch, _), r in br.items() if branch == b]
        t = {name: sum(r[field] for r in rr) for name, field in SUPPORT_FIELD_MAP.items()}
        t["zero_matches"] = sum(r["raw_matches"] == 0 for r in rr)
        totals[b] = dict(totals=t, statuses=dict(Counter(r["estimation_status"] for r in rr)))
    check(totals == EXPECTED_TOTALS, "Aggregated feature rows differ from Level 8 totals")
    return inputs, candidates, br, pr, schema, hashes, source_hashes


def exploratory(inputs, candidates, br, pr, schema):
    nodes = sorted(inputs)
    rings = {i: inputs[i]["ring"] for i in nodes}
    check(Counter(rings.values()) == {"bottom": 35, "mid": 33, "top": 28}, "Unexpected ring distribution")
    ids = {v.pid(p): p for p in candidates}
    groups = {b: [add_derived(br[b, pid]) for pid in sorted(ids)] for b in BRANCHES}
    numeric = [k for k, f in schema["fields"].items() if f["type"] in ("number", "integer")] + list(DERIVED)
    check(set(PANEL) <= set(numeric), "Missing panel features")
    both15 = {pid for pid in ids if all(br[b, pid]["f_valid"] and
              br[b, pid]["unique_inliers"] >= MIN_SUPPORT for b in BRANCHES)}

    distributions, missing, correlations, flags, contexts = [], [], [], {}, []
    for b, all_rows in groups.items():
        cohorts = {"all": all_rows,
                   "estimated": [r for r in all_rows if r["f_valid"]],
                   "estimated_support15": [r for r in all_rows if r["f_valid"] and r["unique_inliers"] >= MIN_SUPPORT],
                   "both_support15": [r for r in all_rows if r["pair_id"] in both15]}
        for cohort, rows in cohorts.items():
            for feature in numeric:
                distributions.append(dict(branch=b, cohort=cohort, feature=feature,
                                          **describe(r[feature] for r in rows)))
            for feature in schema["fields"]:
                missing.append(dict(branch=b, cohort=cohort, feature=feature, n_total=len(rows),
                                    n_missing=sum(r[feature] is None for r in rows)))
            if cohort in ("estimated", "estimated_support15", "both_support15"):
                panel = PANEL + (("sift_ratio_raw_inlier_median", "sift_score_raw_inlier_median")
                                 if b == "sift" else ("lightglue_score_raw_inlier_median",))
                for x, y in itertools.combinations(panel, 2):
                    n, value = rho(rows, x, y)
                    correlations.append(dict(branch=b, cohort=cohort, feature_a=x, feature_b=y,
                                             n_complete=n, spearman_rho=value))
        estimated = cohorts["estimated"]
        for label in sorted(set(r["ring_pair"] for r in all_rows)):
            rr = [r for r in all_rows if r["ring_pair"] == label]
            for feature in PANEL:
                contexts.append(dict(branch=b, ring_pair=label, feature=feature,
                                     **describe(r[feature] for r in rr if r["f_valid"])))
        flags[b] = dict(estimated=len(estimated), estimated_support15=len(cohorts["estimated_support15"]),
                        near_zero_unique=sum(r["near_zero_unique_flag"] is True for r in estimated),
                        near_zero_below15=sum(r["near_zero_unique_flag"] is True and
                                              r["unique_inliers"] < MIN_SUPPORT for r in estimated),
                        near_zero_support15=sum(r["near_zero_unique_flag"] is True and
                                                r["unique_inliers"] >= MIN_SUPPORT for r in estimated),
                        h_available=sum(r["h_available"] is True for r in estimated),
                        h_unavailable=sum(r["h_available"] is False for r in estimated),
                        homography_dominant=sum(r["homography_dominant_legacy"] for r in all_rows),
                        homography_error=sum(r["homography_error"] for r in all_rows),
                        min_support_flag=sum(r["minimal_support_flag"] for r in all_rows),
                        one_or_more_nonfinite_residuals=sum(r["nonfinite_residual_count"] > 0 for r in all_rows))

    delta_rows = []
    for key in schema["paired_diagnostics"]:
        for cohort, pidset in (("all", set(ids)), ("both_support15", both15)):
            delta_rows.append(dict(cohort=cohort, feature=key, **describe(pr[pid,][key] for pid in sorted(pidset))))

    # All thresholds below are probes, not final pair acceptance or hybrid decisions.
    sweeps = []
    def evaluate(kind, support, ratio_min, coverage_min):
        edges = {}
        for b in BRANCHES:
            edges[b] = {ids[r["pair_id"]] for r in groups[b] if r["f_valid"]
                        and r["unique_inliers"] >= support
                        and r["unique_inlier_ratio"] is not None and r["unique_inlier_ratio"] >= ratio_min
                        and r["fg_grid_occupancy_min"] is not None and r["fg_grid_occupancy_min"] >= coverage_min}
        edges["either_branch"] = edges["sift"] | edges["lightglue"]
        overlap = len(edges["sift"] & edges["lightglue"])
        for b, es in edges.items():
            sweeps.append(dict(sweep=kind, support_min=support, ratio_min=ratio_min, fg_coverage_min=coverage_min,
                               graph=b, overlap_edges=overlap, sift_only_edges=len(edges["sift"]-edges["lightglue"]),
                               lightglue_only_edges=len(edges["lightglue"]-edges["sift"]), **graph(nodes, es, rings)))

    for t in SUPPORT_GRID:
        evaluate("support", t, 0.0, 0.0)
    for t in RATIO_GRID:
        evaluate("ratio_at15", MIN_SUPPORT, t, 0.0)
    for t in COVERAGE_GRID:
        evaluate("coverage_at15", MIN_SUPPORT, 0.0, t)

    reference = [r for r in sweeps if r["sweep"] == "support" and r["support_min"] == 15]
    observed = {r["graph"]: (r["edges"], r["components"], r["isolated_images"], r["largest_component"])
                for r in reference}
    check(observed == {"sift": (170, 6, 5, 91), "lightglue": (782, 1, 0, 96),
                       "either_branch": (782, 1, 0, 96)}, "Level 7 reference graph mismatch")
    overlap = Counter()
    for pid in ids:
        s, l = (br[b, pid]["f_valid"] for b in BRANCHES)
        overlap["both" if s and l else "sift_only" if s else "lightglue_only" if l else "neither"] += 1
    check(dict(overlap) == dict(both=631, sift_only=35, lightglue_only=236, neither=32), "Model overlap mismatch")
    return distributions, missing, correlations, contexts, delta_rows, sweeps, flags, dict(overlap)


def self_test():
    d = describe([None, 0, 2, 4])
    check(d["median"] == 2 and d["n_missing"] == 1 and d["n_zero"] == 1, "Statistics")
    check(describe([None])["median"] is None, "Null-only distribution")
    check(describe([])["n_total"] == 0, "Empty cohort")
    n, r = rho([dict(a=1,b=3), dict(a=2,b=2), dict(a=3,b=1), dict(a=None,b=4)], "a", "b")
    check(n == 3 and math.isclose(r, -1), "Spearman pairwise complete")
    check(rho([dict(a=1,b=i) for i in range(3)], "a", "b") == (3, None), "Constant correlation")
    nodes = ["a", "b", "c", "d", "e"]
    rings = {n: "bottom" if n in "ab" else "mid" for n in nodes}
    g = graph(nodes, {("a", "b"), ("b", "c"), ("c", "d"), ("b", "d")}, rings)
    check(g["components"] == 2 and g["largest_component"] == 4 and g["isolated_ids"] == ["e"]
          and g["bridge_edges"] == [("a", "b")] and g["articulation_ids"] == ["b"]
          and g["cross_ring_edges"] == 2, "Graph topology")
    check(graph(nodes, set(), rings)["isolated_images"] == 5, "Empty graph")
    all_fields = v.schema()["fields"]
    check(len(all_fields) == 215 and all(k in all_fields or k in DERIVED for k in PANEL), "Feature panel schema")
    check(all(base + "_" + side in all_fields for base, _ in DERIVED.values() for side in "ab"), "Derived field schema")
    row = {base + "_" + side: (0.2 if side == "a" else 0.8)
           for base, _ in DERIVED.values() for side in "ab"}
    row["grid_entropy_b"] = None
    derived = add_derived(row)
    check(derived["fg_grid_occupancy_min"] == 0.2 and derived["boundary_risk_fraction_max"] == 0.8
          and derived["grid_entropy_min"] is None, "Missing-aware endpoint aggregation")
    print("Level 9.1 synthetic tests: PASS", flush=True)


def main():
    self_test()
    inputs, candidates, br, pr, schema, hashes, source_hashes = verify_inputs()
    dist, missing, corr, ctx, delta, sweep, flags, overlap = exploratory(inputs, candidates, br, pr, schema)
    out = ROOT / "runs" / ("selector-analysis-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(exist_ok=False)
    write_csv(out / "distributions.csv", dist)
    write_csv(out / "missingness.csv", missing)
    write_csv(out / "spearman_correlations.csv", corr)
    write_csv(out / "ring_pair_distributions.csv", ctx)
    write_csv(out / "paired_delta_distributions.csv", delta)
    dump(out / "graph_sensitivity.json", sweep)
    graph_simple = [{k: v for k, v in r.items() if type(v) not in (dict, list)} for r in sweep]
    write_csv(out / "graph_sensitivity.csv", graph_simple)
    dump(out / "source_hashes.json", dict(data=hashes, source_scripts=source_hashes))
    key_features = ("unique_inliers", "unique_inlier_ratio", "sampson_px_unique_inlier_median",
                    "sampson_px_unique_inlier_p90", "fg_grid_occupancy_min", "hull_coverage_min",
                    "grid_entropy_min", "grid_concentration_max", "near_duplicate_fraction_max",
                    "boundary_risk_fraction_max")
    compact = [{k: r[k] for k in ("branch", "cohort", "feature", "n_present", "p10", "median", "p90")}
               for r in dist if r["cohort"] in ("estimated", "estimated_support15") and r["feature"] in key_features]
    strongest = {}
    for b in BRANCHES:
        rows = [r for r in corr if r["branch"] == b and r["cohort"] == "estimated_support15"
                and r["spearman_rho"] is not None and r["n_complete"] >= 10]
        strongest[b] = sorted(rows, key=lambda r: (-abs(r["spearman_rho"]), r["feature_a"], r["feature_b"]))[:8]
    result = dict(status="PASS", stage="9.1", source_run=FULL, pilot_run=PILOT, input_run=INPUT,
        source_audit=AUDIT, images=len(inputs), candidate_pairs=len(candidates), recovery_pairs_preserved=3626,
        branch_records=len(br), paired_records=len(pr), verified_data_files=len(hashes),
        branch_model_overlap=overlap, diagnostic_flags=flags,
        selector_rules="NOT_DESIGNED", pair_acceptance="NOT_ASSESSED", fusion="NOT_RUN",
        correspondence_ground_truth="UNAVAILABLE", mask_review="PENDING",
        audit_scope="Pinned source hashes, manifest/row consistency, table and graph exploration; no model refitting",
        audit_summary_digest_scope="Level 8.4 audit summary digest observed after consistency checks; not externally pinned",
        threshold_scope="Exploratory diagnostic probes only; either_branch is graph union, NOT correspondence fusion",
        distribution_scope="Pair-level quantiles; not pooled correspondence-level quantiles",
        correlation_scope="Within-branch pairwise-complete Spearman coefficient; constant/insufficient data => null; not causal",
        key_distributions=compact, strongest_correlations=strongest,
        support_sweep=[r for r in graph_simple if r["sweep"] == "support"],
        script_sha256=v.sha(Path(__file__)), numpy=np.__version__, python=sys.version.split()[0],
        output_sha256={p.name: v.sha(p) for p in sorted(out.iterdir())})
    dump(out / "summary.json", result)

    print("\n===== LEVEL 9.1 INPUT VERIFICATION AND ANALYSIS: PASS =====")
    print(f"Images: {len(inputs)}; pairs: {len(candidates)}; preserved recovery: 3626")
    print(f"Branch/paired records: {len(br)}/{len(pr)}; hashed data files: {len(hashes)}")
    print("Model overlap:", overlap)
    print("Diagnostic flags:", json.dumps(flags))
    print("\n===== ESTIMATED PAIR DISTRIBUTIONS (p10 / median / p90; n_present) =====")
    for r in compact:
        if r["cohort"] != "estimated_support15":
            continue
        values = " / ".join("null" if r[k] is None else f'{r[k]:.5g}' for k in ("p10", "median", "p90"))
        print(f'{r["branch"]:9} {r["feature"]:35} {values}  (n={r["n_present"]})')
    print("\n===== SUPPORT SWEEP (edges / components / largest / isolated / bridges) =====")
    for r in result["support_sweep"]:
        print(f'{r["support_min"]:3} {r["graph"]:14} {r["edges"]:4} / {r["components"]:2} / '
              f'{r["largest_component"]:2} / {r["isolated_images"]:2} / {r["bridges"]:2}')
    print("\n===== STRONGEST CORRELATIONS (estimated, support >= 15) =====")
    for b in BRANCHES:
        for r in strongest[b][:5]:
            print(f'{b:9} {r["feature_a"]} vs {r["feature_b"]}: rho={r["spearman_rho"]:.3f}, n={r["n_complete"]}')
    print("No pair acceptance or strategy selection performed.")
    print("Run:", out.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        main()
