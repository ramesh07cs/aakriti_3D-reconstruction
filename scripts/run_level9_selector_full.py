"""Level 9.4: run the pinned three-strategy selector on all 934 candidates.

Reuse the exact Level 9.3 runner's archive audit and mapping helpers. Keep
native baseline indices separate from hybrid unified indices. Verify full
agreement with the approved pilot; compare simple image graphs over 96 nodes.
Do not fit new models, tune thresholds, fuse tracks, or write COLMAP databases.
"""
import argparse
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

import run_level9_selector_pilot as p
from run_level9_selector_pilot import (
    ROOT, DESIGN, DESIGN_SHA, FULL, PILOT, RUNS, CONFIG, BRANCHES,
    v, a8, design, check, dump, csv_write, npz, same_arrays, save_npz,
    audit_geometry, mapped_export, archive_payload,
    build_layout, select_pair, evaluate_branch,
)
import verify_level9_inputs as analysis

SELECTOR_PILOT = "runs/selector-pilot-20261218-205231-140668"
SELECTOR_PILOT_SHA = "0ce08ee1a3085b7ab8b2ecfd2f06b85e916ca577d596d91981fda058f581f46c"
PILOT_RUNNER_SHA = "dcabf26d6e23476bf52bcd344af53206f5c7b239ddd1cc63dfe48f41e0916c14"
N = 934
GROUPS = ("sift_baseline", "learned_baseline", "hybrid")


def approved_pilot(cfg):
    path = v.verified(ROOT, SELECTOR_PILOT + "/summary.json", SELECTOR_PILOT_SHA)
    s = json.loads(path.read_text(encoding="utf-8-sig"))
    expected = dict(status="PASS", stage="9.3", mode="pilot", policy_version=cfg["policy_version"],
                    design_run=DESIGN, design_summary_sha256=DESIGN_SHA, analysis_run=design.ANALYSIS,
                    analysis_summary_sha256=design.ANALYSIS_SHA, source_full_run=FULL,
                    source_full_summary_sha256=design.FULL_SHA, source_pilot_run=PILOT,
                    diagnostic_pairs=16, branch_records=32, pilot_images=27,
                    recovery_pairs_preserved=3626, strategy_counts={"SIFT":3,"LEARNED":3,"REJECT":10},
                    export_groups={"sift_baseline":{"pairs":3,"unique_inliers":2034},
                                   "learned_baseline":{"pairs":6,"unique_inliers":8424},
                                   "hybrid":{"pairs":6,"unique_inliers":3763}},
                    layouts_audited=27, correspondence_archives_readback=15,
                    repeated_decisions=16, source_archive_modifications=0,
                    config_sha256=v.sha(CONFIG), selector_module_sha256=v.sha(ROOT/"src/aakriti/selector.py"),
                    runner_sha256=PILOT_RUNNER_SHA, colmap_database="NOT_CREATED")
    for key, val in expected.items():
        check(s.get(key) == val, "Approved selector pilot mismatch: " + key)
    check(v.sha(Path(p.__file__)) == PILOT_RUNNER_SHA, "Level 9.3 runner hash differs")
    raw = Path(analysis.__file__).read_bytes()
    import hashlib
    check(design.ANALYSIS_SCRIPT_SHA in (hashlib.sha256(raw).hexdigest(),
          hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()), "Level 9.1 graph helper differs")
    for rel, digest in s["output_sha256"].items():
        v.verified(ROOT, SELECTOR_PILOT + "/" + rel, digest)
    run = ROOT / SELECTOR_PILOT
    actual = {x.relative_to(run).as_posix() for x in run.rglob("*") if x.is_file()}
    check(actual == set(s["output_sha256"]) | {"summary.json"}, "Unmanifested/missing pilot files")
    decisions = v.index(v.js(SELECTOR_PILOT + "/decisions.json"), lambda x:x["pair_id"])
    layouts = v.index(v.rows(SELECTOR_PILOT + "/layout_manifest.csv"), lambda x:x["image_id"])
    archives = v.index(v.rows(SELECTOR_PILOT + "/correspondence_manifest.csv"),
                       lambda x:(x["group"], x["pair_id"]))
    check((len(decisions),len(layouts),len(archives)) == (16,27,15), "Pilot table counts")
    return s, decisions, layouts, archives


def inputs_for_full():
    # Existing helper validates design + source lineage, Level 8 tables,
    # pilot/full agreement, and the candidate/recovery partition.
    cfg, pins, prior_sel, ids, candidates, _pb, pilot_layouts, pilot_rows, matching, geometry = p.inputs_for_pilot()
    ps, pd, pl, pa = approved_pilot(cfg)
    check(set(prior_sel) == set(pd) and set(pilot_layouts) == set(pl), "Approved pilot cases differ")
    images = v.index(v.rows(v.INPUT), lambda r:r["image_id"])
    rings = {i:r["ring"] for i,r in images.items()}
    check(Counter(rings.values()) == {"bottom":35,"mid":33,"top":28}, "Unexpected ring counts")
    selected = {pid:dict(pair_id=pid, image_id_a=pair[0], image_id_b=pair[1],
                         preview_id_a=candidates[pair]["preview_id_a"],
                         preview_id_b=candidates[pair]["preview_id_b"],
                         reason=prior_sel[pid]["reason"] if pid in prior_sel else "full")
                for pid,pair in ids.items()}
    br = v.index(v.js(FULL + "/branch_features.json"), lambda r:(r["branch"],r["pair_id"]))
    schema = v.js(FULL + "/feature_schema.json")
    check(len(br) == 2*N and len(selected) == N, "Full pair/branch counts")
    for row in br.values(): a8.schema_check(row,schema)
    fm = {b:v.index(v.rows(RUNS[b]+"/feature_manifest.csv"),lambda r:r["image_id"]) for b in BRANCHES}

    # Reuse the 27 verified pilot layouts; construct the other 69 in the
    # exact same detector order, including images with no accepted edges.
    layouts = dict(pilot_layouts)
    rows = list(pilot_rows)
    for image_id in sorted(set(images)-set(layouts)):
        inp = images[image_id]
        xy = {}
        entry = dict(image_id=image_id,ring=inp["ring"],width=int(inp["width"]),height=int(inp["height"]))
        for b in BRANCHES:
            f = fm[b][image_id]
            rel = RUNS[b]+"/"+f["feature_file"] if b=="sift" else f["feature_path"]
            fp = pins.get(rel,f["feature_sha256"])
            with np.load(fp,allow_pickle=False) as z: coords=z["xy"]
            check(len(coords)==int(f["retained"]),"Feature count mismatch")
            v.pixels(coords,entry["width"],entry["height"])
            xy[b]=coords
            entry.update({b+"_feature_path":rel,b+"_feature_sha256":f["feature_sha256"],b+"_count":len(coords)})
        layout=build_layout(image_id,xy["sift"],xy["lightglue"])
        layouts[image_id]=layout
        entry.update(sift_offset=0,lightglue_offset=layout.sift_count,unified_count=len(layout.xy))
        rows.append(entry)
    rows.sort(key=lambda r:r["image_id"])
    check(set(layouts)==set(images) and len(rows)==96,"Incomplete full layouts")
    print("Approved Level 9.3 summary and all pilot output hashes: PASS",flush=True)
    print("Full branch schema and 96 stable layouts: PASS",flush=True)
    return cfg,pins,selected,ids,candidates,br,layouts,rows,matching,geometry,rings,pd,pl,pa


def graph_metrics(decisions, ids, rings):
    nodes=sorted(rings)
    edges={
        "candidate":set(ids.values()),
        "sift_baseline":{ids[d["pair_id"]] for d in decisions if d["sift"]["eligible"]},
        "learned_baseline":{ids[d["pair_id"]] for d in decisions if d["lightglue"]["eligible"]},
        "hybrid":{ids[d["pair_id"]] for d in decisions if d["selected_branch"] is not None},
    }
    a,b,h=edges["sift_baseline"],edges["learned_baseline"],edges["hybrid"]
    check(h==a|b,"Hybrid graph must equal union of baseline-eligible edges")
    result={k:analysis.graph(nodes,sorted(e),rings) for k,e in edges.items()}
    for label,g in result.items():
        check(sum(g["component_sizes"])==len(nodes) and g["edges"]==len(edges[label])
              and sum(g["degree_by_image"].values())==2*g["edges"],"Graph consistency error")
    return result,dict(both_eligible=len(a&b),sift_only_eligible=len(a-b),learned_only_eligible=len(b-a),
                       neither_eligible=len(edges["candidate"]-h),hybrid_added_vs_learned=len(h-b),
                       hybrid_added_vs_sift=len(h-a))


def verify_pilot_agreement(out, decisions, layout_rows, exports, pd, pl, pa):
    full={d["pair_id"]:d for d in decisions}
    fl={r["image_id"]:r for r in layout_rows}
    fa={(r["group"],r["pair_id"]):r for r in exports}
    for pid,old in pd.items():
        check(full[pid]==old,"Pilot/full decision differs: "+pid)
    for key,old in pl.items():
        row=fl[key]
        check(all(str(row[k])==old[k] for k in row if k!="archive_sha256"),"Pilot/full layout metadata differs")
        same_arrays(npz(ROOT/SELECTOR_PILOT/old["archive"]),npz(out/row["archive"]),"Pilot/full layout "+key)
    check(set(pa)=={k for k in fa if k[1] in pd},"Pilot/full export coverage differs")
    for key,old in pa.items():
        row=fa[key]
        check(all(str(row[k])==old[k] for k in row if k!="archive_sha256"),"Pilot/full archive metadata differs")
        same_arrays(npz(ROOT/SELECTOR_PILOT/old["archive"]),npz(out/row["archive"]),"Pilot/full archive "+str(key))
    print("Pilot/full agreement: 16 decisions, 27 layouts and 15 archives: PASS",flush=True)


def support_stats(values):
    x=np.asarray(values,dtype=float)
    return dict(pairs=len(x),total=int(x.sum()),minimum=int(x.min()) if len(x) else None,
                median=float(np.median(x)) if len(x) else None,
                p90=float(np.percentile(x,90)) if len(x) else None,maximum=int(x.max()) if len(x) else None)

def main():
    cfg, pins, selected, ids, candidates, pb, layouts, layout_rows, matching, geometry, rings, pd, pl, pa = inputs_for_full()
    out = ROOT / "runs" / ("selector-full-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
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
    layouts_by_id = {r["image_id"]:r for r in layout_rows}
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
                entry = layouts_by_id[layout.image_id]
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
        if j % 50 == 0 or j == N:
            print(f"Pairs processed: {j}/{N}", flush=True)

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
    check(len(decisions) == sum(counts.values()) == N
          and groups["hybrid"]["pairs"] == counts["SIFT"] + counts["LEARNED"]
          and groups["sift_baseline"]["pairs"] == eligibility["sift"]
          and groups["learned_baseline"]["pairs"] == eligibility["lightglue"]
          and groups["hybrid"]["unique_inliers"] == sum(d["selected_unique_inliers"] for d in decisions)
          and len(exports) == sum(g["pairs"] for g in groups.values()), "Export count mismatch")
    check(groups["hybrid"]["pairs"] == sum(d["sift"]["eligible"] or d["lightglue"]["eligible"] for d in decisions),
          "Hybrid must cover exactly the eligible branch graph union")
    verify_pilot_agreement(out, decisions, layout_rows, exports, pd, pl, pa)
    graphs, overlap = graph_metrics(decisions, ids, rings)
    check(sum(overlap[k] for k in ("both_eligible","sift_only_eligible","learned_only_eligible","neither_eligible")) == N,
          "Eligibility partition differs")
    check(graphs["hybrid"]["edges"] == groups["hybrid"]["pairs"], "Graph/export count differs")
    # This describes the selected policy, not camera registration or geometric truth.
    stats = {group:support_stats([e["unique_inliers"] for e in exports if e["group"]==group])
             for group in GROUPS}
    for group in GROUPS:
        check(stats[group]["total"]==groups[group]["unique_inliers"] and
              stats[group]["pairs"]==groups[group]["pairs"], "Support statistics differ")
    ring_strategy = {}
    for d in decisions:
        k=d["ring_pair"]
        ring_strategy.setdefault(k,{x:0 for x in cfg["enabled_strategies"]})
        ring_strategy[k][d["strategy"]]+=1
    graph_rows=[]
    for k,g in graphs.items():
        graph_rows.append(dict(graph=k,edges=g["edges"],components=g["components"],
                               largest_component=g["largest_component"],isolated_images=g["isolated_images"],
                               cross_ring_edges=g["cross_ring_edges"],bridges=g["bridges"],
                               articulation_points=g["articulation_points"],degree_min=g["degree_min"],
                               degree_median=g["degree_median"],degree_max=g["degree_max"]))
    dump(out/"graph_metrics.json",graphs)
    csv_write(out/"graph_metrics.csv",graph_rows)
    dump(out/"eligibility_overlap.json",overlap)
    dump(out/"ring_strategy_counts.json",ring_strategy)
    dump(out/"support_statistics.json",stats)
    hybrid_graph=graphs["hybrid"]
    graph_status="CONNECTED_96_OF_96" if hybrid_graph["components"]==1 and hybrid_graph["largest_component"]==96 else "DISCONNECTED_REVIEW_REQUIRED"
    # Rehash all consumed input artifacts, including 192 features and both
    # match and geometry archives for all 934 candidates.
    print("Rechecking all consumed source hashes...",flush=True)
    pins.recheck()
    dump(out/"source_hashes.json",pins.used)
    summary=dict(status="PASS",stage="9.4",mode="full",policy_version=cfg["policy_version"],
                 design_run=DESIGN,design_summary_sha256=DESIGN_SHA,analysis_run=design.ANALYSIS,
                 analysis_summary_sha256=design.ANALYSIS_SHA,source_full_run=FULL,
                 source_full_summary_sha256=design.FULL_SHA,source_pilot_run=PILOT,
                 selector_pilot_run=SELECTOR_PILOT,selector_pilot_summary_sha256=SELECTOR_PILOT_SHA,
                 pilot_runner_sha256=PILOT_RUNNER_SHA,images=96,candidate_pairs=N,branch_records=2*N,
                 recovery_pairs_preserved=3626,strategy_counts=counts,export_groups=groups,
                 eligibility_overlap=overlap,support_statistics=stats,ring_strategy_counts=ring_strategy,
                 graph_summary=graph_rows,hybrid_graph_status=graph_status,
                 rejection_reasons={b:dict(reject_reasons[b]) for b in BRANCHES},
                 diagnostic_warnings={b:dict(warning_counts[b]) for b in BRANCHES},
                 layouts_audited=len(layouts),correspondence_archives_readback=len(exports),
                 pilot_decisions_compared=16,pilot_layouts_compared=27,pilot_archives_compared=15,
                 source_data_files_hash_verified_and_rechecked=len(pins.used),
                 repeated_decisions=N,source_archive_modifications=0,
                 calibration="PROVISIONAL_SINGLE_OBJECT_NOT_VALIDATED",
                 mask_review="PENDING",visual_match_review="PENDING",camera_poses="NOT_ESTIMATED",
                 colmap_database="NOT_CREATED",deferred_strategies=cfg["deferred_strategies"],
                 graph_scope="Image-pair graph only; does not establish feature-track or camera registration success",
                 config_sha256=v.sha(CONFIG),selector_module_sha256=v.sha(ROOT/"src/aakriti/selector.py"),
                 runner_sha256=v.sha(Path(__file__)),numpy=np.__version__,python=sys.version.split()[0],
                 output_sha256={q.relative_to(out).as_posix():v.sha(q)
                                for q in sorted(out.rglob("*")) if q.is_file()})
    dump(out/"summary.json",summary)
    print("\n===== LEVEL 9.4 FULL SELECTION AND GRAPH ASSESSMENT: PASS =====")
    print("Candidate pairs / branch records:",len(decisions),"/",2*len(decisions))
    print("Strategies:",json.dumps(counts))
    print("Export groups:",json.dumps(groups))
    print("Eligibility overlap:",json.dumps(overlap))
    print("Support statistics:",json.dumps(stats))
    print("Layouts / archive readbacks:",len(layouts),"/",len(exports))
    print("Rejection reasons:",json.dumps(summary["rejection_reasons"]))
    print("Diagnostic warnings:",json.dumps(summary["diagnostic_warnings"]))
    print("===== IMAGE GRAPH ASSESSMENT =====")
    for row in graph_rows:
        print(row["graph"],json.dumps({k:x for k,x in row.items() if k!="graph"}))
    print("Hybrid graph status:",graph_status)
    print("Source files verified and rechecked:",len(pins.used))
    print("Recovery pairs preserved: 3626")
    print("Pilot/full agreement and deterministic mapping: PASS")
    print("No database writes, camera poses or fusion performed.")
    print("Run:",out.relative_to(ROOT).as_posix())
    print("Summary SHA256:",v.sha(out/"summary.json"))

def self_test():
    # Check new graph reporting for complementary branches and isolated nodes.
    rings={"A":"bottom","B":"bottom","C":"mid","D":"top"}
    ids={"p":("A","B"),"q":("B","C"),"r":("A","C")}
    def decision(pid,s,l,selected):
        return dict(pair_id=pid,sift={"eligible":s},lightglue={"eligible":l},selected_branch=selected)
    ds=[decision("p",True,False,"sift"),decision("q",False,True,"lightglue"),decision("r",False,False,None)]
    graphs,ov=graph_metrics(ds,ids,rings)
    check(ov==dict(both_eligible=0,sift_only_eligible=1,learned_only_eligible=1,
                   neither_eligible=1,hybrid_added_vs_learned=1,hybrid_added_vs_sift=1),"Overlap test")
    hg=graphs["hybrid"]
    check(hg["edges"]==2 and hg["components"]==2 and hg["largest_component"]==3
          and hg["isolated_ids"]==["D"] and hg["cross_ring_edges"]==1 and hg["bridges"]==2
          and hg["articulation_ids"]==["B"],"Graph test")
    check(support_stats([15,25])["total"]==40 and support_stats([])["median"] is None,"Support test")
    bad=[dict(ds[0],selected_branch=None),*ds[1:]]
    try: graph_metrics(bad,ids,rings)
    except RuntimeError: pass
    else: raise AssertionError("Invalid hybrid graph not rejected")
    print("Level 9.4 graph, eligibility overlap and support statistics checks: PASS")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    self_test() if args.self_test else main()
