"""Level 9.5 independent checkpoint audit.

No import of selector.py, 9.3/9.4 runners or the 9.1 graph algorithm.
Recompute policy outcomes from pinned Level 8 rows, reconstruct correspondence
indices directly from feature/geometry archives, and verify graphs by BFS
with edge/node removal. Write only a new audit run on success.
"""
import argparse
import itertools
import json
import math
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import verify_level8_inputs as v

ROOT=v.ROOT
FULL="runs/selector-full-20261218-210013-306417"
PILOT="runs/selector-pilot-20261218-205231-140668"
DESIGN="runs/selector-design-20261218-204219-076432"
ANALYSIS="runs/selector-analysis-20261218-202854-281052"
L8="runs/pair-quality-full-20261218-195809-989940"
L8P="runs/pair-quality-pilot-20261218-195535-736736"
CONFIG="configs/level9_selector_v1.json"
SOURCE_BRANCHES=("sift","lightglue")
GROUPS=("sift_baseline","learned_baseline","hybrid")
PINS={
    FULL+"/summary.json":"2a0831e6bf4e547d16f36e330f1876d95d77a3c6661e59e7c67dc84df79069b9",
    PILOT+"/summary.json":"0ce08ee1a3085b7ab8b2ecfd2f06b85e916ca577d596d91981fda058f581f46c",
    DESIGN+"/summary.json":"f4f6e5fb75edf2bc161b5ec1b8a08938b82f5a99154e9a733f24cfebce10cce3",
    ANALYSIS+"/summary.json":"db780dda2781dc07523c76d021f7ec9dfb90c5714313456e273c0a07f9354784",
    L8+"/summary.json":"688aceb711fc83cfc137586c0ace352f79f86ca95920f6e46fd69b13f81ce0b3",
    CONFIG:"0faa902dabcfd4fa45a1e9fac7a488d4a6cfee866b1effc94a0876d7a30291b7",
    "src/aakriti/selector.py":"9806f28a343420b205c79d109d1b09ab9b8245f38c86263ce54c300e0f1c1f52",
    "scripts/test_level9_selector.py":"1a65ecb0cf543c3372a27bac4e04be596ef592fda5f9212c06dfb45345ceafa7",
    "scripts/run_level9_selector_pilot.py":"dcabf26d6e23476bf52bcd344af53206f5c7b239ddd1cc63dfe48f41e0916c14",
    "scripts/run_level9_selector_full.py":"bc4c6d1a33420a8ee0661e7e74900c7d8c1ff5c423f5e57236c96a46e959f101",
}
COUNTS={"SIFT":29,"LEARNED":750,"REJECT":155}
EXPECTED_GROUPS={"sift_baseline":{"pairs":168,"unique_inliers":14493},
                 "learned_baseline":{"pairs":779,"unique_inliers":498659},
                 "hybrid":{"pairs":779,"unique_inliers":454013}}
OVERLAP={"both_eligible":168,"sift_only_eligible":0,"learned_only_eligible":611,
         "neither_eligible":155,"hybrid_added_vs_learned":0,"hybrid_added_vs_sift":611}


def check(ok,message):
    if not ok: raise RuntimeError(message)


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def compare(actual,expected,label):
    """Strict structure, exact discrete values and tight float comparison."""
    if isinstance(expected,dict):
        check(isinstance(actual,dict) and set(actual)==set(expected),label+": keys differ")
        for k in expected: compare(actual[k],expected[k],label+"/"+str(k))
    elif isinstance(expected,list):
        check(isinstance(actual,list) and len(actual)==len(expected),label+": list count differs")
        for j,(a,b) in enumerate(zip(actual,expected)): compare(a,b,label+"/"+str(j))
    elif type(expected) is float:
        check(type(actual) in (int,float) and math.isclose(actual,expected,rel_tol=1e-10,abs_tol=1e-12),label+": float differs")
    else:
        check(type(actual) is type(expected) and actual==expected,label+f": {actual!r} != {expected!r}")


def array_equal(a,b,label,strict_dtype=True):
    check((not strict_dtype or a.dtype==b.dtype) and np.array_equal(a,b),label+": array mismatch")


def read_npz(rel):
    with np.load(v.safe(ROOT,rel),allow_pickle=False) as z: return {k:z[k] for k in z.files}


def numeric(x): return type(x) in (int,float) and math.isfinite(x)
def fraction(x): return numeric(x) and 0<=x<=1


def endpoint(r,field,high=False):
    a,b=r[field+"_a"],r[field+"_b"]
    return float(max(a,b) if high else min(a,b)) if fraction(a) and fraction(b) else None


def branch_policy(r,cfg):
    """Independent evaluation by named diagnostic gates; no production functions."""
    g,s,w=cfg["gates"],cfg["scoring"],cfg["warnings"]
    n,m=r["unique_inliers"],r["unique_matches"]
    valid_counts=type(n) is int and type(m) is int and 0<=n<=m
    ratio=r["unique_inlier_ratio"]
    med,p90=r["sampson_px_unique_inlier_median"],r["sampson_px_unique_inlier_p90"]
    cov,hull=endpoint(r,"fg_grid_occupancy"),endpoint(r,"hull_coverage")
    boundary,dup=endpoint(r,"boundary_risk_fraction",True),endpoint(r,"near_duplicate_fraction",True)
    valid_f=r["estimation_status"]=="ESTIMATED" and r["f_valid"] is True
    rank3,rank2=r["f_sv3_over_sv2"],r["f_sv2_over_sv1"]
    reasons=[
        "MATCHING_NOT_PASS" if r["matching_status"]!="PASS" else None,
        "NO_VALID_F" if not valid_f else "F_RANK_DIAGNOSTIC_INVALID" if not
           (fraction(rank3) and fraction(rank2) and rank3<g["maximum_f_sv3_over_sv2_exclusive"]
            and rank2>g["minimum_f_sv2_over_sv1_exclusive"]) else None,
        "INVALID_SUPPORT_COUNTS" if not valid_counts else "INSUFFICIENT_UNIQUE_INLIERS"
           if n<g["minimum_unique_inliers"] else None,
        "INLIER_RATIO_UNDEFINED_OR_INVALID" if not fraction(ratio) or not valid_counts or m==0 else
           "INLIER_RATIO_INCONSISTENT" if not math.isclose(ratio,n/m,rel_tol=1e-9,abs_tol=1e-10) else
           "LOW_UNIQUE_INLIER_RATIO" if ratio<g["minimum_unique_inlier_ratio"] else None,
        "FOREGROUND_COVERAGE_UNDEFINED_OR_INVALID" if cov is None else
           "LOW_FOREGROUND_GRID_OCCUPANCY" if cov<g["minimum_foreground_grid_occupancy"] else None,
        "HULL_COVERAGE_UNDEFINED_OR_INVALID" if hull is None else
           "ZERO_OR_TOO_SMALL_HULL_COVERAGE" if hull<=g["minimum_hull_coverage_exclusive"] else None,
        "INLIER_RESIDUAL_UNDEFINED_OR_INVALID" if not (numeric(med) and numeric(p90)) else
           "INLIER_RESIDUAL_INCONSISTENT" if not 0<=med<=p90<=g["maximum_common_residual_px"] else None,
    ]
    warnings=[
        "NEAR_ZERO_RESIDUAL_DIAGNOSTIC" if r["near_zero_unique_flag"] is True else None,
        "HOMOGRAPHY_DOMINANT_LEGACY_WARNING" if r["homography_dominant_legacy"] is True else None,
        "HOMOGRAPHY_UNAVAILABLE" if r["h_available"] is not True else None,
        "HOMOGRAPHY_ESTIMATION_ERROR" if r["homography_error"] is True else None,
        "BOUNDARY_DIAGNOSTIC_UNAVAILABLE" if boundary is None else
           "HIGH_BOUNDARY_RISK" if boundary>w["boundary_risk_fraction"] else None,
        "NEAR_DUPLICATE_DIAGNOSTIC_UNAVAILABLE" if dup is None else
           "NEAR_DUPLICATE_COORDINATES" if dup>w["near_duplicate_fraction"] else None,
        "NONFINITE_RAW_RESIDUAL_ENTRIES" if type(r["nonfinite_residual_count"]) is int and r["nonfinite_residual_count"]>0 else None,
        "NATIVE_COMMON_MASK_DISAGREEMENT" if type(r["native_common_disagreement_count"]) is int and r["native_common_disagreement_count"]>0 else None,
    ]
    failures=[x for x in reasons if x is not None]
    inp=dict(unique_inliers=n if type(n) is int else None,unique_matches=m if type(m) is int else None,
             unique_inlier_ratio=ratio if fraction(ratio) else None,
             residual_median_px=med if numeric(med) else None,residual_p90_px=p90 if numeric(p90) else None,
             fg_grid_occupancy_min=cov,hull_coverage_min=hull,
             boundary_risk_fraction_max=boundary,near_duplicate_fraction_max=dup)
    comp=score=None
    if not failures:
        lo,hi=g["minimum_unique_inliers"],s["support_saturation_count"]
        comp={"support":float(min(1,max(0,math.log(n/lo)/math.log(hi/lo)))),
              "coverage":cov,"residual":float(1-p90/g["maximum_common_residual_px"])}
        score=float(math.fsum(s["weights"][key]*comp[key] for key in comp))
    return dict(branch=r["branch"],eligible=not failures,rejection_reasons=failures,
                diagnostic_warnings=[x for x in warnings if x is not None],inputs=inp,
                score_components=comp,quality_score=score)


def choice(a,b,cfg):
    eligible=[x for x in (a,b) if x["eligible"]]
    gap=tie=None
    if not eligible: branch,reason=None,"NEITHER_BRANCH_ELIGIBLE"
    elif len(eligible)==1: branch,reason=eligible[0]["branch"],"ONLY_ELIGIBLE_BRANCH"
    else:
        gap=abs(a["quality_score"]-b["quality_score"])
        if gap>cfg["scoring"]["tie_epsilon"]:
            branch=max(eligible,key=lambda x:x["quality_score"])["branch"]; reason="HIGHER_QUALITY_SCORE"
        else:
            # Stable sorting by individual keys provides the same documented ordering.
            z=sorted(eligible,key=lambda x:x["branch"])
            z.sort(key=lambda x:x["inputs"]["residual_p90_px"])
            z.sort(key=lambda x:x["inputs"]["fg_grid_occupancy_min"],reverse=True)
            z.sort(key=lambda x:x["inputs"]["unique_inliers"],reverse=True)
            branch=z[0]["branch"]; reason="NUMERICAL_TIE"
            tie="support_desc,coverage_desc,residual_p90_asc,branch_name_asc"
    strategy={None:"REJECT","sift":"SIFT","lightglue":"LEARNED"}[branch]
    return dict(strategy=strategy,selected_branch=branch,reason=reason,score_gap=gap,tie_breaker=tie)


def graph_audit(nodes,edges,rings):
    """Independent BFS connectivity, with explicit deletion tests for critical edges/nodes."""
    edges={tuple(sorted(e)) for e in edges}
    adj={i:set() for i in nodes}
    for a,b in edges:
        check(a!=b and a in adj and b in adj,"Invalid edge")
        adj[a].add(b);adj[b].add(a)
    def components(skip_node=None,skip_edge=None):
        remaining=set(adj)
        if skip_node is not None: remaining.discard(skip_node)
        sizes=[]
        while remaining:
            stack=[remaining.pop()]; count=0
            while stack:
                i=stack.pop(); count+=1
                for j in adj[i]:
                    if j not in remaining or (skip_edge and (i,j) in skip_edge): continue
                    remaining.remove(j);stack.append(j)
            sizes.append(count)
        return sorted(sizes,reverse=True)
    sizes=components()
    bridges=[]
    for a,b in sorted(edges):
        if len(components(skip_edge={(a,b),(b,a)}))>len(sizes): bridges.append([a,b])
    arts=[i for i in sorted(nodes) if len(components(skip_node=i))>len(sizes)]
    degree={i:len(adj[i]) for i in sorted(nodes)}
    vals=list(degree.values())
    return dict(edges=len(edges),components=len(sizes),largest_component=max(sizes),component_sizes=sizes,
                isolated_images=sum(x==0 for x in vals),isolated_ids=[i for i,d in degree.items() if not d],
                degree_min=min(vals),degree_median=float(statistics.median(vals)),degree_mean=float(statistics.mean(vals)),
                degree_max=max(vals),degree_histogram={str(k):n for k,n in sorted(Counter(vals).items())},
                degree_by_image=degree,bridges=len(bridges),bridge_edges=bridges,articulation_points=len(arts),
                articulation_ids=arts,cross_ring_edges=sum(rings[a]!=rings[b] for a,b in edges),
                ring_pair_edges=dict(sorted(Counter("|".join(sorted((rings[a],rings[b]))) for a,b in edges).items())))


def pin_outputs(run,summary):
    output=summary["output_sha256"]
    actual={p.relative_to(ROOT/run).as_posix() for p in (ROOT/run).rglob("*") if p.is_file()}
    check(actual==set(output)|{"summary.json"},"Output manifest does not cover precisely "+run)
    for name,digest in output.items(): v.verified(ROOT,run+"/"+name,digest)


def check_provenance():
    for rel,digest in PINS.items(): v.verified(ROOT,rel,digest)
    fs=v.js(FULL+"/summary.json");ps=v.js(PILOT+"/summary.json");ds=v.js(DESIGN+"/summary.json")
    an=v.js(ANALYSIS+"/summary.json");l8=v.js(L8+"/summary.json");cfg=v.js(CONFIG)
    for key,value in dict(status="PASS",stage="9.4",mode="full",images=96,candidate_pairs=934,
            branch_records=1868,recovery_pairs_preserved=3626,strategy_counts=COUNTS,export_groups=EXPECTED_GROUPS,
            eligibility_overlap=OVERLAP,hybrid_graph_status="CONNECTED_96_OF_96",layouts_audited=96,
            correspondence_archives_readback=1726,pilot_decisions_compared=16,pilot_layouts_compared=27,
            pilot_archives_compared=15,source_data_files_hash_verified_and_rechecked=3950,
            repeated_decisions=934,source_archive_modifications=0,selector_pilot_run=PILOT,
            selector_pilot_summary_sha256=PINS[PILOT+"/summary.json"],design_run=DESIGN,
            design_summary_sha256=PINS[DESIGN+"/summary.json"],analysis_run=ANALYSIS,
            analysis_summary_sha256=PINS[ANALYSIS+"/summary.json"],source_full_run=L8,
            source_full_summary_sha256=PINS[L8+"/summary.json"],source_pilot_run=L8P,
            config_sha256=PINS[CONFIG],selector_module_sha256=PINS["src/aakriti/selector.py"],
            runner_sha256=PINS["scripts/run_level9_selector_full.py"],
            pilot_runner_sha256=PINS["scripts/run_level9_selector_pilot.py"],
            policy_version=cfg["policy_version"],colmap_database="NOT_CREATED",camera_poses="NOT_ESTIMATED").items():
        compare(fs.get(key),value,"Full summary/"+key)
    check(ps["status"]==ds["status"]==an["status"]==l8["status"]=="PASS" and
          ps["stage"]=="9.3" and ds["stage"]=="9.2" and an["stage"]=="9.1" and l8["stage"]=="8.3",
          "Prior status mismatch")
    check(cfg["enabled_strategies"]==["SIFT","LEARNED","REJECT"] and
          cfg["deferred_strategies"]==["UNION","INTERSECTION"],"Unexpected strategy configuration")
    check(fs["output_sha256"]["selector_config.json"]==ps["output_sha256"]["selector_config.json"]==
          ds["config_sha256"]==PINS[CONFIG],"Config lineage mismatch")
    pin_outputs(FULL,fs);pin_outputs(PILOT,ps);pin_outputs(DESIGN,ds);pin_outputs(ANALYSIS,an)
    data=v.js(ANALYSIS+"/source_hashes.json")["data"]
    used=v.js(FULL+"/source_hashes.json")
    check(len(data)==4155 and len(used)==3950,"Source hash counts differ")
    for rel,digest in used.items():
        check(data.get(rel)==digest,"Full data pin not included in Level 9.1: "+rel)
        v.verified(ROOT,rel,digest)
    for rel,digest in v.PINS.items():
        if rel in used: check(used[rel]==digest,"Earlier manifest hash differs")
    for name,digest in l8["output_sha256"].items():
        check(used.get(L8+"/"+name)==digest,"Level 8 output missing from source pins")
    check(used.get(L8+"/summary.json")==PINS[L8+"/summary.json"],"Level 8 lineage mismatch")
    print("Pinned prior summaries, configuration, all full/pilot output hashes and 3950 source hashes: PASS",flush=True)
    return fs,cfg,used


def check_layouts(used,images):
    layouts={}
    manifest=v.index(v.rows(FULL+"/layout_manifest.csv"),lambda x:x["image_id"])
    check(set(manifest)==set(images),"Full layout coverage differs")
    fr={b:v.index(v.rows(run+"/feature_manifest.csv"),lambda x:x["image_id"])
        for b,run in (("sift",v.SIFT),("lightglue",v.SP))}
    for i,r in manifest.items():
        xy={}; counts={}
        check(r["ring"]==images[i]["ring"] and int(r["width"])==int(images[i]["width"]) and
              int(r["height"])==int(images[i]["height"]),"Layout image metadata differs")
        for b in SOURCE_BRANCHES:
            f=fr[b][i]
            rel=v.SIFT+"/"+f["feature_file"] if b=="sift" else f["feature_path"]
            check(r[b+"_feature_path"]==rel and r[b+"_feature_sha256"]==f["feature_sha256"]==used.get(rel),
                  "Layout feature provenance mismatch")
            with np.load(v.safe(ROOT,rel),allow_pickle=False) as z: xy[b]=z["xy"]
            counts[b]=len(xy[b])
            check(counts[b]==int(f["retained"])==int(r[b+"_count"]),"Layout feature count differs")
            v.pixels(xy[b],int(r["width"]),int(r["height"]))
        x=np.vstack((xy["sift"],xy["lightglue"]))
        check(int(r["sift_offset"])==0 and int(r["lightglue_offset"])==counts["sift"] and
              int(r["unified_count"])==len(x),"Layout offset mismatch")
        rel="layouts/"+i+".npz"
        check(r["archive"]==rel and v.sha(v.safe(ROOT,FULL+"/"+rel))==r["archive_sha256"],"Layout archive digest differs")
        z=read_npz(FULL+"/"+rel)
        check(set(z)=={"image_id","xy","sift_count","lightglue_count"} and z["image_id"].item()==i
              and z["sift_count"].item()==counts["sift"] and z["lightglue_count"].item()==counts["lightglue"],
              "Layout NPZ metadata differs")
        array_equal(z["xy"],x,"Layout ordered coordinates")
        layouts[i]=dict(xy=x,counts=counts,source=xy,row=r)
    print("96 layouts reconstructed from 192 original feature archives: PASS",flush=True)
    return layouts


def geometry_payload(row,b,pair,layouts,used,m,g):
    """Reconstruct common inlier rows and offsets directly, including rejected branches."""
    mp=v.MATCH+"/"+m["archive"];gp=v.GEOM+"/"+g["archive"]
    check(row["matching_archive"]==mp and row["geometry_archive"]==gp and
          used.get(mp)==m["archive_sha256"]==g["source_sha256"]==row["matching_archive_sha256"] and
          used.get(gp)==g["archive_sha256"]==row["geometry_archive_sha256"] and
          row["matching_status"]==m["status"] and row["estimation_status"]==g["status"],
          "Matching/geometry provenance mismatch")
    ma,ga=read_npz(mp),read_npz(gp)
    check(set(ma)==v.MATCH_KEYS[b] and set(ga)==v.GEO_KEYS,"Unexpected source archive schema")
    for k in v.BASE: array_equal(ma[k],ga[k],"Matching to geometry/"+k)
    matches=ga["matches"];n=len(matches)
    check(matches.ndim==2 and matches.shape[1]==2 and matches.dtype.kind in "iu","Invalid match index array")
    for j,(side,i) in enumerate(zip("ab",pair)):
        layout=layouts[i];f=layout["row"]
        check(ga["image_id_"+side].item()==i and row["image_id_"+side]==i and
              row["features_"+side]==layout["counts"][b] and row["feature_path_"+side]==f[b+"_feature_path"] and
              row["feature_sha256_"+side]==f[b+"_feature_sha256"],"Feature endpoint provenance mismatch")
        col=matches[:,j]
        check(np.all(col>=0) and np.all(col<layout["counts"][b]),"Native detector index out of bounds")
        array_equal(ga["xy_"+side],layout["source"][b][col],"Native feature coordinates",False)
    k,mask,res=ga["estimation_indices"],ga["inlier_mask"],ga["sampson_px"]
    check(k.ndim==1 and k.dtype.kind in "iu" and len(np.unique(k))==len(k) and np.all(k>=0) and np.all(k<n)
          and mask.dtype==np.bool_ and mask.shape==(n,) and res.shape==(n,),"Unique-inlier source shape differs")
    check(np.array_equal(mask,np.isfinite(res)&(res>=0)&(res<=2)),"Common inlier mask differs")
    good=k[mask[k]]  # preserve source row order
    for key,val,manifest in (("raw_matches",n,"raw"),("unique_matches",len(k),"unique"),
                             ("raw_inliers",int(mask.sum()),"inliers"),("unique_inliers",len(good),"unique_inliers")):
        check(row[key]==val==int(g[manifest]),"Archived support differs "+key)
    if len(good):
        compare(row["sampson_px_unique_inlier_median"],float(np.median(res[good])),"Residual median")
        compare(row["sampson_px_unique_inlier_p90"],float(np.percentile(res[good],90)),"Residual p90")
    else:
        check(row["sampson_px_unique_inlier_median"] is None and row["sampson_px_unique_inlier_p90"] is None,
              "Empty support must have null statistics")
    F=ga["F"]
    check(F.shape==(3,3) and bool(np.isfinite(F).all())==row["f_valid"],"F validity differs")
    if row["f_valid"]:
        sv=np.linalg.svd(F,compute_uv=False)
        check(np.isclose(np.linalg.norm(F),1,rtol=1e-6,atol=1e-8) and sv[1]>0 and sv[2]/sv[1]<1e-6 and
              sv[1]/sv[0]>1e-12,"F rank or normalization mismatch")
        compare(row["f_sv3_over_sv2"],float(sv[2]/sv[1]),"F rank ratio 3/2")
        compare(row["f_sv2_over_sv1"],float(sv[1]/sv[0]),"F rank ratio 2/1")
        # Explicit Sampson equation, no model refitting.
        x=np.column_stack((ga["xy_a"][good],np.ones(len(good))))
        y=np.column_stack((ga["xy_b"][good],np.ones(len(good))))
        fx=(F@x.T).T;fty=(F.T@y.T).T
        den=fx[:,0]**2+fx[:,1]**2+fty[:,0]**2+fty[:,1]**2
        rr=np.sqrt(np.divide(np.einsum("ij,ij->i",y,fx)**2,den,out=np.full(len(good),np.inf),where=den>1e-30))
        check(np.allclose(rr,res[good],rtol=1e-7,atol=1e-8),"Recomputed Sampson residual differs")
    else: check(np.isnan(F).all() and np.isnan(res).all() and not len(good),"Absent F contract mismatch")
    native=matches[good]
    offsets=[0,0] if b=="sift" else [layouts[i]["counts"]["sift"] for i in pair]
    unified=(native.astype(np.uint64)+np.array(offsets,dtype=np.uint64)).astype(np.uint32)
    for j,(side,i) in enumerate(zip("ab",pair)):
        check(np.all(unified[:,j]<len(layouts[i]["xy"])),"Unified index out of bounds")
        array_equal(layouts[i]["xy"][unified[:,j]],ga["xy_"+side][good],"Unified coordinates",False)
        check(len(np.unique(native[:,j]))==len(good) and len(np.unique(ga["xy_"+side][good],axis=0))==len(good),
              "Not one-to-one unique inliers")
    return dict(original_rows=good,native_matches=native,unified_matches=unified,
                xy_a=layouts[pair[0]]["xy"][unified[:,0]],xy_b=layouts[pair[1]]["xy"][unified[:,1]],
                F=np.asarray(F,dtype=float),sampson_px=res[good])


def check_export(e,payload,pid,pair,b,group,space,row,summary):
    rel=group+"/"+pid+".npz"
    want=dict(group=group,pair_id=pid,image_id_a=pair[0],image_id_b=pair[1],branch=b,index_space=space,
              unique_inliers=str(len(payload["native_matches"])),archive=rel,
              archive_sha256=summary["output_sha256"][rel],source_geometry_sha256=row["geometry_archive_sha256"])
    check(e==want,"Correspondence manifest mismatch")
    z=read_npz(FULL+"/"+rel)
    arrays=dict(payload,matches=payload["native_matches"] if space=="native" else payload["unified_matches"],
                pair_id=np.array(pid),image_id_a=np.array(pair[0]),image_id_b=np.array(pair[1]),
                branch=np.array(b),index_space=np.array(space),coordinate_convention=np.array("working_image_xy"))
    check(set(z)==set(arrays),"Export archive schema differs")
    for k in arrays: array_equal(z[k],arrays[k],rel+"/"+k)
    return rel


def support_stats(values):
    x=sorted(values)
    return dict(pairs=len(x),total=sum(x),minimum=min(x) if x else None,
                median=float(statistics.median(x)) if x else None,
                p90=float(np.percentile(x,90)) if x else None,maximum=max(x) if x else None)


def main():
    s,cfg,used=check_provenance()
    images=v.index(v.rows(v.INPUT),lambda x:x["image_id"])
    candidate=v.index(v.rows(v.CAND+"/candidate_pairs.csv"),v.pair)
    recovery=v.index(v.rows(v.CAND+"/recovery_pairs.csv"),v.pair)
    check((len(images),len(candidate),len(recovery))==(96,934,3626) and not set(candidate)&set(recovery)
          and set(candidate)|set(recovery)==set(itertools.combinations(sorted(images),2)),"Candidate partition mismatch")
    ids={v.pid(p):p for p in candidate};rings={i:r["ring"] for i,r in images.items()}
    check(Counter(rings.values())=={"bottom":35,"mid":33,"top":28},"Ring count differs")
    layouts=check_layouts(used,images)
    rows=v.index(v.js(L8+"/branch_features.json"),lambda x:(x["branch"],x["pair_id"]))
    decision=v.index(v.js(FULL+"/decisions.json"),lambda x:x["pair_id"])
    csv_rows=v.index(v.rows(FULL+"/decisions.csv"),lambda x:x["pair_id"])
    check(set(rows)=={(b,i) for b in SOURCE_BRANCHES for i in ids} and
          set(decision)==set(csv_rows)==set(ids),"Decision/branch coverage mismatch")
    manifest=v.index(v.rows(FULL+"/correspondence_manifest.csv"),lambda x:(x["group"],x["pair_id"]))
    check(len(manifest)==1726,"Export manifest count")
    mm={b:v.index(v.rows(v.MATCH+"/"+b+"/match_manifest.csv"),v.pair) for b in SOURCE_BRANCHES}
    gm=v.index(v.rows(v.GEOM+"/geometry_manifest.csv"),lambda x:(x["branch"],x["pair_id"]))
    check(all(set(m)==set(candidate) for m in mm.values()) and set(gm)==set(rows),"Source archive manifest coverage differs")
    pilot_decisions=v.index(v.js(PILOT+"/decisions.json"),lambda x:x["pair_id"])
    pilot_cases=v.index(v.rows(L8P+"/selected_pairs.csv"),lambda x:x["pair_id"])
    check(set(pilot_decisions)==set(pilot_cases) and len(pilot_cases)==16,"Pilot decision coverage")
    rejected={b:Counter() for b in SOURCE_BRANCHES};warnings={b:Counter() for b in SOURCE_BRANCHES}
    counts=Counter();edges={g:set() for g in GROUPS};groups={g:[] for g in GROUPS};actual_exports=set();ring_counts={}
    for j,(pid,pair) in enumerate(sorted(ids.items()),1):
        d=decision[pid];c=candidate[pair]
        rr={b:rows[b,pid] for b in SOURCE_BRANCHES}
        evals={b:branch_policy(rr[b],cfg) for b in SOURCE_BRANCHES}
        ch=choice(evals["sift"],evals["lightglue"],cfg)
        expected=dict(pair_id=pid,image_id_a=pair[0],image_id_b=pair[1],policy_version=cfg["policy_version"],
                      sift=evals["sift"],lightglue=evals["lightglue"],**ch,
                      pilot_case=pilot_cases[pid]["reason"] if pid in pilot_cases else "full",ring_pair=c["ring_pair"])
        payloads={b:geometry_payload(rr[b],b,pair,layouts,used,mm[b][pair],gm[b,pid]) for b in SOURCE_BRANCHES}
        baseline={}
        for b,g in zip(SOURCE_BRANCHES,GROUPS[:2]):
            ev=evals[b];rejected[b].update(ev["rejection_reasons"]);warnings[b].update(ev["diagnostic_warnings"])
            baseline[b]=None
            if ev["eligible"]:
                key=(g,pid);baseline[b]=check_export(manifest[key],payloads[b],pid,pair,b,g,"native",rr[b],s)
                actual_exports.add(key);groups[g].append(len(payloads[b]["native_matches"]));edges[g].add(pair)
        b=ch["selected_branch"];hybrid=None;support=0
        if b is not None:
            key=("hybrid",pid)
            hybrid=check_export(manifest[key],payloads[b],pid,pair,b,"hybrid","unified",rr[b],s)
            support=len(payloads[b]["native_matches"])
            actual_exports.add(key);groups["hybrid"].append(support);edges["hybrid"].add(pair)
        expected.update(baseline_archives=baseline,hybrid_archive=hybrid,selected_unique_inliers=support)
        compare(d,expected,"Independent decision "+pid)
        # CSV is the exact flat projection of JSON, not a second policy.
        flat=dict(pair_id=pid,image_id_a=pair[0],image_id_b=pair[1],pilot_case=d["pilot_case"],
                  ring_pair=d["ring_pair"],strategy=d["strategy"],reason=d["reason"],
                  selected_unique_inliers=d["selected_unique_inliers"],score_gap=d["score_gap"],hybrid_archive=hybrid)
        for b in SOURCE_BRANCHES:
            e=d[b]
            flat.update({b+"_eligible":e["eligible"],b+"_score":e["quality_score"],b+"_inliers":e["inputs"]["unique_inliers"],
                         b+"_rejection_reasons":"|".join(e["rejection_reasons"]),b+"_warnings":"|".join(e["diagnostic_warnings"])})
        check(csv_rows[pid]=={k:"" if x is None else str(x) for k,x in flat.items()},"Decision CSV/JSON differs")
        if pid in pilot_decisions: check(d==pilot_decisions[pid],"Pilot/full decision differs")
        counts[ch["strategy"]]+=1
        ring_counts.setdefault(c["ring_pair"],{k:0 for k in COUNTS})[ch["strategy"]]+=1
        if j%100==0 or j==len(ids): print(f"Independently audited {j}/934 decisions and branch archives",flush=True)
    check(actual_exports==set(manifest) and dict(counts)==COUNTS,"Export coverage or strategy counts differ")
    stats={g:support_stats(groups[g]) for g in GROUPS}
    agg={g:dict(pairs=stats[g]["pairs"],unique_inliers=stats[g]["total"]) for g in GROUPS}
    compare(agg,EXPECTED_GROUPS,"Export totals")
    compare(stats,s["support_statistics"],"Support statistics summary");compare(stats,v.js(FULL+"/support_statistics.json"),"Support statistics file")
    compare(ring_counts,s["ring_strategy_counts"],"Ring strategy counts");compare(ring_counts,v.js(FULL+"/ring_strategy_counts.json"),"Ring strategy file")
    compare({b:dict(rejected[b]) for b in SOURCE_BRANCHES},s["rejection_reasons"],"Rejection counts")
    compare({b:dict(warnings[b]) for b in SOURCE_BRANCHES},s["diagnostic_warnings"],"Warning counts")
    a,b,h=(edges[g] for g in GROUPS)
    check(h==a|b,"Hybrid image graph is not the eligible branch graph union")
    overlap=dict(both_eligible=len(a&b),sift_only_eligible=len(a-b),learned_only_eligible=len(b-a),
                 neither_eligible=len(set(candidate)-h),hybrid_added_vs_learned=len(h-b),hybrid_added_vs_sift=len(h-a))
    compare(overlap,OVERLAP,"Eligibility overlap");compare(overlap,v.js(FULL+"/eligibility_overlap.json"),"Eligibility file")
    graph={g:graph_audit(sorted(images),e,rings) for g,e in {"candidate":set(candidate),**edges}.items()}
    compare(graph,v.js(FULL+"/graph_metrics.json"),"Independent graph diagnostics")
    graph_flat=[dict(graph=g,**{k:x[k] for k in ("edges","components","largest_component","isolated_images",
                 "cross_ring_edges","bridges","articulation_points","degree_min","degree_median","degree_max")}) for g,x in graph.items()]
    compare(graph_flat,s["graph_summary"],"Graph summary")
    check(v.rows(FULL+"/graph_metrics.csv")==[{k:str(x) for k,x in row.items()} for row in graph_flat],"Graph CSV differs")
    check(graph["hybrid"]["components"]==1 and graph["hybrid"]["largest_component"]==96,"Hybrid graph status differs")
    print("Independent graph components, bridges, articulation points and ring edges: PASS",flush=True)
    # Pilot source archive arrays must match full, regardless of ZIP metadata/byte timestamps.
    pl=v.rows(PILOT+"/layout_manifest.csv");pa=v.rows(PILOT+"/correspondence_manifest.csv")
    check(len(pl)==27 and len(pa)==15,"Pilot manifest sizes")
    for row in pl+pa:
        rel=row["archive"];old=read_npz(PILOT+"/"+rel);new=read_npz(FULL+"/"+rel)
        check(set(old)==set(new),"Pilot/full NPZ schema")
        for k in old: array_equal(old[k],new[k],rel+"/"+k)
    print("Pilot/full comparison: 16 decisions, 27 layouts, 15 exports: PASS",flush=True)
    out=ROOT/"runs"/("selector-audit-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(exist_ok=False)
    save(out/"independent_graph_metrics.json",graph)
    result=dict(status="PASS",stage="9.5",object="Buddha-S01",source_run=FULL,
                source_full_summary_sha256=PINS[FULL+"/summary.json"],source_pilot_run=PILOT,
                source_pilot_summary_sha256=PINS[PILOT+"/summary.json"],
                images=96,candidate_pairs=934,branch_records_audited=1868,decisions_audited=934,
                feature_archives_audited=192,layout_archives_audited=96,
                matching_archives_audited=1868,geometry_archives_audited=1868,
                correspondence_archives_audited=1726,pilot_decisions_compared=16,pilot_layouts_compared=27,
                pilot_archives_compared=15,source_data_hashes_verified=3950,recovery_pairs_preserved=3626,
                strategy_counts=COUNTS,export_groups=agg,eligibility_overlap=overlap,graph_summary=graph_flat,
                hybrid_graph_status="CONNECTED_96_OF_96",policy_version=cfg["policy_version"],
                calibration="PROVISIONAL_SINGLE_OBJECT_NOT_VALIDATED",mask_review="PENDING",
                visual_match_review="PENDING",camera_poses="NOT_ESTIMATED",colmap_database="NOT_CREATED",
                deferred_strategies=cfg["deferred_strategies"],independent_audit="PASS",
                verifier_sha256=v.sha(Path(__file__)),numpy=np.__version__,python=sys.version.split()[0],
                output_sha256={"independent_graph_metrics.json":v.sha(out/"independent_graph_metrics.json")})
    save(out/"summary.json",result)
    print("\n===== LEVEL 9.5 INDEPENDENT CHECKPOINT: PASS =====")
    print("Decisions / branch records audited: 934 / 1868")
    print("Features / layouts / output archives audited: 192 / 96 / 1726")
    print("Matching / geometry archives audited: 1868 / 1868")
    print("Source data hashes verified: 3950")
    print("Pilot/full checks: 16 decisions / 27 layouts / 15 archives")
    print("Strategies:",json.dumps(COUNTS))
    print("Export groups:",json.dumps(agg))
    print("Hybrid graph: CONNECTED_96_OF_96; recovery pairs preserved: 3626")
    print("Independent policy, mapping, archive and graph audit: PASS")
    print("Camera poses and database integration remain pending.")
    print("Run:",out.relative_to(ROOT).as_posix())
    print("Summary SHA256:",v.sha(out/"summary.json"))


def self_test():
    cfg=v.js(CONFIG)
    # Validate the independent scoring on simple cases.
    r=dict(branch="sift",matching_status="PASS",estimation_status="ESTIMATED",f_valid=True,
           unique_inliers=200,unique_matches=250,unique_inlier_ratio=.8,
           sampson_px_unique_inlier_median=.4,sampson_px_unique_inlier_p90=1.,
           fg_grid_occupancy_a=.6,fg_grid_occupancy_b=.7,hull_coverage_a=.3,hull_coverage_b=.2,
           boundary_risk_fraction_a=.1,boundary_risk_fraction_b=.1,near_duplicate_fraction_a=0.,
           near_duplicate_fraction_b=0.,f_sv3_over_sv2=1e-10,f_sv2_over_sv1=.3,
           near_zero_unique_flag=False,homography_dominant_legacy=False,h_available=True,
           homography_error=False,nonfinite_residual_count=0,native_common_disagreement_count=0)
    a=branch_policy(r,cfg)
    check(a["eligible"] and math.isclose(a["quality_score"],.7),"Manual score check")
    l=branch_policy(dict(r,branch="lightglue"),cfg)
    check(choice(a,l,cfg)["strategy"]=="LEARNED","Tie ordering check")
    bad=branch_policy(dict(r,unique_inliers=10,unique_matches=20,unique_inlier_ratio=.5),cfg)
    check(not bad["eligible"] and "INSUFFICIENT_UNIQUE_INLIERS" in bad["rejection_reasons"],"Weak support gate")
    check(choice(bad,l,cfg)["strategy"]=="LEARNED" and choice(bad,bad,cfg)["strategy"]=="REJECT","Selection gate check")
    graph=graph_audit(["a","b","c","d"],{("a","b"),("b","c")},{"a":"bottom","b":"bottom","c":"top","d":"mid"})
    check(graph["component_sizes"]==[3,1] and graph["bridges"]==2 and graph["articulation_ids"]==["b"] and
          graph["isolated_ids"]==["d"] and graph["cross_ring_edges"]==1,"Independent graph check")
    print("Level 9.5 independent policy and graph synthetic checks: PASS")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    self_test() if args.self_test else main()
