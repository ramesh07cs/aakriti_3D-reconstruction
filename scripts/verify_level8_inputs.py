"""Aakriti Level 8.1: read-only pinned input audit and proposed feature schema.
No matching, fitting, feature extraction, GPU work or selection.
Run with existing venv: python scripts/verify_level8_inputs.py
"""
import argparse
import csv
import hashlib
import itertools
import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = "runs/"
CAND = R + "candidate-pairs-20261218-162353-574359"
MASK = R + "masking-full-u2net-20261218-145549-645721"
INPUT = R + "pairing-inputs-20261218-161151-801359/input_manifest.csv"
SIFT = R + "sift-features-20261218-170559-065929"
SP = R + "superpoint-features-20261218-173738-896445"
MATCH = R + "matching-full-20261218-181657-630627"
GEOM = R + "geometry-full-20261218-190218-811376"
AUDIT = R + "geometry-audit-20261218-192446-122909/summary.json"
CAT = "data/metadata/catalog-20261218-111125-674518/aakriti.sqlite"
PINS = {
    INPUT: "d14ed10555199daf32aea96e2eebf64a804aee3e05cd24506ee34c9a359b2204",
    CAND+"/candidate_pairs.csv": "fd540e10a0a7dd83765f8588e4f4cf6765f9995b5ac59bbc8f4c5131c4edb2ee",
    CAND+"/recovery_pairs.csv": "589044c5828b9b406262cf762669c1bb5976aaaa1d1363dce8e85bf1b440c0f1",
    MASK+"/mask_manifest.csv": "44b17ff4af43bc80e19c117fd57a09aab4e7b4441835197464eb215800bb5417",
    MASK+"/run.json": "4c0969de62c54f5f1ffce96ad3ea83bf1095bb75c25f309f16b0c12e5cf36c99",
    CAT: "bbe8447b96e3ddd30bf3e1b8d674185103e42080a9ec5edf24b92f3e0eb8a955",
    SIFT+"/feature_manifest.csv": "ca579d365fdcf5bcfc4f421bd42fe2d132f29124e4eefdc5e4b5604c8d4099f5",
    SP+"/feature_manifest.csv": "6b16a04324d67989adda75c18008157daac0167125b0da0f64e73d056a6db037",
    SIFT+"/parameters.json": "10e6543f6c4aced713190177992740ff9f6dc68b06185bc48256fc15042a8ad1",
    SP+"/parameters.json": "5ab9e99e18a1073047190c9cc2feee04f8417579381d8eec1af14e29db1d0533",
    MATCH+"/sift/match_manifest.csv": "17213bb650f909c158fc49c833019c1c507f5226c5249af362e4fe459cb3fee4",
    MATCH+"/lightglue/match_manifest.csv": "c27d893dc69bb59b71afb97bf01f7c845fe693da10d547197f445c9606e45ae1",
    GEOM+"/geometry_manifest.csv": "72d1b876d660e28e651001dd706d5886ef9c0af83c9094140c4b91602a3f19f9",
}
RUNNER = "cc602a5740f29582d6a57a47d1c9e932e4bf73ab362c24fe7ada2e1dbde471da"
VERIFIER = "65795ef617c9a65e446bb2ffe52bc049aae789f2f7b4e6651b7f54b54244220f"
BASE = {"matches","xy_a","xy_b","scores","image_id_a","image_id_b"}
MATCH_KEYS = {
    "sift": BASE | {"distance","second_distance","ratio","knn_indices","knn_distances","knn_ratios","ratio_pass_count"},
    "lightglue": BASE | {"matches0","matches1","matching_scores0","matching_scores1","stop"},
}
GEO_KEYS = BASE | {"F","H","estimation_indices","native_inlier_mask","inlier_mask","sampson_px","homography_mask"}

def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def safe(base, rel):
    p = (base / rel).resolve()
    check(p.is_relative_to(base.resolve()) and p.is_file(), f"Missing or unsafe: {p}")
    return p

def verified(base, rel, digest):
    p = safe(base, rel)
    check(sha(p) == digest, f"Hash mismatch: {p}")
    return p

def rows(rel):
    with safe(ROOT,rel).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def js(rel):
    return json.loads(safe(ROOT,rel).read_text(encoding="utf-8-sig"))

def index(rr,key):
    d = {key(r):r for r in rr}
    check(len(d)==len(rr),"Duplicate manifest row")
    return d

def pair(r):
    return r["image_id_a"],r["image_id_b"]

def pid(p):
    return hashlib.sha256("|".join(p).encode()).hexdigest()

def pixels(xy, w, h):
    check(xy.ndim==2 and xy.shape[1]==2 and np.isfinite(xy).all(), "Invalid xy")
    ix = np.floor(xy.astype(np.float64)+0.5).astype(np.int64)
    check(((xy>=0)&(xy<[w,h])).all() and ((ix>=0)&(ix<[w,h])).all(),"Out-of-bounds xy")
    return ix[:,0],ix[:,1]

def divide(n,d):
    return n/d if d else None

def schema():
    # Explicit field families, expanded into individual columns for each side/statistic.
    fields = {}
    def add(name, unit, limits, definition, nullable=False, kind="number"):
        fields[name] = dict(type=kind,unit=unit,valid_range=limits,definition=definition,nullable=nullable)
    def count(name, desc):
        add(name,"count",[0,None],desc,kind="integer")
    def fraction(name, desc, nullable=True):
        add(name,"fraction",[0,1],desc,nullable)
    def stats(prefix, unit, limits, desc, names=("mean","median","std","rmse","p90","p95")):
        definitions={"mean":"Arithmetic mean","median":"Median","std":"Population standard deviation (ddof=0)",
                     "rmse":"Square root of mean squared value","p90":"90th percentile (linear)",
                     "p95":"95th percentile (linear)","p10":"10th percentile (linear)","min":"Minimum","max":"Maximum"}
        for s in names:
            add(prefix+"_"+s,unit,limits,definitions[s]+" of "+desc,True)
    for n in ("pair_id","branch","image_id_a","image_id_b","preview_id_a","preview_id_b","ring_pair",
              "matching_status","estimation_status","matching_archive","matching_archive_sha256",
              "geometry_archive","geometry_archive_sha256","matching_run","geometry_run",
              "feature_run","candidate_run","mask_run","catalog_sha256"):
        add(n,None,None,"Source identity or provenance: "+n,kind="string")
    fraction("combined_similarity","Pinned candidate combined retrieval similarity",False)
    for side in ("a","b"):
        count("features_"+side,"Retained features for this branch in image "+side)
        for kind in ("feature","mask","png"):
            for suffix in ("path","sha256"):
                add(f"{kind}_{suffix}_{side}",None,None,f"Source {kind} {suffix} for endpoint {side}",kind="string")
        for n,u,lim in (("sharpness","gray-level Laplacian variance",[0,None]),("brightness","gray level",[0,255]),
                        ("contrast","gray-level RMS",[0,255]),("saturation_pct","percent",[0,100])):
            add(n+"_"+side,u,lim,"Pinned catalog global image quality: "+n,True)
        for n,desc in (
            ("grid_occupancy","Distinct occupied full-image 8x8 cells / 64; unique inliers"),
            ("fg_grid_occupancy","Foreground-containing cells with at least one foreground unique inlier / cells containing foreground, full-image 8x8 grid"),
            ("bbox_coverage","Area of unique-inlier axis-aligned bounding rectangle / (W*H)"),
            ("hull_coverage","Unique-inlier convex hull area / (W*H)"),
            ("grid_entropy","Shannon entropy of unique-inlier cell counts / log(64)"),
            ("grid_concentration","Largest unique-inlier grid cell count / unique inlier count"),
            ("near_duplicate_fraction","Unique inlier points with another point in same endpoint at Euclidean distance <= 1 px / unique inlier count"),
            ("fg_match_fraction","Raw matches whose endpoint is foreground / raw matches"),
            ("fg_inlier_fraction","Unique inliers whose endpoint is foreground / unique inliers"),
            ("boundary_risk_fraction","Unique inliers with padded foreground EDT <= 8 px / unique inliers; background has EDT zero; common diagnostic, not descriptor footprint"),
            ("legacy_boundary_risk_fraction","Unique inliers with saved branch-specific feature boundary risk / unique inliers")):
            fraction(n+"_"+side,desc+"; image "+side, nullable=n not in ("grid_occupancy","fg_grid_occupancy","bbox_coverage","hull_coverage"))
        stats("boundary_distance_px_"+side,"px",[0,None],"unique-inlier endpoint foreground distance to nearest zero pixel, including padded image border",("mean","median","min","p10","max"))
    for n in ("raw_matches","unique_matches","raw_inliers","unique_inliers","raw_outliers","unique_outliers",
              "native_common_disagreement_count","homography_unique_inliers","nonfinite_residual_count"):
        count(n,{"homography_unique_inliers":"Unique H forward-transfer support; zero if no H (inspect h_available)","raw_outliers":"Raw matches not in common F support (not proven false)",
                 "unique_outliers":"Estimation-set matches not in common F support",
                 "native_common_disagreement_count":"Native versus common F mask XOR restricted to estimation_indices",
                 "nonfinite_residual_count":"Raw residual entries that are NaN or infinite"}.get(n,n.replace("_"," ")))
    for n,desc in (
        ("raw_inlier_ratio","Raw common inliers/raw matches"),("unique_inlier_ratio","Common inliers on estimation_indices/unique matches"),
        ("duplicate_coordinate_fraction","(raw-unique)/raw; greedy unique endpoints, not duplicate index pairs"),
        ("raw_feature_support","Raw matches/min(features_a,features_b)"),
        ("unique_inlier_feature_support","Unique inliers/min(features_a,features_b)"),
        ("native_common_disagreement_fraction","Native/common XOR count/unique matches"),
        ("homography_unique_ratio","H forward-transfer inliers on estimation_indices/unique matches; missing when H absent"),
        ("fg_match_fraction_both","Raw matches with both endpoints foreground/raw matches"),
        ("fg_inlier_fraction_both","Unique inliers with both endpoints foreground/unique inliers"),
        ("background_leakage_fraction","Raw matches with either endpoint background/raw matches"),
        ("background_inlier_leakage_fraction","Unique inliers with either endpoint background/unique inliers")):
        fraction(n,desc)
    for n,desc in (("f_valid","Finite unit-Frobenius accepted F satisfying rank criteria"),("h_available","Finite stored H"),
                   ("homography_dominant_legacy","Legacy H unique support >= 0.9 F unique support, F support nonzero"),
                   ("minimal_support_flag","Estimated F with unique inliers <15; diagnostic only"),
                   ("near_zero_legacy_flag","Raw common-inlier median Sampson residual <1e-6 px"),
                   ("near_zero_unique_flag","Unique common-inlier median Sampson residual <1e-6 px"),
                   ("homography_error","Source H estimation error")):
        add(n,None,None,desc,n in ("near_zero_legacy_flag","near_zero_unique_flag"),"boolean")
    for i in range(1,4):
        add("f_sv"+str(i),"dimensionless",[0,1.0000001],"Descending singular value of normalized stored F",True)
    for n in ("f_sv3_over_sv2","f_sv2_over_sv1"):
        fraction(n,"Ratio of descending singular values of normalized F")
    add("f_numerical_rank","count",[0,3],"np.linalg.matrix_rank of stored F; separate from Level 7 tolerance ratios",True,"integer")
    for subset in ("raw_all","raw_inlier","unique_inlier"):
        stats("sampson_px_"+subset,"px",[0,None],"finite square-root Sampson distances in "+subset)
    for prefix in ("sift_distance","sift_second_distance","sift_ratio","sift_score","lightglue_score"):
        for subset in (("raw","raw_inlier") if prefix.startswith("sift") else ("raw","raw_inlier","raw_outlier")):
            stats(prefix+"_"+subset,"descriptor L2" if "distance" in prefix else "dimensionless",
                  [0,None] if "distance" in prefix else [0,1],prefix+" in "+subset,
                  ("mean","median","std","min","max","p10","p90","p95"))
    for n in ("matching_seconds","geometry_seconds"):
        add(n,"s",[0,None],"Recorded source runtime, not controlled benchmark")
    return dict(version="8.1-proposed-v1",branch_records=1868,paired_records=934,
        branch_key=["branch","pair_id"],paired_key=["pair_id"],
        paired_layout="One row per pair; shared context once; all branch-specific columns prefixed sift_ or lightglue_; no selection.",
        paired_diagnostics={f"delta_{n}": {"definition":"LightGlue minus SIFT; null if either input null", "unit":fields[n]["unit"]}
                            for n in ("raw_matches","unique_inliers","unique_inlier_ratio","sampson_px_unique_inlier_median",
                                      "fg_grid_occupancy_a","fg_grid_occupancy_b","hull_coverage_a","hull_coverage_b")},
        missing={"csv":"empty field","json":None,"undefined_ratio":"null when denominator zero",
                 "empty_statistics":"null","absent_model":"null residual/rank statistics; stored support count remains zero",
                 "branch_specific":"null for other branch","nonfinite":"exclude from residual summaries and count separately",
                 "empty_spatial":"occupancy, bbox, hull = 0 for no inliers; entropy/concentration/near-duplicate fractions null"},
        coordinates="Zero-based x,y in working PNG; mask sample floor(x+0.5), floor(y+0.5), row=y col=x; foreground=255.",
        grid="Use rounded pixel indices for both occupied cells and foreground cell eligibility; cell=(floor(8*x/W),floor(8*y/H)).",
        definitions={"unique":"Level 7 estimation_indices: score-ordered greedy uniqueness at both endpoints",
                     "inlier":"Level 7 common threshold <=2 px; not independently true correspondence",
                     "boundary":"Distance transform of binary mask padded with 1 pixel of zero, L2 precise; background=0.",
                     "near_duplicate":"Within 1 working px; distinct from exact greedy coordinate deduplication; single point fraction 0.",
                     "confidence":"SIFT score=1-Lowe ratio; LightGlue scores not calibrated probabilities or mutually comparable.",
                     "sampson":"sqrt((x_b^T F x_a)^2 / (||(F x_a)[:2]||^2 + ||(F^T x_b)[:2]||^2)); px; square is px^2.",
                     "homography":"Forward one-way transfer error <=2 px; not equivalent to F residual.",
                     "outlier":"Complement of common mask, not ground truth; missing model means no verified support.",
                     "spatial":"Use estimation_indices restricted to common inliers. Bbox/hull areas continuous pixel coordinates, zero for degenerate sets.",
                     "no_labels":"No pose, metric accuracy, labels, or pair acceptance available."},fields=fields)

def tests():
    assert divide(0,0) is None and divide(0,3)==0
    x,y=pixels(np.array([[0.,0.],[2.49,1.5]]),3,3)
    assert x.tolist()==[0,2] and y.tolist()==[0,2]
    assert pixels(np.empty((0,2)),4,4)[0].size==0
    try:
        pixels(np.array([[2.5,0]]),3,3)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Rounding bound not tested")
    s=schema()
    assert s["fields"]["raw_inlier_ratio"]["nullable"]
    json.dumps(s,allow_nan=False)

def main():
    import cv2
    tests()
    cv2.setNumThreads(1)
    checked = dict(PINS)
    for rel,digest in PINS.items():
        verified(ROOT,rel,digest)
    print("Pinned manifests and catalog: PASS",flush=True)
    audit=js(AUDIT)
    check(audit["status"]=="PASS" and audit["archive_integrity"]=="PASS" and
          audit["geometry_manifest_sha256"]==PINS[GEOM+"/geometry_manifest.csv"] and
          audit["verifier_sha256"]==VERIFIER and audit["geometry_archives_audited"]==1868 and
          audit["matching_archives_audited"]==1868 and audit["geometry_run"]==GEOM,"Level 7 audit mismatch")
    checked[AUDIT]=sha(ROOT/AUDIT)
    for rel in (R+"matching-inputs-20261218-181030-166443/summary.json",
                R+"matching-audit-20261218-182853-742808/summary.json",
                R+"geometry-inputs-20261218-185154-987453/summary.json"):
        check(js(rel)["status"]=="PASS","Prerequisite not passed: "+rel)
        checked[rel]=sha(ROOT/rel)
    for rel,digest in js(R+"matching-inputs-20261218-181030-166443/summary.json")["pinned_hashes"].items():
        verified(ROOT,rel,digest)
        checked[rel]=digest
    gsum=js(GEOM+"/summary.json")
    check(gsum["status"]=="PASS" and gsum["mode"]=="full" and gsum["script_sha256"]==RUNNER and
          (gsum["opencv"],gsum["seed"],gsum["threads"],gsum["confidence"],gsum["max_iterations"])==
          ("4.11.0",42,1,.999,10000),"Geometry run settings mismatch")
    checked[GEOM+"/summary.json"]=sha(ROOT/(GEOM+"/summary.json"))
    # Git may convert LF to CRLF. Record exact and normalized hashes; never change source files.
    scripts={}
    for name,expected in (("run_level7_geometry.py",RUNNER),("verify_level7_checkpoint.py",VERIFIER)):
        p=safe(ROOT,"scripts/"+name); raw=p.read_bytes()
        actual=hashlib.sha256(raw).hexdigest()
        lf=hashlib.sha256(raw.replace(b"\r\n",b"\n")).hexdigest()
        check(expected in (actual,lf),"Source script differs beyond LF/CRLF: "+name)
        scripts[name]=dict(raw_sha256=actual,lf_sha256=lf,expected_sha256=expected,raw_match=actual==expected)
    inputs=index(rows(INPUT),lambda x:x["image_id"])
    c=index(rows(CAND+"/candidate_pairs.csv"),pair)
    rec=index(rows(CAND+"/recovery_pairs.csv"),pair)
    check(len(inputs)==96 and len(c)==934 and len(rec)==3626 and
          all(a<b for a,b in list(c)+list(rec)) and not set(c)&set(rec) and
          set(c)|set(rec)==set(itertools.combinations(sorted(inputs),2)),"Pair partition invalid")
    with sqlite3.connect((ROOT/CAT).resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as conn:
        q=conn.execute("SELECT image_id,sharpness,brightness,contrast,saturation_pct FROM quality").fetchall()
    check(len(q)==96 and {r[0] for r in q}==set(inputs),"Catalog quality coverage mismatch")
    quality_missing=dict(zip(("sharpness","brightness","contrast","saturation_pct"),[sum(r[i] is None for r in q) for i in range(1,5)]))
    masks,features={},{}
    for i,r in inputs.items():
        w,h=int(r["width"]),int(r["height"])
        p=verified(ROOT,r["png_path"],r["sha256"])
        mp=verified(ROOT,r["mask_path"],r["mask_sha256"])
        im=cv2.imread(str(p),cv2.IMREAD_COLOR)
        m=cv2.imread(str(mp),cv2.IMREAD_UNCHANGED)
        check(im is not None and im.shape[:2]==(h,w) and m is not None and m.shape==(h,w) and
              m.dtype==np.uint8 and set(np.unique(m))=={0,255},"Image/mask grid invalid: "+i)
        masks[i]=m
    print("96 working images and binary masks: PASS",flush=True)
    feature_totals={}
    for branch,run in (("sift",SIFT),("lightglue",SP)):
        fm=index(rows(run+"/feature_manifest.csv"),lambda r:r["image_id"])
        check(set(fm)==set(inputs),"Feature image coverage")
        for i,r in fm.items():
            p=verified(ROOT/run,r["feature_file"],r["feature_sha256"]) if branch=="sift" else verified(ROOT,r["feature_path"],r["feature_sha256"])
            with np.load(p,allow_pickle=False) as z:
                xy=z["xy"]; w,h=int(inputs[i]["width"]),int(inputs[i]["height"])
                x,y=pixels(xy,w,h)
                check(z["image_size_wh"].tolist()==[w,h] and len(xy)==int(r["retained"]) and
                      (masks[i][y,x]==255).all(),"Feature mask/dimension mismatch: "+i)
                check(r["status"]=="PASS","Feature row failed: "+i)
                check(z["boundary_risk"].shape==(len(xy),) and z["boundary_risk"].dtype==np.bool_ and
                      z["boundary_distance_px"].shape==(len(xy),) and np.isfinite(z["boundary_distance_px"]).all() and
                      (z["boundary_distance_px"]>=0).all(),"Boundary metadata mismatch: "+i)
                features[branch,i]=xy
        feature_totals[branch]=sum(len(features[branch,i]) for i in inputs)
    check(feature_totals=={"sift":371946,"lightglue":339043},"Feature totals changed")
    print("192 feature archives, coordinates and mask membership: PASS",flush=True)
    geom=index(rows(GEOM+"/geometry_manifest.csv"),lambda r:(r["branch"],r["pair_id"]))
    check(set(geom)=={(b,pid(p)) for b in MATCH_KEYS for p in c},"Geometry identities")
    report={}
    for branch in MATCH_KEYS:
        source=index(rows(MATCH+"/"+branch+"/match_manifest.csv"),pair)
        check(set(source)==set(c),"Matching identity mismatch")
        totals=Counter()
        statuses=Counter()
        for j,p in enumerate(c,1):
            r=source[p]; g=geom[branch,pid(p)]
            try:
                check(all(r[key]==c[p][key] for key in ("ring_pair","combined_similarity","preview_id_a","preview_id_b")), "Candidate context mismatch")
                check(r["status"]=="PASS" and r["pair_id"]==pid(p) and g["method"]=="USAC_MAGSAC" and
                      float(g["threshold_px"])==2 and g["acceptance"]=="NOT_ASSESSED","Unexpected pair status")
                a=verified(ROOT/MATCH,r["archive"],r["archive_sha256"])
                b=verified(ROOT/GEOM,g["archive"],g["archive_sha256"])
                check(g["source_sha256"]==r["archive_sha256"],"Archive lineage")
                with np.load(a,allow_pickle=False) as m,np.load(b,allow_pickle=False) as z:
                    check(set(m.files)==MATCH_KEYS[branch] and set(z.files)==GEO_KEYS,"Archive keys changed")
                    check(all(np.array_equal(m[k],z[k]) for k in BASE),"Arrays differ between runs")
                    check(tuple(str(m["image_id_"+s].item()) for s in "ab")==p,"Wrong pair metadata")
                    n=len(m["matches"]); k=z["estimation_indices"]; mask=z["inlier_mask"]; native=z["native_inlier_mask"]
                    check(m["matches"].shape==(n,2) and np.issubdtype(m["matches"].dtype,np.integer),"Match shape")
                    for side,i in enumerate(p):
                        xy=features[branch,i]; idx=m["matches"][:,side]
                        check(((idx>=0)&(idx<len(xy))).all() and len(np.unique(idx))==n and
                              np.array_equal(xy[idx],m["xy_"+"ab"[side]]) and
                              int(r["features_"+"ab"[side]])==len(xy),"Feature index/coordinate mismatch")
                    check(k.ndim==1 and np.issubdtype(k.dtype,np.integer) and
                          ((k>=0)&(k<n)).all() and len(np.unique(k))==len(k),"Invalid estimation subset")
                    check(all(z[f].shape==(n,) and z[f].dtype==np.bool_ for f in
                              ("native_inlier_mask","inlier_mask","homography_mask")),"Mask array schema")
                    check(z["F"].shape==z["H"].shape==(3,3) and z["sampson_px"].shape==(n,),"Geometry array schema")
                    check((n,len(k),int(mask.sum()),int(mask[k].sum()))==
                          tuple(int(g[f]) for f in ("raw","unique","inliers","unique_inliers")) and n==int(r["match_count"]),"Support counts")
                    for field in (("scores","distance","second_distance","ratio") if branch=="sift" else ("scores",)):
                        v=m[field]; check(v.shape==(n,) and np.isfinite(v).all() and (v>=0).all(),"Confidence schema: "+field)
                    check((m["scores"]<=1).all(),"Score outside [0,1]")
                    if branch=="sift":
                        check((m["second_distance"]>0).all() and (m["ratio"]<=.7500002).all() and
                              np.allclose(m["distance"]/m["second_distance"],m["ratio"],rtol=1e-5,atol=1e-7) and
                              np.allclose(1-m["ratio"],m["scores"],rtol=1e-5,atol=1e-7),"SIFT confidence definition")
                    if g["status"]=="ESTIMATED":
                        check(np.isfinite(z["F"]).all() and np.array_equal(mask,np.isfinite(z["sampson_px"])&(z["sampson_px"]<=2)),"F/mask mismatch")
                    else:
                        check(np.isnan(z["F"]).all() and np.isnan(z["sampson_px"]).all() and not mask.any(),"Failed model residuals/support")
                    for v in (r["seconds"],g["seconds"]):
                        check(np.isfinite(float(v)) and float(v)>=0,"Invalid runtime")
                    totals.update(raw=n,unique=len(k),raw_inliers=int(mask.sum()),unique_inliers=int(mask[k].sum()),
                                  native_common_disagreements=int((native[k]!=mask[k]).sum()),zero_matches=int(n==0),
                                  nonfinite_residuals=int((~np.isfinite(z["sampson_px"])).sum()))
                    statuses[g["status"]]+=1
            except Exception as e:
                raise RuntimeError(f"{branch} {g['label']} {pid(p)}: {e}") from e
            if j%200==0 or j==934:
                print(f"{branch}: verified {j}/934",flush=True)
        expected=(34608,33228,20041,19030,0,0,666) if branch=="sift" else (717917,717917,499644,499644,5,1,867)
        actual=tuple(totals[f] for f in ("raw","unique","raw_inliers","unique_inliers","native_common_disagreements","zero_matches"))+(statuses["ESTIMATED"],)
        check(actual==expected,"Verified Level 7 totals changed: "+branch)
        report[branch]=dict(totals=totals,statuses=statuses)
    out=ROOT/"runs"/("pair-quality-inputs-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(exist_ok=False)
    def dump(name,obj):
        (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    dump("feature_schema.json",schema())
    result=dict(status="PASS",stage="8.1",candidate_pairs=934,recovery_pairs=3626,
                matching_archives=1868,geometry_archives=1868,feature_archives=192,images=96,
                mask_review="PENDING",feature_totals=feature_totals,quality_missing=quality_missing,
                branches=report,pinned_hashes=checked,source_script_hashes=scripts,
                schema_sha256=sha(out/"feature_schema.json"),verifier_sha256=sha(Path(__file__)),
                numpy=np.__version__,opencv=cv2.__version__,python=sys.version.split()[0],
                feature_extraction="NOT_RUN",pair_acceptance="NOT_ASSESSED")
    dump("summary.json",result)
    print("===== LEVEL 8.1 INPUT VERIFICATION: PASS =====")
    print(json.dumps({k:v for k,v in result.items() if k not in ("pinned_hashes","source_script_hashes")},indent=2))
    print("Run:",out.relative_to(ROOT).as_posix())

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        tests()
        print("Level 8.1 synthetic helper/schema tests: PASS")
    else:
        main()
