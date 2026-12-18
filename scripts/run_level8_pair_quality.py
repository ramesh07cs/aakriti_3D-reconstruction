"""Level 8.2 pilot / 8.3 full extraction from pinned Level 8.1 files."""
import argparse
import csv
import hashlib
import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy
from scipy.ndimage import distance_transform_edt
from PIL import Image
import verify_level8_inputs as v

ROOT=v.ROOT
sys.path.insert(0,str(ROOT/"src"))
from aakriti.pair_quality import endpoint_context, extract, validate

INPUT_RUN="runs/pair-quality-inputs-20261218-194148-051903"
SCHEMA_SHA="3b85525fadda7772b50e2ae4bb7569d6c2bfba6653322fe368726c4942786fe9"
SUMMARY_SHA="7f180ed81dbf2d62ad5e8a5f9ff6af37b232aa2fc2207eb70ca626793d51518d"
VERIFIER_SHA="b0c01b74be458096a6c6cdf186c215e7b5b8dffa036cca341f98d8a2621d3188"
BRANCH_RUN={"sift":v.SIFT,"lightglue":v.SP}
QUALITY=("sharpness","brightness","contrast","saturation_pct")
SHARED={"pair_id","image_id_a","image_id_b","preview_id_a","preview_id_b","ring_pair","combined_similarity","candidate_run","mask_run","catalog_sha256"}
SHARED.update(f"{k}_{s}" for s in "ab" for k in (*QUALITY,"mask_path","mask_sha256","png_path","png_sha256"))

def boolean(s):
    if s not in ("True","False","true","false","1","0"): raise ValueError(f"Invalid boolean {s}")
    return s in ("True","true","1")

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def csv_write(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def choose(c,g):
    """Deterministic diagnostic sampling; never acceptance or training labels."""
    selected={}
    def take(reason,pool,key=lambda p:p,reverse=False):
        pool=sorted(pool,key=lambda p:(key(p),p),reverse=reverse)
        for p in pool:
            if p not in selected:
                selected[p]=reason; return
    def rec(b,p): return g[b,v.pid(p)]
    def count(b,p): return int(rec(b,p)["unique_inliers"])
    def ok(b,p): return rec(b,p)["status"]=="ESTIMATED"
    for b in BRANCH_RUN:
        take(b+"_strong",c,lambda p:count(b,p),True)
        take(b+"_weak_estimated",[p for p in c if ok(b,p)],lambda p:count(b,p))
        take(b+"_near_zero",[p for p in c if ok(b,p) and rec(b,p)["median_px"] and float(rec(b,p)["median_px"])<1e-6],lambda p:float(rec(b,p)["median_px"]))
        take(b+"_no_model",[p for p in c if rec(b,p)["status"]=="NO_MODEL"])
        take(b+"_insufficient",[p for p in c if rec(b,p)["status"]=="INSUFFICIENT"])
    # Include the known zero-match pair even if already selected.
    for p in c:
        if int(rec("lightglue",p)["raw"])==0: selected[p]="lightglue_zero_matches"
    for b,o in (("sift","lightglue"),("lightglue","sift")):
        take(b+"_only_estimated",[p for p in c if ok(b,p) and not ok(o,p)],lambda p:count(b,p),True)
    take("both_estimated",[p for p in c if all(ok(b,p) for b in BRANCH_RUN)],lambda p:count("sift",p)+count("lightglue",p),True)
    take("neither_estimated",[p for p in c if not any(ok(b,p) for b in BRANCH_RUN)])
    # Fill up to 16; all pairs are distinct and both branches are always extracted.
    for p in sorted(c,key=lambda p:(float(c[p]["combined_similarity"]),p)):
        if len(selected)>=16: break
        selected.setdefault(p,"low_retrieval_similarity")
    return selected

def pair_row(s,l,schema):
    out={}
    for k in schema["fields"]:
        if k in SHARED:
            v.check(s[k]==l[k],f"Shared pair context mismatch: {k}")
            out[k]=s[k]
        elif k!="branch":
            out["sift_"+k]=s[k]; out["lightglue_"+k]=l[k]
    for k in schema["paired_diagnostics"]:
        field=k.removeprefix("delta_")
        out[k]=None if s[field] is None or l[field] is None else l[field]-s[field]
    return out

def load_npz(path):
    with np.load(path,allow_pickle=False) as z: return {k:z[k] for k in z.files}

def main(mode,pilot_run):
    schema_path=v.verified(ROOT,INPUT_RUN+"/feature_schema.json",SCHEMA_SHA)
    summary_path=v.verified(ROOT,INPUT_RUN+"/summary.json",SUMMARY_SHA)
    v.verified(ROOT,"scripts/verify_level8_inputs.py",VERIFIER_SHA)
    schema=json.loads(schema_path.read_text(encoding="utf-8-sig"))
    prior=json.loads(summary_path.read_text(encoding="utf-8-sig"))
    v.check(prior["status"]=="PASS" and prior["schema_sha256"]==SCHEMA_SHA and prior["verifier_sha256"]==VERIFIER_SHA,"Invalid input run")
    module_path=ROOT/"src/aakriti/pair_quality.py"
    if mode=="full":
        v.check(bool(pilot_run),"Full mode requires --pilot-run from approved 8.2 pilot")
        p=v.js(pilot_run+"/summary.json")
        v.check(p["status"]=="PASS" and p["mode"]=="pilot" and p["schema_sha256"]==SCHEMA_SHA and p["runner_sha256"]==v.sha(Path(__file__)) and p["module_sha256"]==v.sha(module_path),"Pilot incompatible")
        for name,digest in p["output_sha256"].items(): v.verified(ROOT,pilot_run+"/"+name,digest)
    for rel,digest in prior["pinned_hashes"].items(): v.verified(ROOT,rel,digest)
    inputs=v.index(v.rows(v.INPUT),lambda r:r["image_id"])
    candidates=v.index(v.rows(v.CAND+"/candidate_pairs.csv"),v.pair)
    geom=v.index(v.rows(v.GEOM+"/geometry_manifest.csv"),lambda r:(r["branch"],r["pair_id"]))
    manifests={b:v.index(v.rows(v.MATCH+"/"+b+"/match_manifest.csv"),v.pair) for b in BRANCH_RUN}
    fm={b:v.index(v.rows(run+"/feature_manifest.csv"),lambda r:r["image_id"]) for b,run in BRANCH_RUN.items()}
    with sqlite3.connect((ROOT/v.CAT).resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as conn:
        quality={r[0]:dict(zip(QUALITY,r[1:])) for r in conn.execute("SELECT image_id,sharpness,brightness,contrast,saturation_pct FROM quality")}
    selected=choose(candidates,geom) if mode=="pilot" else {p:"full" for p in sorted(candidates)}
    v.check(len(selected)==(16 if mode=="pilot" else 934),"Unexpected pair count")
    # EDT only once per image; discard full-resolution transform after sampling both feature sets.
    context={}; provenance={}
    for i in sorted({i for p in selected for i in p}):
        inp=inputs[i]
        v.verified(ROOT,inp["png_path"],inp["sha256"])
        mp=v.verified(ROOT,inp["mask_path"],inp["mask_sha256"])
        with Image.open(mp) as im: mask=np.array(im)
        v.check(mask.shape==(int(inp["height"]),int(inp["width"])) and mask.dtype==np.uint8 and set(np.unique(mask))=={0,255},"Invalid mask")
        edt=distance_transform_edt(np.pad(mask==255,1))[1:-1,1:-1]
        for b,run in BRANCH_RUN.items():
            r=fm[b][i]
            fp=v.verified(ROOT/run,r["feature_file"],r["feature_sha256"]) if b=="sift" else v.verified(ROOT,r["feature_path"],r["feature_sha256"])
            with np.load(fp,allow_pickle=False) as z:
                xy=z["xy"]; legacy=z["boundary_risk"]
                v.check(len(xy)==int(r["retained"]) and legacy.shape==(len(xy),) and legacy.dtype==np.bool_,"Invalid feature metadata")
                context[b,i]=endpoint_context(mask,xy,legacy,edt)
                v.check(context[b,i]["fg"].all(),"Feature outside mask")
            provenance[b,i]=dict(feature_path=fp.relative_to(ROOT).as_posix(),feature_sha256=r["feature_sha256"],
                                  mask_path=inp["mask_path"],mask_sha256=inp["mask_sha256"],png_path=inp["png_path"],png_sha256=inp["sha256"])
        del edt
    rows=[]; paired=[]; selections=[]
    for j,(p,reason) in enumerate(selected.items(),1):
        c=candidates[p]; pid=v.pid(p); br={}
        selections.append(dict(pair_id=pid,image_id_a=p[0],image_id_b=p[1],preview_id_a=c["preview_id_a"],preview_id_b=c["preview_id_b"],reason=reason))
        for b,run in BRANCH_RUN.items():
            m=manifests[b][p]; g=geom[b,pid]
            mp=v.verified(ROOT/v.MATCH,m["archive"],m["archive_sha256"])
            gp=v.verified(ROOT/v.GEOM,g["archive"],g["archive_sha256"])
            ma=load_npz(mp); ga=load_npz(gp)
            v.check(set(ma)==v.MATCH_KEYS[b] and set(ga)==v.GEO_KEYS and g["source_sha256"]==m["archive_sha256"] and all(np.array_equal(ma[k],ga[k]) for k in v.BASE),"Archive contract mismatch")
            ca,cb=(context[b,i] for i in p)
            for side,jj,ctx in (("a",0,ca),("b",1,cb)):
                v.check(np.array_equal(ctx["xy"][ma["matches"][:,jj]],ma["xy_"+side]),"Feature coordinates mismatch")
            row=extract(b,ma,ga,ca,cb,g["status"],boolean(g["homography_error"]))
            for field,source in (("raw_matches","raw"),("unique_matches","unique"),("raw_inliers","inliers"),("unique_inliers","unique_inliers"),("homography_unique_inliers","homography_unique_inliers")):
                v.check(row[field]==int(g[source]),f"Support mismatch: {b}/{pid}/{field}")
            v.check(row["homography_dominant_legacy"]==boolean(g["homography_dominant"]),"H dominance mismatch")
            row.update(pair_id=pid,branch=b,image_id_a=p[0],image_id_b=p[1],ring_pair=c["ring_pair"],
                       preview_id_a=c["preview_id_a"],preview_id_b=c["preview_id_b"],combined_similarity=float(c["combined_similarity"]),
                       matching_status=m["status"],estimation_status=g["status"],matching_archive=mp.relative_to(ROOT).as_posix(),
                       geometry_archive=gp.relative_to(ROOT).as_posix(),matching_archive_sha256=m["archive_sha256"],geometry_archive_sha256=g["archive_sha256"],
                       matching_run=v.MATCH,geometry_run=v.GEOM,feature_run=run,candidate_run=v.CAND,mask_run=v.MASK,catalog_sha256=v.PINS[v.CAT],
                       matching_seconds=float(m["seconds"]),geometry_seconds=float(g["seconds"]))
            for side,i in zip("ab",p):
                row[f"features_{side}"]=len(context[b,i]["xy"])
                for k,val in {**provenance[b,i],**quality[i]}.items(): row[f"{k}_{side}"]=val
            validate(row,schema)
            row={k:row[k] for k in schema["fields"]}
            rows.append(row); br[b]=row
        paired.append(pair_row(br["sift"],br["lightglue"],schema))
        if mode=="pilot" or j%100==0 or j==len(selected): print(f"Pairs: {j}/{len(selected)}",flush=True)
    totals={}
    mapping={"raw":"raw_matches","unique":"unique_matches","raw_inliers":"raw_inliers","unique_inliers":"unique_inliers","native_common_disagreements":"native_common_disagreement_count","nonfinite_residuals":"nonfinite_residual_count"}
    for b in BRANCH_RUN:
        rr=[r for r in rows if r["branch"]==b]
        t={k:sum(r[f] for r in rr) for k,f in mapping.items()}
        t["zero_matches"]=sum(r["raw_matches"]==0 for r in rr)
        totals[b]=dict(totals=t,statuses=dict(Counter(r["estimation_status"] for r in rr)))
        if mode=="full": v.check(totals[b]==prior["branches"][b],"Full totals differ: "+b)
    out=ROOT/"runs"/("pair-quality-"+mode+"-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(exist_ok=False)
    csv_write(out/"branch_features.csv",rows)
    csv_write(out/"paired_features.csv",paired)
    csv_write(out/"selected_pairs.csv",selections)
    dump(out/"branch_features.json",rows); dump(out/"paired_features.json",paired)
    (out/"feature_schema.json").write_bytes(schema_path.read_bytes())
    report=dict(status="PASS",stage="8.2" if mode=="pilot" else "8.3",mode=mode,
                input_run=INPUT_RUN,pilot_run=pilot_run,branch_records=len(rows),paired_records=len(paired),
                fields_per_branch=len(schema["fields"]),paired_fields=len(paired[0]),recovery_pairs_preserved=3626,
                schema_sha256=SCHEMA_SHA,runner_sha256=v.sha(Path(__file__)),module_sha256=v.sha(module_path),
                numpy=np.__version__,scipy=scipy.__version__,python=sys.version.split()[0],
                mask_review="PENDING",pair_acceptance="NOT_ASSESSED",branches=totals,
                pilot_cases=selections if mode=="pilot" else None,
                output_sha256={f.name:v.sha(f) for f in sorted(out.iterdir())})
    dump(out/"summary.json",report)
    print("===== LEVEL "+report["stage"]+" EXTRACTION: PASS =====")
    print(json.dumps({k:val for k,val in report.items() if k not in ("pilot_cases","output_sha256")},indent=2))
    print("Run:",out.relative_to(ROOT).as_posix())

def self_test():
    mask=np.full((16,16),255,np.uint8)
    xy=np.array([[2.,2.],[2.5,2.],[12.,12.]])
    c=endpoint_context(mask,xy,np.array([False,True,False]))
    m={"matches":np.array([[0,0],[1,1],[2,2]]),"scores":np.array([.8,.6,.4])}
    g={"F":np.full((3,3),np.nan),"H":np.full((3,3),np.nan),"estimation_indices":np.arange(3),
       "inlier_mask":np.zeros(3,bool),"native_inlier_mask":np.zeros(3,bool),"homography_mask":np.zeros(3,bool),"sampson_px":np.full(3,np.nan)}
    r=extract("lightglue",m,g,c,c,"INSUFFICIENT",False)
    assert r["raw_matches"]==3 and r["raw_inlier_ratio"]==0 and r["sampson_px_raw_all_mean"] is None
    assert r["grid_occupancy_a"]==0 and r["grid_entropy_a"] is None and r["sift_score_raw_mean"] is None
    assert r["lightglue_score_raw_outlier_median"]==.6
    g.update(F=np.diag([.6,.8,0.]),inlier_mask=np.ones(3,bool),native_inlier_mask=np.array([True,True,False]),sampson_px=np.array([0.,.5,1.]))
    r=extract("lightglue",m,g,c,c,"ESTIMATED",False)
    assert r["near_duplicate_fraction_a"]==2/3 and r["native_common_disagreement_count"]==1 and r["sampson_px_unique_inlier_median"]==.5
    assert r["f_numerical_rank"]==2 and r["fg_inlier_fraction_both"]==1 and r["boundary_distance_px_a_min"]==3
    assert np.isclose(r["hull_coverage_a"],2.5/256)
    m["matches"]=np.empty((0,2),int); m["scores"]=np.empty(0)
    for k in ("inlier_mask","native_inlier_mask","homography_mask"): g[k]=np.empty(0,bool)
    g.update(F=np.full((3,3),np.nan),estimation_indices=np.empty(0,int),sampson_px=np.empty(0))
    r=extract("lightglue",m,g,c,c,"INSUFFICIENT",False)
    assert r["raw_inlier_ratio"] is None and r["near_duplicate_fraction_a"] is None
    print("Level 8.2 synthetic tests: PASS")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("pilot","full"),default="pilot")
    parser.add_argument("--pilot-run")
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test: self_test()
    else: main(args.mode,args.pilot_run)
