"""Aakriti 8.4 independent read-only numerical audit.
No import of Level 8 extraction runner or pair_quality module; no fitting or selection.
"""
import argparse
import csv
import json
import math
import sqlite3
import itertools
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
import verify_level8_inputs as v

ROOT=v.ROOT
FULL="runs/pair-quality-full-20261218-195809-989940"
PILOT="runs/pair-quality-pilot-20261218-195535-736736"
INPUT="runs/pair-quality-inputs-20261218-194148-051903"
PINS={
    FULL+"/summary.json":"688aceb711fc83cfc137586c0ace352f79f86ca95920f6e46fd69b13f81ce0b3",
    INPUT+"/summary.json":"7f180ed81dbf2d62ad5e8a5f9ff6af37b232aa2fc2207eb70ca626793d51518d",
    INPUT+"/feature_schema.json":"3b85525fadda7772b50e2ae4bb7569d6c2bfba6653322fe368726c4942786fe9",
    "scripts/run_level8_pair_quality.py":"836b968e4e8768534d0c7302ce5328ca8df4484ce95018e97cbbec384da366c0",
    "src/aakriti/pair_quality.py":"cf9fd113ebc042b1e23232929a6b1c75e1f3129449ad59d3abe3b4499618e516",
    "scripts/verify_level8_inputs.py":"b0c01b74be458096a6c6cdf186c215e7b5b8dffa036cca341f98d8a2621d3188",
}
RUNS={"sift":v.SIFT,"lightglue":v.SP}
QUAL=("sharpness","brightness","contrast","saturation_pct")
SHARED={"pair_id","image_id_a","image_id_b","preview_id_a","preview_id_b","ring_pair","combined_similarity",
        "candidate_run","mask_run","catalog_sha256"}
SHARED|={f"{k}_{s}" for s in "ab" for k in (*QUAL,"mask_path","mask_sha256","png_path","png_sha256")}
FILES={"branch_features.csv","branch_features.json","paired_features.csv","paired_features.json","selected_pairs.csv","feature_schema.json"}

def check(ok,msg):
    if not ok: raise RuntimeError(msg)

def eq(actual,expected,key):
    # Strict null, bool, integer and string equality; floating operations may differ by rounding.
    if type(expected) is float:
        ok=type(actual) in (float,int) and math.isfinite(actual) and math.isclose(actual,expected,rel_tol=1e-8,abs_tol=1e-10)
    else:
        ok=type(actual) is type(expected) and actual==expected
    check(ok,f"{key}: saved={actual!r}, expected={expected!r}")

def same(a,b,key):
    check(set(a)==set(b),f"{key}: field mismatch missing={set(b)-set(a)}, extra={set(a)-set(b)}")
    for k,e in b.items(): eq(a[k],e,f"{key}/{k}")

def index(rows,keys):
    out={tuple(r[k] for k in keys):r for r in rows}
    check(len(out)==len(rows),f"Duplicate keys {keys}")
    return out

def div(a,b):
    return float(a/b) if b else None

def describe(out,prefix,x,names):
    x=np.sort(np.asarray(x,dtype=float))
    x=x[np.isfinite(x)]
    def quantile(p):
        j=(len(x)-1)*p
        i=int(j)
        return x[i]+(x[min(i+1,len(x)-1)]-x[i])*(j-i)
    if len(x):
        mean=float(np.sum(x)/len(x))
        d={"mean":mean,"median":quantile(.5),"std":np.sqrt(np.sum((x-mean)**2)/len(x)),
           "rmse":np.sqrt(np.sum(x*x)/len(x)),"min":x[0],"max":x[-1],
           "p10":quantile(.1),"p90":quantile(.9),"p95":quantile(.95)}
    else: d={}
    for name in names: out[prefix+"_"+name]=float(d[name]) if len(x) else None

def hull_area(points):
    # Monotone-chain hull and translated shoelace, independent of Qhull.
    pts=sorted(set(map(tuple,points.tolist())))
    if len(pts)<3: return 0.
    def turn(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    def half(seq):
        stack=[]
        for p in seq:
            while len(stack)>=2 and turn(stack[-2],stack[-1],p)<=0: stack.pop()
            stack.append(p)
        return stack
    hull=half(pts)[:-1]+half(reversed(pts))[:-1]
    if len(hull)<3: return 0.
    q=np.array(hull)-hull[0]
    return float(abs(np.dot(q[:,0],np.roll(q[:,1],-1))-np.dot(q[:,1],np.roll(q[:,0],-1)))/2)

def endpoint(mask,xy,legacy,dist):
    h,w=mask.shape
    rounded=np.floor(xy.astype(float)+.5).astype(int)
    x,y=rounded.T
    check(np.all((x>=0)&(x<w)&(y>=0)&(y<h)),"Invalid pixel")
    # Count foreground grid cells from occupied pixel coordinates directly.
    yy,xx=np.nonzero(mask)
    eligible=len(np.unique((yy*8//h)*8+xx*8//w))
    return dict(xy=xy,w=w,h=h,cell=(y*8//h)*8+x*8//w,eligible=eligible,
                fg=mask[y,x]==255,depth=dist[y,x],legacy=legacy)

def spatial(out,s,ctx,raw,good):
    q=ctx["xy"][good].astype(float); n=len(q)
    cells=ctx["cell"][good]; fg=ctx["fg"][good]; depth=ctx["depth"][good]
    counts=Counter(cells.tolist())
    near=set()
    if n>1:
        for i,j in cKDTree(q).query_pairs(1.0): near.update((i,j))
    area=ctx["w"]*ctx["h"]
    d={"grid_occupancy":len(counts)/64,
       "fg_grid_occupancy":len(set(cells[fg].tolist()))/ctx["eligible"],
       "bbox_coverage":float(np.prod(q.max(0)-q.min(0))/area) if n else 0.,
       "hull_coverage":hull_area(q)/area,
       "grid_entropy":sum(-(c/n)*math.log(c/n)/math.log(64) for c in counts.values()) if n else None,
       "grid_concentration":div(max(counts.values()),n) if n else None,
       "near_duplicate_fraction":div(len(near),n),
       "fg_match_fraction":div(np.count_nonzero(ctx["fg"][raw]),len(raw)),
       "fg_inlier_fraction":div(np.count_nonzero(fg),n),
       "boundary_risk_fraction":div(np.count_nonzero(depth<=8),n),
       "legacy_boundary_risk_fraction":div(np.count_nonzero(ctx["legacy"][good]),n)}
    out.update({f"{k}_{s}":val for k,val in d.items()})
    describe(out,"boundary_distance_px_"+s,depth,("mean","median","min","p10","max"))

def load(path):
    with np.load(path,allow_pickle=False) as z: return {k:z[k] for k in z.files}

def numerical(branch,m,g,ctx,status,herror):
    # Work from saved correspondences and Level 7 verification masks, not Level 8 fields.
    raw=m["matches"]; n=len(raw)
    k=g["estimation_indices"]; inlier=g["inlier_mask"]
    good=np.intersect1d(k,np.flatnonzero(inlier),assume_unique=True)
    nu=len(k); ri=int(np.count_nonzero(inlier)); ui=len(good)
    res=g["sampson_px"]; F=g["F"]; H=g["H"]
    has_f=bool(np.isfinite(F).all()); has_h=bool(np.isfinite(H).all())
    check(has_f==(status=="ESTIMATED"),"F status mismatch")
    check(np.array_equal(inlier,np.isfinite(res)&(res<=2)),"Common mask inconsistent")
    if not has_f: check(np.isnan(F).all() and np.isnan(res).all(),"Absent F not represented as NaN")
    else:
        sv=np.linalg.svd(F,compute_uv=False)
        check(np.isclose(np.linalg.norm(F),1,rtol=1e-6,atol=1e-8) and sv[2]/sv[1]<1e-6 and sv[1]/sv[0]>1e-12,"F criteria")
    hcount=len(np.intersect1d(k,np.flatnonzero(g["homography_mask"]),assume_unique=True))
    disagree=int(np.count_nonzero(g["native_inlier_mask"][k]^inlier[k]))
    fmin=min(len(c["xy"]) for c in ctx)
    d=dict(raw_matches=n,unique_matches=nu,raw_inliers=ri,unique_inliers=ui,
           raw_outliers=n-ri,unique_outliers=nu-ui,native_common_disagreement_count=disagree,
           homography_unique_inliers=hcount,nonfinite_residual_count=int(n-np.isfinite(res).sum()),
           raw_inlier_ratio=div(ri,n),unique_inlier_ratio=div(ui,nu),duplicate_coordinate_fraction=div(n-nu,n),
           raw_feature_support=div(n,fmin),unique_inlier_feature_support=div(ui,fmin),
           native_common_disagreement_fraction=div(disagree,nu),homography_unique_ratio=div(hcount,nu) if has_h else None,
           f_valid=has_f,h_available=has_h,homography_dominant_legacy=bool(ui and hcount>=.9*ui),
           minimal_support_flag=bool(has_f and ui<15),homography_error=herror)
    for i in range(3): d[f"f_sv{i+1}"]=float(sv[i]) if has_f else None
    d.update(f_sv3_over_sv2=div(sv[2],sv[1]) if has_f else None,f_sv2_over_sv1=div(sv[1],sv[0]) if has_f else None,
             f_numerical_rank=int(np.linalg.matrix_rank(F)) if has_f else None)
    for tag,x in (("raw_all",res),("raw_inlier",res[inlier]),("unique_inlier",res[good])):
        describe(d,"sampson_px_"+tag,x,("mean","median","std","rmse","p90","p95"))
    for flag,tag in (("near_zero_legacy_flag","raw_inlier"),("near_zero_unique_flag","unique_inlier")):
        med=d[f"sampson_px_{tag}_median"]; d[flag]=None if med is None else med<1e-6
    for j,s in enumerate("ab"): spatial(d,s,ctx[j],raw[:,j],raw[good,j])
    both=ctx[0]["fg"][raw[:,0]]&ctx[1]["fg"][raw[:,1]]
    f=int(np.count_nonzero(both)); fi=int(np.count_nonzero(both[good]))
    d.update(fg_match_fraction_both=div(f,n),fg_inlier_fraction_both=div(fi,ui),
             background_leakage_fraction=div(n-f,n),background_inlier_leakage_fraction=div(ui-fi,ui))
    for label,key in (("sift_distance","distance"),("sift_second_distance","second_distance"),
                      ("sift_ratio","ratio"),("sift_score","scores"),("lightglue_score","scores")):
        subsets={"raw":np.ones(n,bool),"raw_inlier":inlier}
        if label.startswith("lightglue"): subsets["raw_outlier"]=~inlier
        for tag,subset in subsets.items():
            vals=m[key][subset] if label.startswith(branch+"_") else []
            describe(d,label+"_"+tag,vals,("mean","median","std","min","max","p10","p90","p95"))
    return d

def table(run,name,keys):
    records=v.js(run+"/"+name+".json")
    with v.safe(ROOT,run+"/"+name+".csv").open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        check(reader.fieldnames==list(records[0]),name+" CSV header")
        csvrows=list(reader)
    check(len(csvrows)==len(records),name+" row count")
    for c,r in zip(csvrows,records):
        check(list(r)==list(records[0]),name+" JSON keys/order")
        # csv.writer converts None to empty and bool to True/False.
        check(c=={k:"" if val is None else str(val) for k,val in r.items()},name+" CSV/JSON mismatch")
    return index(records,keys)

def schema_check(r,schema):
    check(set(r)==set(schema["fields"]),"Branch schema mismatch")
    for k,f in schema["fields"].items():
        val=r[k]
        if val is None: check(f["nullable"],"Unexpected null "+k); continue
        t=f["type"]
        ok=(type(val) is str and bool(val)) if t=="string" else type(val) is bool if t=="boolean" else type(val) is int if t=="integer" else type(val) in (int,float) and math.isfinite(val)
        check(ok,"Invalid type "+k)
        if f["valid_range"]:
            lo,hi=f["valid_range"]
            check((lo is None or val>=lo-1e-10) and (hi is None or val<=hi+1e-10),"Invalid range "+k)

def pair_expected(s,l,schema):
    out={k:s[k] for k in SHARED}
    for k in SHARED: eq(l[k],s[k],"Shared "+k)
    for k in set(schema["fields"])-SHARED-{"branch"}:
        out["sift_"+k]=s[k]; out["lightglue_"+k]=l[k]
    for delta in schema["paired_diagnostics"]:
        k=delta[6:]; out[delta]=None if s[k] is None or l[k] is None else l[k]-s[k]
    return out

def check_run(run):
    summ=v.js(run+"/summary.json")
    check(summ["status"]=="PASS" and summ["input_run"]==INPUT,"Unexpected summary")
    check(set(summ["output_sha256"])==FILES,"Incomplete outputs")
    for name,d in summ["output_sha256"].items(): v.verified(ROOT,run+"/"+name,d)
    for k,p in (("schema_sha256",INPUT+"/feature_schema.json"),("runner_sha256","scripts/run_level8_pair_quality.py"),("module_sha256","src/aakriti/pair_quality.py")):
        check(summ[k]==PINS[p],"Run source mismatch "+k)
    check(summ["pair_acceptance"]=="NOT_ASSESSED" and summ["mask_review"]=="PENDING","Unexpected scope")
    return summ

def main():
    for p,d in PINS.items(): v.verified(ROOT,p,d)
    prior=v.js(INPUT+"/summary.json")
    for p,d in prior["pinned_hashes"].items(): v.verified(ROOT,p,d)
    summary=check_run(FULL); pilot_summary=check_run(PILOT)
    check(summary["pilot_run"]==PILOT and summary["mode"]=="full" and pilot_summary["mode"]=="pilot","Pilot lineage")
    schema=v.js(INPUT+"/feature_schema.json")
    branch=table(FULL,"branch_features",["branch","pair_id"])
    paired=table(FULL,"paired_features",["pair_id"])
    pb=table(PILOT,"branch_features",["branch","pair_id"])
    pp=table(PILOT,"paired_features",["pair_id"])
    check(len(branch)==1868 and len(paired)==934 and len(pb)==32 and len(pp)==16,"Table counts")
    for key,r in pb.items(): same(branch[key],r,"Pilot/full branch "+str(key))
    for key,r in pp.items(): same(paired[key],r,"Pilot/full paired "+str(key))
    inputs=v.index(v.rows(v.INPUT),lambda r:r["image_id"])
    candidates=v.index(v.rows(v.CAND+"/candidate_pairs.csv"),v.pair)
    recovery=v.index(v.rows(v.CAND+"/recovery_pairs.csv"),v.pair)
    check(len(inputs)==96 and len(candidates)==934 and len(recovery)==3626 and not set(candidates)&set(recovery) and set(candidates)|set(recovery)==set(itertools.combinations(sorted(inputs),2)),"Invalid candidate partition")
    ids={v.pid(p):p for p in candidates}
    check(set(branch)=={(b,i) for b in RUNS for i in ids} and set(paired)=={(i,) for i in ids},"Pair coverage")
    check(set(pb)=={(b,i[0]) for b in RUNS for i in pp},"Incomplete pilot branches")
    for run,keys in ((FULL,set(paired)),(PILOT,set(pp))):
        selected=index(v.rows(run+"/selected_pairs.csv"),["pair_id"])
        check(set(selected)==keys,"Selection list coverage")
        for (pid,),row in selected.items():
            p=ids[pid]; c=candidates[p]
            check(all(row[k]==c[k] for k in ("image_id_a","image_id_b","preview_id_a","preview_id_b")) and bool(row["reason"]),"Selection context")
    print("Pinned files, CSV/JSON consistency, pilot/full and pair partition: PASS",flush=True)
    geom=v.index(v.rows(v.GEOM+"/geometry_manifest.csv"),lambda r:(r["branch"],r["pair_id"]))
    match={b:v.index(v.rows(v.MATCH+"/"+b+"/match_manifest.csv"),v.pair) for b in RUNS}
    fm={b:v.index(v.rows(run+"/feature_manifest.csv"),lambda r:r["image_id"]) for b,run in RUNS.items()}
    with sqlite3.connect((ROOT/v.CAT).resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as conn:
        quality={r[0]:dict(zip(QUAL,r[1:])) for r in conn.execute("SELECT image_id,sharpness,brightness,contrast,saturation_pct FROM quality")}
    contexts={}; provenance={}
    for i,inp in inputs.items():
        v.verified(ROOT,inp["png_path"],inp["sha256"])
        p=v.verified(ROOT,inp["mask_path"],inp["mask_sha256"])
        with Image.open(p) as im: mask=np.array(im)
        check(mask.shape==(int(inp["height"]),int(inp["width"])) and set(np.unique(mask))=={0,255},"Mask dimensions")
        dist=distance_transform_edt(np.pad(mask==255,1))[1:-1,1:-1]
        for b,run in RUNS.items():
            f=fm[b][i]
            path=v.verified(ROOT/run,f["feature_file"],f["feature_sha256"]) if b=="sift" else v.verified(ROOT,f["feature_path"],f["feature_sha256"])
            with np.load(path,allow_pickle=False) as z: xy=z["xy"]; legacy=z["boundary_risk"]
            check(len(xy)==int(f["retained"]),"Feature count")
            contexts[b,i]=endpoint(mask,xy,legacy,dist)
            provenance[b,i]=dict(feature_path=path.relative_to(ROOT).as_posix(),feature_sha256=f["feature_sha256"],
                mask_path=inp["mask_path"],mask_sha256=inp["mask_sha256"],png_path=inp["png_path"],png_sha256=inp["sha256"])
        del dist
    print("96 masks and 192 feature archives: PASS",flush=True)
    summary_counts={b:Counter() for b in RUNS}; statuses={b:Counter() for b in RUNS}
    nulls={b:Counter() for b in RUNS}
    for j,(pid,p) in enumerate(ids.items(),1):
        c=candidates[p]
        for b,run in RUNS.items():
            try:
                r=branch[b,pid]; schema_check(r,schema)
                m=match[b][p]; g=geom[b,pid]
                mp=v.verified(ROOT/v.MATCH,m["archive"],m["archive_sha256"])
                gp=v.verified(ROOT/v.GEOM,g["archive"],g["archive_sha256"])
                ma=load(mp); ga=load(gp)
                check(g["source_sha256"]==m["archive_sha256"] and all(np.array_equal(ma[k],ga[k]) for k in v.BASE),"Archive lineage")
                ctx=[contexts[b,i] for i in p]
                for side,jj in zip("ab",range(2)):
                    check(np.array_equal(ctx[jj]["xy"][ma["matches"][:,jj]],ma["xy_"+side]),"Feature coordinates")
                e=numerical(b,ma,ga,ctx,g["status"],g["homography_error"].lower() in ("true","1"))
                e.update(pair_id=pid,branch=b,image_id_a=p[0],image_id_b=p[1],ring_pair=c["ring_pair"],preview_id_a=c["preview_id_a"],
                         preview_id_b=c["preview_id_b"],combined_similarity=float(c["combined_similarity"]),
                         matching_status=m["status"],estimation_status=g["status"],
                         matching_archive=mp.relative_to(ROOT).as_posix(),geometry_archive=gp.relative_to(ROOT).as_posix(),
                         matching_archive_sha256=m["archive_sha256"],geometry_archive_sha256=g["archive_sha256"],
                         matching_run=v.MATCH,geometry_run=v.GEOM,feature_run=run,candidate_run=v.CAND,mask_run=v.MASK,
                         catalog_sha256=v.PINS[v.CAT],matching_seconds=float(m["seconds"]),geometry_seconds=float(g["seconds"]))
                for side,i in zip("ab",p):
                    e[f"features_{side}"]=len(contexts[b,i]["xy"])
                    for k,val in {**provenance[b,i],**quality[i]}.items(): e[f"{k}_{side}"]=val
                same(r,e,f"{b}/{pid}")
                summary_counts[b].update(raw=e["raw_matches"],unique=e["unique_matches"],raw_inliers=e["raw_inliers"],unique_inliers=e["unique_inliers"],
                    native_common_disagreements=e["native_common_disagreement_count"],nonfinite_residuals=e["nonfinite_residual_count"],zero_matches=int(e["raw_matches"]==0))
                statuses[b][e["estimation_status"]]+=1
                nulls[b].update(k for k,val in r.items() if val is None)
            except Exception as exc: raise RuntimeError(f"Audit failed at {b} / {pid}: {exc}") from exc
        same(paired[pid,],pair_expected(branch["sift",pid],branch["lightglue",pid],schema),"Paired "+pid)
        if j%100==0 or j==934: print(f"Audited pairs: {j}/934",flush=True)
    totals={b:dict(totals=dict(summary_counts[b]),statuses=dict(statuses[b])) for b in RUNS}
    check(totals==summary["branches"]==prior["branches"],"Aggregate totals differ")
    out=ROOT/"runs"/("pair-quality-audit-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(exist_ok=False)
    results=dict(status="PASS",stage="8.4",source_run=FULL,pilot_run=PILOT,input_run=INPUT,
        branch_records_audited=len(branch),paired_records_audited=len(paired),fields_per_branch=215,fields_per_paired=410,
        branch_fields_checked=len(branch)*215,paired_fields_checked=len(paired)*410,
        matching_archives_audited=1868,geometry_archives_audited=1868,feature_archives_audited=192,masks_audited=96,
        pilot_branch_records_compared=len(pb),pilot_paired_records_compared=len(pp),recovery_pairs_preserved=3626,
        branches=totals,null_counts={b:dict(nulls[b]) for b in RUNS},
        verifier_sha256=v.sha(Path(__file__)),full_summary_sha256=PINS[FULL+"/summary.json"],
        output_sha256=summary["output_sha256"],mask_review="PENDING",pair_acceptance="NOT_ASSESSED",
        residual_source="Pinned Level 7 residual arrays; no refitting or independent ground truth")
    (out/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("===== LEVEL 8.4 CHECKPOINT: PASS =====")
    print(json.dumps({k:val for k,val in results.items() if k not in ("null_counts","output_sha256")},indent=2))
    print("Run:",out.relative_to(ROOT).as_posix())

def self_test():
    # Exact grid boundaries on non-divisible dimensions and analytic hull.
    mask=np.full((17,19),255,np.uint8)
    q=np.array([[2.,2.],[2.5,2.],[12.,12.]])
    ctx=endpoint(mask,q,np.array([False,True,False]),distance_transform_edt(np.pad(mask==255,1))[1:-1,1:-1])
    m=dict(matches=np.array([[0,0],[1,1],[2,2]]),scores=np.array([.9,.8,.7]))
    g=dict(F=np.diag([.6,.8,0.]),H=np.full((3,3),np.nan),estimation_indices=np.arange(3),
        inlier_mask=np.ones(3,bool),native_inlier_mask=np.array([True,True,False]),homography_mask=np.zeros(3,bool),sampson_px=np.array([0.,.5,1.]))
    r=numerical("lightglue",m,g,[ctx,ctx],"ESTIMATED",False)
    eq(r["hull_coverage_a"],2.5/(17*19),"Triangle")
    eq(r["near_duplicate_fraction_a"],2/3,"Near duplicates")
    eq(r["native_common_disagreement_count"],1,"Mask disagreement")
    eq(r["boundary_distance_px_a_min"],3.,"Boundary")
    eq(r["sampson_px_unique_inlier_median"],.5,"Median")
    eq(r["sift_score_raw_mean"],None,"Other branch")
    g.update(F=np.full((3,3),np.nan),sampson_px=np.full(3,np.nan),inlier_mask=np.zeros(3,bool))
    r=numerical("lightglue",m,g,[ctx,ctx],"NO_MODEL",False)
    eq(r["sampson_px_raw_all_mean"],None,"Missing residual")
    eq(r["grid_occupancy_a"],0.,"Empty occupancy")
    eq(r["grid_entropy_a"],None,"Empty entropy")
    print("Level 8.4 synthetic tests: PASS")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--self-test",action="store_true")
    if p.parse_args().self_test: self_test()
    else: main()
