"""Independent Level 10.5 audit; read pinned SQLite files, not the writer."""
import csv
import hashlib
import itertools
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
PRE = RUNS / "colmap-inputs-20261218-215119-108922"
PILOT = RUNS / "colmap-db-pilot-20261218-220406-263859"
FULL = RUNS / "colmap-db-full-20261218-220816-896611"
SEL = RUNS / "selector-full-20261218-210013-306417"
ANALYSIS = RUNS / "selector-analysis-20261218-202854-281052"
CAND = "runs/candidate-pairs-20261218-162353-574359"
PINS = {
    PRE: "407ec02ec91e88c041156a53b42a09de8d12ee7f9273b381858cc8cb748172c2",
    PILOT: "748ec1976935560d83853e9971b86e9c5ea0c8734078ecc431b5f7863892f025",
    FULL: "c5173fd4c9ac32746b5f0c601ce00084d0108c3c6cf9b243e5c0cd530e273fd0",
    SEL: "2a0831e6bf4e547d16f36e330f1876d95d77a3c6661e59e7c67dc84df79069b9",
}
SOURCE = {
    "scripts/run_level10_database_pilot.py":"56c46d0a0f6b75aa7fe0eb24f5ad17338037b7a5130cb679e5d8984a8dbd17ac",
    "scripts/run_level10_database_full.py":"110f7d1aabdf0aa9b66a50089edb38f30ab58ccc61b72391b2773d859142ecbb",
}
# Images, keypoints, accepted pairs, verified inliers, components, largest, isolated.
EXPECTED = {
    "sift_baseline": (96,371946,168,14493,7,80,5),
    "learned_baseline": (96,339043,779,498659,1,96,0),
    "hybrid": (96,710989,779,454013,1,96,0),
}
DB_PINS = {
    "sift_baseline":"0b79fdab04f39c0005e3839f98d9c1aa7bba1e6387dd8049be1f69927a314048",
    "learned_baseline":"823cda2ec305760881059482446ed37c7f61cc00c7170ba5618310fb78311bb1",
    "hybrid":"c032b9413e7238b0bafa9a76008083a6eb655944d551e2cc0e9715b3d165711c",
}
MAX_ID = 2147483647
T = np.array([[1.,0.,0.5],[0.,1.,0.5],[0.,0.,1.]],dtype=np.float64)

def require(ok,msg):
    if not ok:
        raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def checked(p,digest):
    p=p.resolve()
    require(p.is_relative_to(ROOT.resolve()),f"Unsafe path: {p}")
    require(p.is_file() and sha(p)==digest,f"Hash mismatch: {p}")
    return p

def data(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def csv_rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def index(rows,key):
    ans={}
    for r in rows:
        k=key(r)
        require(k not in ans,f"Duplicate record: {k}")
        ans[k]=r
    return ans

def arrays(p):
    with np.load(p,allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}

def blob(value,dtype,shape):
    require(isinstance(value,bytes),"Missing binary payload")
    a=np.frombuffer(value,dtype=dtype)
    require(a.size==int(np.prod(shape)),"Wrong binary payload extent")
    return a.reshape(shape)

def empty_wal(p):
    wal=Path(str(p)+"-wal")
    require(not wal.exists() or wal.stat().st_size==0,
            f"Non-empty WAL: {wal}. Close all database clients; do not delete or checkpoint pinned files.")

def open_immutable(p):
    empty_wal(p)
    c=sqlite3.connect(p.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)
    c.row_factory=sqlite3.Row
    return c

def components(ids,edges):
    # Independent union-find, not the writer's graph traversal.
    parent={i:i for i in ids}
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    active=set()
    for a,b in edges:
        require(a!=b and a in parent and b in parent,"Invalid edge")
        active.update((a,b))
        parent[root(a)]=root(b)
    sizes={}
    for i in ids:
        r=root(i); sizes[r]=sizes.get(r,0)+1
    return sorted(sizes.values(),reverse=True), sorted(set(ids)-active)

def rows_by_id(c,table,key):
    return index([dict(r) for r in c.execute("SELECT * FROM "+table)],lambda r:r[key])

def main():
    require(pc.__version__=="4.2.1","Unexpected PyCOLMAP version")
    summaries={p:data(checked(p/"summary.json",h)) for p,h in PINS.items()}
    pre,pilot,run,sel=(summaries[p] for p in (PRE,PILOT,FULL,SEL))
    require(all(s["status"]=="PASS" for s in summaries.values()),"Upstream status not PASS")
    require((run["source_preflight_sha256"],run["source_pilot_sha256"],run["source_full_sha256"])==
            (PINS[PRE],PINS[PILOT],PINS[SEL]),"Full run lineage differs")
    require(pilot["source_preflight_sha256"]==PINS[PRE] and pilot["source_full_sha256"]==PINS[SEL],"Pilot lineage differs")
    for rel,digest in SOURCE.items():
        b=(ROOT/rel).read_bytes()
        require(digest in (hashlib.sha256(b).hexdigest(),
                           hashlib.sha256(b.replace(b"\r\n",b"\n")).hexdigest()),"Writer source differs: "+rel)
    def pre_file(n): return checked(PRE/n,pre["output_sha256"][n])
    def sel_file(n): return checked(SEL/n,sel["output_sha256"][n])
    plan=data(checked(FULL/"import_plan.json",run["output_sha256"]["import_plan.json"]))
    require(plan["pixel_shift"]==[0.5,0.5] and plan["configuration"]==3 and
            plan["camera_model"]=="SIMPLE_RADIAL" and plan["recovery_pairs_preserved"]==3626 and
            plan["raw_matches"]==plan["descriptors"]=="not imported","Import policy differs")
    images=index(data(pre_file("image_inventory.json")),lambda r:r["project_image_id"])
    ids={i:n for n,i in enumerate(sorted(images),1)}
    require(len(ids)==96 and plan["image_ids"]==ids,"Image mapping differs")
    lm=index(csv_rows(sel_file("layout_manifest.csv")),lambda r:r["image_id"])
    exports=index(csv_rows(sel_file("correspondence_manifest.csv")),lambda r:(r["group"],r["pair_id"]))
    require(set(lm)==set(images) and len(exports)==1726,"Export inventory differs")
    used=data(sel_file("source_hashes.json"))
    analysis=data(checked(ANALYSIS/"summary.json",sel["analysis_summary_sha256"]))
    source_data=data(checked(ANALYSIS/"source_hashes.json",analysis["output_sha256"]["source_hashes.json"]))["data"]
    def pairset(filename):
        rel=CAND+"/"+filename
        rr=csv_rows(checked(ROOT/rel,source_data[rel]))
        pairs={tuple(sorted((r["image_id_a"],r["image_id_b"]))) for r in rr}
        require(len(pairs)==len(rr),"Duplicate candidate/recovery pair")
        return pairs
    candidate=pairset("candidate_pairs.csv")
    recovery=pairset("recovery_pairs.csv")
    require(len(candidate)==934 and len(recovery)==3626 and not candidate&recovery and
            candidate|recovery==set(itertools.combinations(sorted(ids),2)),"Candidate/recovery partition differs")
    layouts={}
    for i,r in images.items():
        checked(ROOT/r["png_path"],r["png_sha256"])
        checked(ROOT/r["mask_path"],r["mask_sha256"])
        l=lm[i]; features={}
        for b in ("sift","lightglue"):
            rel=l[b+"_feature_path"]; digest=l[b+"_feature_sha256"]
            require(used[rel]==digest,"Feature source pin mismatch")
            with np.load(checked(ROOT/rel,digest),allow_pickle=False) as z:
                features[b]=z["xy"].copy()
            require(features[b].ndim==2 and features[b].shape[1]==2 and np.isfinite(features[b]).all()
                    and len(features[b])==r["sift_count" if b=="sift" else "lightglue_count"],"Native feature mismatch")
        combined=np.vstack((features["sift"],features["lightglue"]))
        z=arrays(sel_file(l["archive"]))
        require(z["image_id"].item()==i and np.array_equal(combined,z["xy"]) and
                int(z["sift_count"])==len(features["sift"]) and int(z["lightglue_count"])==len(features["lightglue"]),"Unified layout differs")
        layouts[i]={"sift_baseline":features["sift"],"learned_baseline":features["lightglue"],"hybrid":combined}
    print("Pinned summaries, writer source, 96 images/masks, 192 original feature archives, 96 layouts, recovery partition: PASS",flush=True)
    results={}
    camera_type=int(pc.SensorType.CAMERA.value)
    model=int(pc.CameraModelId.SIMPLE_RADIAL.value)
    for group,expected in EXPECTED.items():
        path=checked(FULL/(group+".sqlite"),DB_PINS[group])
        require(run["groups"][group]["sha256"]==DB_PINS[group]==run["output_sha256"][path.name],"Database pin differs")
        ppath=checked(PILOT/(group+".sqlite"),pilot["groups"][group]["sha256"])
        selected={pid:r for (g,pid),r in exports.items() if g==group}
        require(sorted(selected)==plan["selected_pairs"][group],"Selected pairs differ")
        with open_immutable(path) as c, open_immutable(ppath) as old:
            require(c.execute("PRAGMA integrity_check").fetchall()[0][0]=="ok" and
                    not c.execute("PRAGMA foreign_key_check").fetchall(),"SQL integrity failure")
            # Columns are decoded from raw SQL, not from PyCOLMAP writer/reader objects.
            tab={t:rows_by_id(c,t,k) for t,k in (("images","image_id"),("cameras","camera_id"),
                ("rigs","rig_id"),("frames","frame_id"),("frame_data","frame_id"),("keypoints","image_id"))}
            for t,rr in tab.items():
                require(set(rr)==set(ids.values()),"Image/entity coverage differs: "+t)
            for t in ("descriptors","matches","rig_sensors","pose_priors"):
                require(c.execute("SELECT COUNT(*) FROM "+t).fetchone()[0]==0,"Unexpected records: "+t)
            ktotal=0
            for i,k in ids.items():
                im=images[i]; w,h=im["width"],im["height"]; camera=tab["cameras"][k]
                require(tab["images"][k]["name"]==im["working_name"] and tab["images"][k]["camera_id"]==k,"Image record differs")
                require((camera["model"],camera["width"],camera["height"],camera["prior_focal_length"])==(model,w,h,0),"Camera assumption differs")
                require(np.allclose(blob(camera["params"],"<f8",(4,)),[1.2*max(w,h),w/2,h/2,0],rtol=0,atol=1e-10),"Camera initialization differs")
                rig=tab["rigs"][k]; frame=tab["frames"][k]; fd=tab["frame_data"][k]
                require((rig["ref_sensor_id"],rig["ref_sensor_type"],frame["rig_id"])==(k,camera_type,k) and
                        (fd["data_id"],fd["sensor_id"],fd["sensor_type"])==(k,k,camera_type),"Trivial rig/frame linkage differs")
                row=tab["keypoints"][k]
                original=layouts[i][group]
                require((row["rows"],row["cols"])==(len(original),2),"Keypoint matrix shape differs")
                xy=blob(row["data"],"<f4",(len(original),2))
                # Compare to original independent sources; allow only float32 rounding.
                require(np.array_equal(xy,np.asarray(original+0.5,dtype=np.float32)),"Keypoint order/shift differs")
                require(np.isfinite(xy).all() and np.all(xy>=0) and np.all(xy[:,0]<w) and np.all(xy[:,1]<h),"Keypoint outside image")
                ktotal+=len(xy)
            geom=rows_by_id(c,"two_view_geometries","pair_id")
            require(len(geom)==len(selected),"Unexpected DB pair count")
            observed=set(); edges=[]; support=0; max_f_error=0.; max_residual=0.
            for pid,r in selected.items():
                a,b=r["image_id_a"],r["image_id_b"]
                require(tuple(sorted((a,b))) in candidate,"Recovery/noncandidate pair incorrectly imported")
                z=arrays(sel_file(r["archive"]))
                require(r["archive_sha256"]==sel["output_sha256"][r["archive"]] and
                        (z["pair_id"].item(),z["image_id_a"].item(),z["image_id_b"].item())==(pid,a,b),"Correspondence archive identity differs")
                branch=r["branch"]; native=z["native_matches"]
                require(branch in ("sift","lightglue") and native.dtype.kind in "iu" and native.ndim==2 and native.shape[1]==2 and
                        np.all(native>=0),"Native index dtype/shape differs")
                require(group=="hybrid" or branch==("sift" if group=="sift_baseline" else "lightglue"),"Branch differs")
                offsets=np.array([len(layouts[i]["sift_baseline"]) if branch=="lightglue" else 0 for i in (a,b)],dtype=np.int64)
                active=native.astype(np.int64)+(offsets if group=="hybrid" else 0)
                require(np.array_equal(z["unified_matches"],native.astype(np.int64)+offsets) and
                        np.array_equal(z["matches"],active),"Unified index offset differs")
                for j,i,side in ((0,a,"a"),(1,b,"b")):
                    native_layout=layouts[i]["sift_baseline" if branch=="sift" else "learned_baseline"]
                    require(np.all(native[:,j]<len(native_layout)) and np.all(active[:,j]<len(layouts[i][group])) and
                            np.array_equal(layouts[i][group][active[:,j]],z["xy_"+side]) and
                            len(np.unique(active[:,j]))==len(active),"Native/unified coordinate or uniqueness failure")
                ia,ib=ids[a],ids[b]; reverse=ia>ib
                lo,hi=sorted((ia,ib)); dbpid=lo*MAX_ID+hi
                require(divmod(dbpid,MAX_ID)==(lo,hi) and dbpid not in observed and dbpid in geom,"Numeric pair ID mismatch")
                observed.add(dbpid); edges.append((lo,hi)); row=geom[dbpid]
                n=len(active)
                require((row["rows"],row["cols"],row["config"])==(n,2,3) and n==int(r["unique_inliers"]),"Geometry record dimensions/config differ")
                matches=blob(row["data"],"<u4",(n,2))
                want=active[:,::-1] if reverse else active
                require(np.array_equal(matches,want),"DB match payload differs")
                F=blob(row["F"],"<f8",(3,3))
                require(np.isfinite(F).all() and np.linalg.norm(F)>0,"Invalid F")
                Fsrc=z["F"].astype(np.float64)
                # Transform the stored F BACK to original pixel convention, independently of writer.
                back=T.T@(F.T if reverse else F)@T
                err=float(np.max(np.abs(back-Fsrc))); max_f_error=max(max_f_error,err)
                require(np.allclose(back,Fsrc,rtol=1e-10,atol=1e-10),"Fundamental matrix convention/orientation differs")
                # Verify absent optional models/pose. COLMAP may use NULL or a zero-length blob.
                require(all(row[key] is None or row[key]==b"" for key in ("E","H","qvec","tvec")),
                        "Unexpected essential/homography/relative pose in uncalibrated record")
                x=np.column_stack((z["xy_a"],np.ones(n))); y=np.column_stack((z["xy_b"],np.ones(n)))
                fx=x@back.T; fty=y@back
                den=fx[:,0]**2+fx[:,1]**2+fty[:,0]**2+fty[:,1]**2
                res=np.sqrt(np.divide(np.einsum("ij,ij->i",y,fx)**2,den,out=np.full(n,np.inf),where=den>1e-30))
                require(np.isfinite(res).all() and np.max(res)<=2.00001,"Sampson gate no longer holds")
                max_residual=max(max_residual,float(np.max(res)))
                support+=n
            require(observed==set(geom),"Unexpected geometry records")
            comp,isolated=components(ids.values(),edges)
            actual=(len(images),ktotal,len(observed),support,len(comp),comp[0],len(isolated))
            require(actual==expected,f"Actual totals differ: {group} {actual}")
            require(sorted(set(ids.values())-set(isolated))==run["groups"][group]["mapper_cache_image_ids"],"Mapper inventory differs from graph endpoints")
            # Pilot subset comparison using actual SQL payloads, no writer import.
            for table,key in (("cameras","camera_id"),("rigs","rig_id"),("frames","frame_id"),
                              ("frame_data","frame_id"),("images","image_id"),("keypoints","image_id"),
                              ("two_view_geometries","pair_id")):
                old_rows=rows_by_id(old,table,key)
                expected_keys={ids[i] for i in pilot["images"]}
                if table=="two_view_geometries":
                    expected_keys=set()
                    for pid in pilot["pairs"]:
                        r=selected[pid]; lo,hi=sorted((ids[r["image_id_a"]],ids[r["image_id_b"]]))
                        expected_keys.add(lo*MAX_ID+hi)
                require(set(old_rows)==expected_keys,"Pilot coverage differs: "+table)
                for k,r in old_rows.items():
                    other=c.execute("SELECT * FROM "+table+" WHERE "+key+"=?",(k,)).fetchone()
                    require(other is not None and dict(other)==r,"Pilot SQL payload differs: "+table)
        # Read-only immutable opens leave the main DB and WAL untouched.
        empty_wal(path); empty_wal(ppath)
        checked(path,DB_PINS[group]); checked(ppath,pilot["groups"][group]["sha256"])
        results[group]={"images":actual[0],"keypoints":ktotal,"pairs":len(observed),
            "verified_inliers":support,"component_sizes":comp,"isolated_image_ids":isolated,
            "max_F_backtransform_abs_error":max_f_error,"max_sampson_pixels":max_residual,
            "pilot_equivalence":"PASS","sqlite_integrity":"PASS","database_sha256":DB_PINS[group]}
        print(f"{group}: SQL, {ktotal} keypoints, {len(observed)} pairs, {support} inliers, F, graph, pilot subset: PASS",flush=True)
    out=RUNS/("colmap-db-audit-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(exist_ok=False)
    summary={"status":"PASS","stage":"10.5","full_run":FULL.relative_to(ROOT).as_posix(),
             "source_summary_sha256":PINS[FULL],"source_pilot_sha256":PINS[PILOT],
             "source_level9_sha256":PINS[SEL],"source_preflight_sha256":PINS[PRE],
             "auditor_sha256":sha(Path(__file__)),"source_scripts":SOURCE,
             "images":96,"source_feature_archives":192,"candidate_pairs":934,"recovery_pairs_preserved":3626,
             "groups":results,"limitations":["SQL/WAL snapshot audit, not SfM.","Camera initialization provisional, masks not visually approved.","SHM/WAL auxiliary files not stable artifacts; nonempty WAL rejected."]}
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("===== LEVEL 10.5 INDEPENDENT CHECKPOINT: PASS =====")
    print("Run:",out.relative_to(ROOT).as_posix())
    print("Summary SHA256:",sha(out/"summary.json"))
    print("Total: 288 image records, 1421978 keypoints, 1726 pair records, 967165 verified inliers.")
    print("No database writes or SfM performed.")
if __name__=="__main__":
    main()
