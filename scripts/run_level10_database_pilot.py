"""Level 10.2: real-pair, three-database integration pilot, not SfM."""
from pathlib import Path
from datetime import datetime
import csv
import hashlib
import json
import shutil
import sqlite3

import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT = ROOT / "runs/colmap-inputs-20261218-215119-108922"
FULL = ROOT / "runs/selector-full-20261218-210013-306417"
PRE_SHA = "407ec02ec91e88c041156a53b42a09de8d12ee7f9273b381858cc8cb748172c2"
FULL_SHA = "2a0831e6bf4e547d16f36e330f1876d95d77a3c6661e59e7c67dc84df79069b9"
GROUPS = ("sift_baseline", "learned_baseline", "hybrid")
SHIFT = np.array([[1.,0.,.5],[0.,1.,.5],[0.,0.,1.]])
TI = np.linalg.inv(SHIFT)

def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verified(path, digest):
    check(path.is_file() and sha(path) == digest, f"Hash mismatch: {path}")
    return path

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}

def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")

def close(db):
    if hasattr(db, "close"):
        db.close()

def main():
    check(pc.__version__ == "4.2.1", "Unexpected PyCOLMAP version")
    p = read_json(verified(PREFLIGHT/"summary.json", PRE_SHA))
    s = read_json(verified(FULL/"summary.json", FULL_SHA))
    check(p["status"] == s["status"] == "PASS", "Source run not PASS")
    def pre(name):
        return verified(PREFLIGHT/name, p["output_sha256"][name])
    def full(name):
        return verified(FULL/name, s["output_sha256"][name])
    template = pre("compatibility.sqlite")
    img = {r["project_image_id"]:r for r in read_json(pre("image_inventory.json"))}
    check(len(img) == 96, "Image count differs")
    ids = {i:n for n,i in enumerate(sorted(img), 1)}
    lm = {r["image_id"]:r for r in rows(full("layout_manifest.csv"))}
    ms = {(r["group"],r["pair_id"]):r for r in rows(full("correspondence_manifest.csv"))}
    check(len(lm)==96 and len(ms)==1726, "Manifest count mismatch")
    common = sorted(set.intersection(*(set(pid for g,pid in ms if g==group) for group in GROUPS)))
    # Select the strongest hybrid pair per branch among pairs accepted in all groups;
    # diagnostic coverage, not representative sampling or reconstruction comparison.
    selected = []
    for branch in ("sift","lightglue"):
        candidates = [pid for pid in common if ms["hybrid",pid]["branch"]==branch]
        check(candidates, f"No common eligible pair selected by {branch}")
        pid = min(candidates, key=lambda x:(-int(ms["hybrid",x]["unique_inliers"]),x))
        selected.append(pid)
    chosen_images = sorted({ms[g,pid][k] for g in GROUPS for pid in selected
                            for k in ("image_id_a","image_id_b")})
    out = ROOT/"runs"/("colmap-db-pilot-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(exist_ok=False)
    print("Run:", out.relative_to(ROOT).as_posix(), flush=True)
    write_json(out/"pilot_plan.json", dict(
        source_preflight_sha256=PRE_SHA, source_full_sha256=FULL_SHA,
        selected_pairs=selected, image_ids=ids, pilot_images=chosen_images,
        selection="maximum hybrid unique inliers for each selected branch among common pairs",
        camera_model="SIMPLE_RADIAL", focal_initialization="1.2 * max(width,height)",
        camera_grouping="one provisional camera and trivial rig/frame per image",
        pixel_shift=[0.5,0.5], configuration=3, raw_matches="not imported",
        descriptors="not imported", purpose="database compatibility only"))
    layouts = {}
    for i in chosen_images:
        r = img[i]
        verified(ROOT/r["png_path"], r["png_sha256"])
        l = lm[i]
        check(l["archive_sha256"]==s["output_sha256"][l["archive"]], "Layout pin mismatch")
        z = arrays(full(l["archive"]))
        check(z["image_id"].item()==i, "Layout identity mismatch")
        n=int(z["sift_count"])
        m=int(z["lightglue_count"])
        xy=z["xy"]
        check(xy.shape==(n+m,2) and np.isfinite(xy).all(), "Invalid layout")
        check((n,m)==(r["sift_count"],r["lightglue_count"]), "Layout count mismatch")
        layouts[i]={"sift_baseline":xy[:n], "learned_baseline":xy[n:], "hybrid":xy}
    results={}
    for group in GROUPS:
        path=out/(group+".sqlite")
        shutil.copyfile(template,path)
        db=pc.Database.open(str(path))
        expected={}
        keypoints={}
        try:
            for i in chosen_images:
                r=img[i]; k=ids[i]; w=int(r["width"]); h=int(r["height"])
                camera=pc.Camera.create_from_model_id(k,pc.CameraModelId.SIMPLE_RADIAL,1.2*max(w,h),w,h)
                camera.has_prior_focal_length=False
                check(db.write_camera(camera,True)==k,"Camera ID mismatch")
                sensor=pc.sensor_t(pc.SensorType.CAMERA,k)
                rig=pc.Rig(); rig.rig_id=k; rig.add_ref_sensor(sensor)
                check(db.write_rig(rig,True)==k,"Rig ID mismatch")
                im=pc.Image(); im.image_id=k; im.camera_id=k; im.name=r["working_name"]
                check(db.write_image(im,True)==k,"Image ID mismatch")
                frame=pc.Frame(); frame.frame_id=k; frame.rig_id=k
                frame.add_data_id(pc.data_t(sensor,k))
                check(db.write_frame(frame,True)==k,"Frame ID mismatch")
                xy=np.ascontiguousarray(layouts[i][group]+0.5,dtype=np.float32)
                check(np.isfinite(xy).all() and np.all(xy>=0) and
                      np.all(xy[:,0]<w) and np.all(xy[:,1]<h), "Shifted keypoint outside image")
                db.write_keypoints(k,xy)
                keypoints[k]=xy
            for pid in selected:
                r=ms[group,pid]; a=r["image_id_a"]; b=r["image_id_b"]
                check(r["archive_sha256"]==s["output_sha256"][r["archive"]], "Export pin mismatch")
                z=arrays(full(r["archive"]))
                check((z["pair_id"].item(),z["image_id_a"].item(),z["image_id_b"].item())==(pid,a,b),"Export identity mismatch")
                check(z["branch"].item()==r["branch"] and z["index_space"].item()==("unified" if group=="hybrid" else "native"),"Index space mismatch")
                mm=z["matches"]
                check(mm.dtype.kind in "iu" and mm.shape==(int(r["unique_inliers"]),2)
                      and np.all(mm>=0), "Invalid matches")
                for j,i,side in ((0,a,"a"),(1,b,"b")):
                    check(np.all(mm[:,j]<len(layouts[i][group])) and
                          np.array_equal(layouts[i][group][mm[:,j]],z["xy_"+side]),"Index/coordinate mismatch")
                F=TI.T @ z["F"].astype(np.float64) @ TI
                check(F.shape==(3,3) and np.isfinite(F).all() and np.linalg.norm(F)>0,"Invalid F")
                ia,ib=ids[a],ids[b]
                # Canonical ascending numeric IDs; F describes x_b^T F x_a.
                if ia>ib:
                    ia,ib=ib,ia; mm=mm[:,::-1]; F=F.T
                mm=np.ascontiguousarray(mm,dtype=np.uint32)
                geom=pc.TwoViewGeometry()
                geom.config=int(pc.TwoViewGeometryConfiguration.UNCALIBRATED.value)
                geom.F=np.ascontiguousarray(F,dtype=np.float64)
                geom.inlier_matches=mm
                db.write_two_view_geometry(ia,ib,geom)
                expected[(ia,ib)]=(mm,F)
                print(group,pid,"branch",r["branch"],"verified inliers",len(mm),flush=True)
        finally:
            close(db)
        del db
        db=pc.Database.open(str(path))
        try:
            check(len(db.read_all_images())==len(chosen_images),"Image readback count")
            for k,xy in keypoints.items():
                check(np.array_equal(db.read_keypoints(k),xy),"Keypoint readback differs")
            for (a,b),(mm,F) in expected.items():
                geo=db.read_two_view_geometry(a,b)
                check(geo.config==3 and np.array_equal(geo.inlier_matches,mm) and
                      np.allclose(geo.F,F,rtol=1e-12,atol=1e-12),"Geometry readback differs")
            options=pc.DatabaseCacheOptions()
            options.min_num_matches=15
            cache=pc.DatabaseCache.create(db,options)
            check(cache.num_images()==len(chosen_images),"Mapper cache image count differs")
            graph=cache.correspondence_graph
            for (a,b),(mm,F) in expected.items():
                if hasattr(graph,"num_matches_between_images"):
                    n=graph.num_matches_between_images(a,b)
                elif hasattr(graph,"num_correspondences_between_images"):
                    n=graph.num_correspondences_between_images(a,b)
                else:
                    raise RuntimeError("Inspect correspondence graph API: "+str(dir(graph)))
                check(n==len(mm),"Mapper cache correspondence count differs")
            del graph,cache
        finally:
            close(db)
        del db
        with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True) as c:
            check(c.execute("PRAGMA integrity_check").fetchall()==[("ok",)],"SQLite integrity failed")
            check(not c.execute("PRAGMA foreign_key_check").fetchall(),"Foreign key failure")
            counts={t:c.execute("SELECT COUNT(*) FROM "+t).fetchone()[0] for t in
                    ("cameras","rigs","frames","frame_data","images","keypoints","descriptors","matches","two_view_geometries")}
        for table in ("cameras","rigs","frames","frame_data","images","keypoints"):
            check(counts[table]==len(chosen_images), "Row count mismatch: "+table)
        check(counts["descriptors"]==counts["matches"]==0 and counts["two_view_geometries"]==2,"Unexpected match semantics/counts")
        results[group]=dict(rows=counts,verified_inliers=sum(len(mm) for mm,_ in expected.values()),
                            mapper_cache="PASS",sha256=sha(path))
        print(group,"readback, SQL integrity and mapper cache: PASS",flush=True)
    write_json(out/"summary.json",dict(status="PASS",stage="10.2",source_preflight_sha256=PRE_SHA,
               source_full_sha256=FULL_SHA,pairs=selected,images=chosen_images,groups=results,
               limitations=["Diagnostic common-pair selection; no reconstruction or calibration validation.",
                            "Raw matches/descriptors remain in previous pinned artifacts; only verified correspondences imported."]))
    print("===== LEVEL 10.2 DATABASE PILOT: PASS =====")
    print("Summary SHA256:",sha(out/"summary.json"))
    print("No feature extraction, rematching, or SfM performed.")

if __name__=="__main__":
    main()
