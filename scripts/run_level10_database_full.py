"""Level 10.3: full three-database import and mapper-cache audit, not SfM."""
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
PILOT = ROOT / "runs/colmap-db-pilot-20261218-220406-263859"
PILOT_SHA = "748ec1976935560d83853e9971b86e9c5ea0c8734078ecc431b5f7863892f025"
GROUPS = ("sift_baseline", "learned_baseline", "hybrid")
# pairs, inliers, keypoints, connected images, components, largest component
EXPECTED = {
    "sift_baseline": (168, 14493, 371946, 91, 7, 80),
    "learned_baseline": (779, 498659, 339043, 96, 1, 96),
    "hybrid": (779, 454013, 710989, 96, 1, 96),
}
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

def graph_stats(ids, edges):
    adj={i:set() for i in ids}
    for a,b in edges:
        adj[a].add(b); adj[b].add(a)
    seen=set(); sizes=[]
    for i in adj:
        if i in seen:
            continue
        todo=[i]; seen.add(i); n=0
        while todo:
            a=todo.pop(); n+=1
            for b in adj[a]-seen:
                seen.add(b); todo.append(b)
        sizes.append(n)
    return len([i for i in adj if adj[i]]), len(sizes), max(sizes)

def check_pilot_subset(pilot_path, full_path, image_ids, pair_ids):
    """Read-only independent comparison of persisted pilot rows against full rows."""
    with sqlite3.connect(pilot_path.resolve().as_uri()+"?mode=ro",uri=True) as a, \
         sqlite3.connect(full_path.resolve().as_uri()+"?mode=ro",uri=True) as b:
        for table,key in (("cameras","camera_id"),("rigs","rig_id"),("frames","frame_id"),
                          ("frame_data","frame_id"),("images","image_id"),("keypoints","image_id"),
                          ("two_view_geometries","pair_id")):
            ids=pair_ids if table=="two_view_geometries" else image_ids
            old=a.execute("SELECT * FROM "+table+" ORDER BY "+key).fetchall()
            new=[]
            for i in sorted(ids):
                new+=b.execute("SELECT * FROM "+table+" WHERE "+key+"=?",(i,)).fetchall()
            check(old==new and len(old)==len(ids), "Pilot/full persisted subset mismatch: "+table)

def main():
    check(pc.__version__ == "4.2.1", "Unexpected PyCOLMAP version")
    p = read_json(verified(PREFLIGHT/"summary.json", PRE_SHA))
    s = read_json(verified(FULL/"summary.json", FULL_SHA))
    pilot=read_json(verified(PILOT/"summary.json", PILOT_SHA))
    check(p["status"] == s["status"] == pilot["status"] == "PASS", "Source run not PASS")
    check(pilot["source_preflight_sha256"]==PRE_SHA and pilot["source_full_sha256"]==FULL_SHA,
          "Pilot lineage mismatch")
    for g in GROUPS:
        verified(PILOT/(g+".sqlite"),pilot["groups"][g]["sha256"])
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
    selected_by_group={g:sorted(pid for group,pid in ms if group==g) for g in GROUPS}
    for g, selected in selected_by_group.items():
        check((len(selected),sum(int(ms[g,pid]["unique_inliers"]) for pid in selected))==EXPECTED[g][:2],
              "Unexpected export totals for "+g)
    check(len(pilot["pairs"])==2 and len(pilot["images"])==4, "Pilot footprint changed")
    chosen_images=sorted(img)
    pilot_image_ids=[ids[i] for i in pilot["images"]]
    pilot_pair_ids={}
    for g in GROUPS:
        pilot_pair_ids[g]=[]
        for pid in pilot["pairs"]:
            r=ms[g,pid]
            ia,ib=sorted((ids[r["image_id_a"]],ids[r["image_id_b"]]))
            pilot_pair_ids[g].append(ia*2147483647+ib)
    out = ROOT/"runs"/("colmap-db-full-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(exist_ok=False)
    print("Run:", out.relative_to(ROOT).as_posix(), flush=True)
    write_json(out/"import_plan.json", dict(
        source_preflight_sha256=PRE_SHA, source_full_sha256=FULL_SHA,
        source_pilot_sha256=PILOT_SHA, image_ids=ids, selected_pairs=selected_by_group,
        recovery_pairs_preserved=3626,
        camera_model="SIMPLE_RADIAL", focal_initialization="1.2 * max(width,height)",
        camera_grouping="one provisional camera and trivial rig/frame per image",
        pixel_shift=[0.5,0.5], configuration=3, raw_matches="not imported",
        descriptors="not imported", purpose="full SfM input database integration"))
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
        selected=selected_by_group[group]
        pair_count,inlier_count,kp_count,connected,components,largest=EXPECTED[group]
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
            check(sum(len(x) for x in keypoints.values())==kp_count,"Total keypoint count mismatch")
            for step,pid in enumerate(selected,1):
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
                check((ia,ib) not in expected, "Duplicate numeric image pair")
                expected[(ia,ib)]=(mm,F)
                if step%100==0 or step==len(selected):
                    print(f"{group}: {step}/{len(selected)} verified pairs imported",flush=True)
            check(len(expected)==pair_count and sum(len(mm) for mm,_ in expected.values())==inlier_count,
                  "Verified correspondence count mismatch")
            check(graph_stats(ids.values(), expected)==(connected,components,largest),
                  "Graph topology differs from Level 9")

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
            loaded=cache.num_images()
            active_ids={i for a,b in expected for i in (a,b)}
            check(len(active_ids)==connected and connected<=loaded<=len(chosen_images),
                  "Mapper cache image count differs")
            check(all(cache.exists_image(i) for i in active_ids),"Mapper omitted an active image")
            cache_image_ids=[i for i in sorted(ids.values()) if cache.exists_image(i)]
            check(len(cache_image_ids)==loaded,"Mapper cache image inventory differs")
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
        check(counts["descriptors"]==counts["matches"]==0 and counts["two_view_geometries"]==pair_count,
              "Unexpected match semantics/counts")
        check_pilot_subset(PILOT/(group+".sqlite"),path,pilot_image_ids,pilot_pair_ids[group])
        verified(PILOT/(group+".sqlite"),pilot["groups"][group]["sha256"])
        results[group]=dict(rows=counts,verified_inliers=inlier_count,keypoint_count=kp_count,
                            graph_connected_images=connected, graph_components=components,
                            largest_component=largest, isolated_images=96-connected,
                            mapper_cache_images=loaded, mapper_cache_image_ids=cache_image_ids,
                            mapper_cache="PASS", pilot_subset="PASS", sha256=sha(path))
        print(group,"readback, SQL integrity, pilot equivalence and mapper cache: PASS",flush=True)
        print(f"  images=96, keypoints={kp_count}, pairs={pair_count}, inliers={inlier_count}, cache_images={loaded}, components={components}, largest={largest}",flush=True)
    write_json(out/"summary.json",dict(status="PASS",stage="10.3",source_preflight_sha256=PRE_SHA,
               source_full_sha256=FULL_SHA,source_pilot_sha256=PILOT_SHA,images=96,
               candidate_pairs=934,recovery_pairs_preserved=3626,groups=results,
               limitations=["Provisional per-image intrinsics; no reconstruction or calibration validation.",
                            "Raw matches/descriptors remain in previous pinned artifacts; only verified correspondences imported."],
               output_sha256={f.name:sha(f) for f in sorted(out.iterdir()) if f.is_file()}))
    print("===== LEVEL 10.3 FULL DATABASE INTEGRATION: PASS =====")
    print("Summary SHA256:",sha(out/"summary.json"))
    print("No feature extraction, rematching, or SfM performed.")

if __name__=="__main__":
    main()
