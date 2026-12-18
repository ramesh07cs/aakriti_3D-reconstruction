"""Independent saved-output audit for Aakriti Level 6 (no matching or GPU inference)."""
import csv
import hashlib
import itertools
import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
FULL = RUNS / "matching-full-20261218-181657-630627"
PILOT = RUNS / "matching-pilot-20261218-181425-267561"
AUDIT = RUNS / "matching-inputs-20261218-181030-166443" / "summary.json"
CAND = RUNS / "candidate-pairs-20261218-162353-574359"
SIFT = RUNS / "sift-features-20261218-170559-065929"
SP = RUNS / "superpoint-features-20261218-173738-896445"
INPUT = RUNS / "pairing-inputs-20261218-161151-801359" / "input_manifest.csv"

def check(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def js(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def key(row):
    return row["image_id_a"], row["image_id_b"]

def unique(rows, func):
    result = {func(r): r for r in rows}
    check(len(result) == len(rows), "Duplicate manifest entries")
    return result

def close(a, b):
    return bool(np.allclose(a, b, atol=2e-6, rtol=2e-6))

def finite(x, shape):
    check(x.shape == shape and np.isfinite(x).all(), "Invalid numerical array")

def ints(x, shape):
    check(x.shape == shape and np.issubdtype(x.dtype, np.integer), "Invalid index array")

def safe(base, relative):
    path = (base / relative).resolve()
    check(path.is_relative_to(base.resolve()), "Path outside expected directory")
    return path

def index_bounds(x, limit):
    check(((x >= 0) & (x < limit)).all(), "Index out of bounds")

def load_features(branch, ids):
    base = SIFT if branch == "sift" else SP
    rows = unique(read(base / "feature_manifest.csv"), lambda r: r["image_id"])
    check(set(rows) == ids, "Feature image set mismatch")
    result = {}
    for ident, r in rows.items():
        check(r["status"] == "PASS", "Invalid feature status")
        path = safe(base, r["feature_file"]) if branch == "sift" else safe(ROOT, r["feature_path"])
        check(sha(path) == r["feature_sha256"], "Source feature hash mismatch: " + ident)
        with np.load(path, allow_pickle=False) as z:
            xy, size = z["xy"], z["image_size_wh"]
            finite(xy, (int(r["retained"]), 2))
            check(size.shape == (2,) and (size > 0).all(), "Invalid image size")
            check(((xy >= 0) & (xy < size)).all(), "Source coordinate outside image")
            result[ident] = xy
    return result

def verify_classical(z, m, s, na, nb):
    n = len(m)
    indices, distances, ratios = z["knn_indices"], z["knn_distances"], z["knn_ratios"]
    ints(indices, (len(indices), 3))
    finite(distances, (len(indices), 2))
    finite(ratios, (len(indices),))
    check(len(indices) == (na if nb >= 2 else 0), "Incomplete KNN queries")
    index_bounds(indices[:, 0], na)
    index_bounds(indices[:, 1:], nb)
    check(len(set(indices[:, 0])) == len(indices), "Repeated KNN query")
    check((indices[:, 1] != indices[:, 2]).all(), "Duplicate nearest neighbors")
    check((distances >= 0).all() and (distances[:, 0] <= distances[:, 1]).all(), "Invalid KNN distances")
    recomputed = np.divide(distances[:, 0], distances[:, 1], out=np.ones(len(indices)), where=distances[:, 1]>0)
    check(close(recomputed, ratios), "KNN ratio mismatch")
    # Float32 storage may round a ratio very near 0.75; allow that ambiguity only.
    good = np.flatnonzero((distances[:, 1]>0) & (ratios<.75))
    actual_count = int(z["ratio_pass_count"])
    near = np.abs(ratios-.75) <= 2e-7
    check(abs(actual_count-len(good)) <= int(near.sum()), "Ratio pass count mismatch")
    for field in ("distance", "second_distance", "ratio"):
        finite(z[field], (n,))
    check(((z["ratio"] >= 0) & (z["ratio"] <= .7500002)).all(), "Retained ratio outside threshold")
    check((z["second_distance"] > 0).all() and close(z["distance"]/z["second_distance"], z["ratio"]), "Retained distance/ratio mismatch")
    check(close(s, 1-z["ratio"]), "SIFT score mismatch")
    lookup = {int(q): i for i, q in enumerate(indices[:, 0])}
    k = np.array([lookup[int(q)] for q in m[:,0]], dtype=int)
    check(np.array_equal(m, indices[k,:2]), "SIFT correspondence not in KNN results")
    check(close(z["distance"], distances[k,0]) and close(z["second_distance"], distances[k,1]) and close(z["ratio"], ratios[k]), "Retained KNN statistics mismatch")
    # Independent duplicate-target selection using stored data; ties rounded to
    # float32 are reported as ambiguous rather than asserted to be exact.
    for target in np.unique(indices[good,1]):
        candidates = good[indices[good,1]==target]
        chosen = k[indices[k,1]==target]
        if len(chosen)==0:
            check(near[candidates].all(), "Eligible SIFT target missing")
            continue
        check(len(chosen)==1, "Repeated SIFT target")
        check(ratios[chosen[0]] <= ratios[candidates].min()+2e-7, "SIFT target not best ratio")
    return int(near.sum())

def verify_learned(z, m, s, na, nb):
    f, g = z["matches0"], z["matches1"]
    fs, gs = z["matching_scores0"], z["matching_scores1"]
    ints(f, (na,)); ints(g, (nb,))
    finite(fs, (na,)); finite(gs, (nb,))
    check(((f>=-1)&(f<nb)).all() and ((g>=-1)&(g<na)).all(), "Invalid dense match indices")
    check(((fs>=0)&(fs<=1)).all() and ((gs>=0)&(gs<=1)).all(), "Invalid dense scores")
    ii = np.flatnonzero(f>=0)
    jj = np.flatnonzero(g>=0)
    check(len(ii)==len(jj)==len(m), "Dense/compact match count mismatch")
    check(np.array_equal(g[f[ii]], ii), "Nonreciprocal learned indices")
    check(np.array_equal(m[np.argsort(m[:,0])], np.column_stack((ii,f[ii]))), "Dense/compact correspondences differ")
    check(close(s,fs[m[:,0]]) and close(s,gs[m[:,1]]), "Dense/compact scores differ")
    check((s>=.1-2e-6).all(), "Learned match below configured threshold")
    check(z["stop"].shape==() and 1<=int(z["stop"])<=9, "Stopping layer invalid")

def audit_branch(run, branch, expected, features):
    folder = run / branch
    rows = unique(read(folder / "match_manifest.csv"), key)
    check(set(rows)==set(expected), "Branch pair set mismatch")
    expected_files = set()
    counts, times, peaks, zeros, hashes, compact, ambiguous = [], [], [], [], {}, {}, 0
    overlays = 0
    for ix, (pair,r) in enumerate(rows.items(), 1):
        label = r["preview_id_a"]+"/"+r["preview_id_b"]
        try:
            check(all(r[k]==v for k,v in expected[pair].items()), "Pair metadata mismatch")
            check(r["branch"]==branch and r["status"]=="PASS" and not r["error"], "Failed/wrong branch record")
            pid = hashlib.sha256("|".join(pair).encode()).hexdigest()
            check(r["pair_id"]==pid and r["archive"]==branch+"/"+pid+".npz", "Archive identity mismatch")
            path = safe(run, r["archive"])
            expected_files.add(path)
            check(sha(path)==r["archive_sha256"], "Archive hash mismatch")
            a,b = (features[i] for i in pair)
            n = int(r["match_count"])
            check(n>=0 and int(r["features_a"])==len(a) and int(r["features_b"])==len(b), "Feature count mismatch")
            with np.load(path, allow_pickle=False) as z:
                m,s = z["matches"],z["scores"]
                ints(m,(n,2)); finite(s,(n,))
                check(((s>=0)&(s<=1)).all(), "Score range")
                check(z["image_id_a"].item()==pair[0] and z["image_id_b"].item()==pair[1], "Embedded IDs mismatch")
                for j,xy in enumerate((a,b)):
                    index_bounds(m[:,j],len(xy))
                    check(len(np.unique(m[:,j]))==n,"Nonunique correspondence")
                    check(np.array_equal(z[("xy_a","xy_b")[j]],xy[m[:,j]]),"Saved pixel coordinates mismatch")
                if branch=="sift":
                    ambiguous += verify_classical(z,m,s,len(a),len(b))
                else:
                    verify_learned(z,m,s,len(a),len(b))
                if n:
                    check(close(float(r["score_mean"]),s.mean()) and close(float(r["score_median"]),np.median(s)),"Score statistics mismatch")
                else:
                    check(not r["score_mean"] and not r["score_median"], "Empty scores must have empty statistics")
                compact[pair] = (m.copy(),s.copy())
            duration = float(r["seconds"])
            check(math.isfinite(duration) and duration>=0,"Invalid runtime")
            times.append(duration); counts.append(n)
            if branch=="lightglue":
                peak = float(r["peak_gpu_mib"])
                check(math.isfinite(peak) and peak>=0,"Invalid GPU memory")
                peaks.append(peak)
            if not n: zeros.append(label)
            if run==PILOT:
                im = cv2.imread(str(folder / (pid+".jpg")))
                check(im is not None and im.size>0,"Missing/undecodable pilot overlay")
                overlays += 1
                hashes[pid+".jpg"] = sha(folder / (pid+".jpg"))
        except Exception as exc:
            raise RuntimeError(f"{run.name} {branch} {label}: {exc}") from exc
        if ix%100==0 or ix==len(rows):
            print(f"{run.name} {branch}: {ix}/{len(rows)} audited",flush=True)
    check(set(folder.glob("*.npz"))==expected_files,"Missing or extra NPZ files")
    if run==PILOT:
        check(len(list(folder.glob("*.jpg")))==12,"Pilot overlay count mismatch")
    computed=dict(passed=len(counts),failed=0,zero_matches=len(zeros),min=min(counts),median=float(np.median(counts)),max=max(counts),matching_seconds=sum(times))
    recorded=js(run/"summary.json")["branches"][branch]
    for field,value in computed.items():
        check(close(value,recorded[field]),"Summary mismatch: "+field)
    return {**computed,"total_matches":sum(counts),"zero_match_pairs":zeros,"peak_gpu_mib":max(peaks) if peaks else None,"overlays_decoded":overlays,"overlay_sha256":hashes,"near_ratio_threshold_queries":ambiguous,"manifest_sha256":sha(folder/"match_manifest.csv")},compact

def main():
    audit=js(AUDIT)
    check(audit["status"]=="PASS","Level 6.1 audit not passed")
    for path,h in audit["pinned_hashes"].items():
        check(sha(safe(ROOT,path))==h,"Pinned input modified: "+path)
    ids=set(unique(read(INPUT),lambda r:r["image_id"]))
    check(len(ids)==96,"Image count mismatch")
    candidates=unique(read(CAND/"candidate_pairs.csv"),key)
    recovery=unique(read(CAND/"recovery_pairs.csv"),key)
    all_pairs={frozenset(p) for p in itertools.combinations(ids,2)}
    c={frozenset(p) for p in candidates}; r={frozenset(p) for p in recovery}
    check(len(candidates)==len(c)==934 and len(recovery)==len(r)==3626 and not c&r and c|r==all_pairs,"Pair partition mismatch")
    pilot={}
    for ring in sorted({row["ring_pair"] for row in candidates.values()}):
        group=sorted((v for v in candidates.values() if v["ring_pair"]==ring),key=lambda v:(float(v["combined_similarity"]),*key(v)))
        for row in (group[0],group[-1]): pilot[key(row)]=row
    check(len(pilot)==12,"Pilot selection mismatch")
    for run,mode,expected in ((FULL,"full",candidates),(PILOT,"pilot",pilot)):
        check(unique(read(run/"selected_pairs.csv"),key)==expected,"Selected pair metadata mismatch")
        p=js(run/"parameters.json"); s=js(run/"summary.json")
        check(p["mode"]==mode and p["input_hashes"]==audit["pinned_hashes"] and p["ratio"]==.75 and p["lightglue"]["filter_threshold"]==.1,"Run settings mismatch")
        check(p["weights_sha256"]==audit["api_smoke_test"]["weights_sha256"],"Model provenance mismatch")
        check(p["script_sha256"]==sha(ROOT/"scripts/run_level6_matching.py"),"Matching script changed")
        check(s["status"]=="PASS" and s["pairs"]==len(expected) and s["geometry_verified"] is False and p["geometry_verified"] is False,"Summary/status mismatch")
    check(js(FULL/"parameters.json")["lightglue"]==js(PILOT/"parameters.json")["lightglue"],"Learned configuration changed")
    report={"status":"PASS","full_run":FULL.relative_to(ROOT).as_posix(),"pilot_run":PILOT.relative_to(ROOT).as_posix(),"candidate_pairs":934,"recovery_pairs":3626,"feature_archives_audited":192,"full_archives_audited":1868,"pilot_archives_audited":24,"geometry_verified":False,"mask_review":"PENDING","branches":{},"script_sha256":sha(Path(__file__)),"matching_script_sha256":sha(ROOT/"scripts/run_level6_matching.py")}
    for branch in ("sift","lightglue"):
        features=load_features(branch,ids)
        pstats,pm=audit_branch(PILOT,branch,pilot,features)
        fstats,fm=audit_branch(FULL,branch,candidates,features)
        comparison=[]
        for pair,(m,s) in pm.items():
            full_m,full_s=fm[pair]
            same=np.array_equal(m,full_m)
            comparison.append({"pair":pilot[pair]["preview_id_a"]+"/"+pilot[pair]["preview_id_b"],"pilot_count":len(m),"full_count":len(full_m),"exact_indices":same,"exact_scores":same and np.array_equal(s,full_s)})
        report["branches"][branch]={"full":fstats,"pilot":pstats,"pilot_full_exact_indices":sum(x["exact_indices"] for x in comparison),"pilot_full_exact_scores":sum(x["exact_scores"] for x in comparison),"comparison":comparison}
    dest=RUNS/("matching-audit-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    dest.mkdir()
    (dest/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    concise={k:v for k,v in report.items() if k!="branches"}
    concise["branches"]={b:{"full":{k:v for k,v in d["full"].items() if k!="overlay_sha256"},"pilot_overlays":d["pilot"]["overlays_decoded"],"pilot_full_exact_indices":d["pilot_full_exact_indices"],"pilot_full_exact_scores":d["pilot_full_exact_scores"]} for b,d in report["branches"].items()}
    print("\n===== LEVEL 6 CHECKPOINT: PASS =====")
    print(json.dumps(concise,indent=2))
    print("Run:",dest)

if __name__=="__main__":
    main()
