"""Level 8 numerical diagnostics; no model fitting or selection."""
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree, ConvexHull, QhullError

def ratio(n,d):
    return float(n/d) if d else None

def stats(out,prefix,values,names):
    v=np.asarray(values,dtype=np.float64)
    v=v[np.isfinite(v)]
    for name in names:
        if not len(v):
            result=None
        elif name.startswith("p"):
            result=np.percentile(v,int(name[1:]),method="linear")
        elif name=="rmse":
            result=np.sqrt(np.mean(v*v))
        else:
            result=getattr(np,name)(v)
        out[prefix+"_"+name]=None if result is None else float(result)

def pixels(xy,w,h):
    xy=np.asarray(xy,dtype=np.float64)
    assert xy.ndim==2 and xy.shape[1]==2 and np.isfinite(xy).all()
    p=np.floor(xy+0.5).astype(np.int64)
    assert ((xy>=0)&(xy<[w,h])).all() and ((p>=0)&(p<[w,h])).all()
    return p[:,0],p[:,1]

def endpoint_context(mask,xy,legacy,edt=None):
    """Compact reusable per-feature arrays; EDT is exact Euclidean, padded zero."""
    h,w=mask.shape
    x,y=pixels(xy,w,h)
    cell=8*(8*y//h)+(8*x//w)
    # Match integer grid assignment exactly, even for non-divisible image sizes.
    eligible=np.zeros(64,bool)
    for gy in range(8):
        for gx in range(8):
            y0,y1=(gy*h+7)//8,((gy+1)*h+7)//8
            x0,x1=(gx*w+7)//8,((gx+1)*w+7)//8
            eligible[gy*8+gx]=np.any(mask[y0:y1,x0:x1]==255)
    if edt is None:
        edt=distance_transform_edt(np.pad(mask==255,1))[1:-1,1:-1]
    return dict(w=w,h=h,xy=xy,cell=cell,eligible=eligible,
                fg=mask[y,x]==255,dist=edt[y,x],legacy=legacy)

def spatial(out,side,c,raw_ids,unique_ids):
    q=c["xy"][unique_ids].astype(np.float64)
    n=len(q); area=c["w"]*c["h"]
    fg=c["fg"][unique_ids]
    cells=c["cell"][unique_ids]
    counts=np.bincount(cells,minlength=64)
    used=counts>0
    p=counts[used]/n if n else np.empty(0)
    hull=0.
    if n>=3 and np.linalg.matrix_rank(q-q[0])>=2:
        try:
            hull=float(ConvexHull(q).volume)
        except QhullError as exc:
            raise RuntimeError("Unexpected hull failure for non-collinear points") from exc
    vals={
        "grid_occupancy":float(used.sum()/64),
        "fg_grid_occupancy":float(len(np.unique(cells[fg]))/c["eligible"].sum()),
        "bbox_coverage":float(np.prod(np.ptp(q,axis=0))/area) if n else 0.,
        "hull_coverage":hull/area,
        "grid_entropy":float(-np.sum(p*np.log(p))/math.log(64)) if n else None,
        "grid_concentration":float(counts.max()/n) if n else None,
        "near_duplicate_fraction":float(np.mean(cKDTree(q).query(q,k=2)[0][:,1]<=1)) if n>1 else (0. if n else None),
        "fg_match_fraction":ratio(c["fg"][raw_ids].sum(),len(raw_ids)),
        "fg_inlier_fraction":ratio(fg.sum(),n),
        "boundary_risk_fraction":ratio((c["dist"][unique_ids]<=8).sum(),n),
        "legacy_boundary_risk_fraction":ratio(c["legacy"][unique_ids].sum(),n)}
    out.update({f"{k}_{side}":v for k,v in vals.items()})
    stats(out,"boundary_distance_px_"+side,c["dist"][unique_ids],("mean","median","min","p10","max"))

def extract(branch,m,g,ca,cb,status,homography_error):
    n=len(m["matches"]); k=g["estimation_indices"]; mask=g["inlier_mask"]
    ki=k[mask[k]]; r=g["sampson_px"]; native=g["native_inlier_mask"]
    a,b=int(mask.sum()),len(ki); hcount=int(g["homography_mask"][k].sum())
    f=g["F"]; valid=status=="ESTIMATED"; have_h=bool(np.isfinite(g["H"]).all())
    d=int((native[k]!=mask[k]).sum()); fmin=min(len(ca["xy"]),len(cb["xy"]))
    out=dict(raw_matches=n,unique_matches=len(k),raw_inliers=a,unique_inliers=b,
             raw_outliers=n-a,unique_outliers=len(k)-b,native_common_disagreement_count=d,
             homography_unique_inliers=hcount,nonfinite_residual_count=int((~np.isfinite(r)).sum()),
             raw_inlier_ratio=ratio(a,n),unique_inlier_ratio=ratio(b,len(k)),
             duplicate_coordinate_fraction=ratio(n-len(k),n),raw_feature_support=ratio(n,fmin),
             unique_inlier_feature_support=ratio(b,fmin),native_common_disagreement_fraction=ratio(d,len(k)),
             homography_unique_ratio=ratio(hcount,len(k)) if have_h else None,
             f_valid=valid,h_available=have_h,homography_dominant_legacy=bool(b and hcount>=.9*b),
             minimal_support_flag=bool(valid and b<15),homography_error=homography_error)
    sv=np.linalg.svd(f,compute_uv=False) if valid else None
    if valid:
        assert np.isfinite(f).all() and np.isclose(np.linalg.norm(f),1,rtol=1e-6,atol=1e-8)
        assert sv[1]>0 and sv[2]/sv[1]<1e-6 and sv[1]/sv[0]>1e-12
    else:
        assert np.isnan(f).all() and np.isnan(r).all() and not mask.any()
    for j in range(3):
        out[f"f_sv{j+1}"]=float(sv[j]) if valid else None
    out.update(f_sv3_over_sv2=ratio(sv[2],sv[1]) if valid else None,
               f_sv2_over_sv1=ratio(sv[1],sv[0]) if valid else None,
               f_numerical_rank=int(np.linalg.matrix_rank(f)) if valid else None)
    for subset,v in (("raw_all",r),("raw_inlier",r[mask]),("unique_inlier",r[ki])):
        stats(out,"sampson_px_"+subset,v,("mean","median","std","rmse","p90","p95"))
    for flag,subset in (("near_zero_legacy_flag","raw_inlier"),("near_zero_unique_flag","unique_inlier")):
        med=out["sampson_px_"+subset+"_median"]
        out[flag]=None if med is None else med<1e-6
    for side,c,j in (("a",ca,0),("b",cb,1)):
        spatial(out,side,c,m["matches"][:,j],m["matches"][ki,j])
    fg=ca["fg"][m["matches"][:,0]]&cb["fg"][m["matches"][:,1]]
    out.update(fg_match_fraction_both=ratio(fg.sum(),n),fg_inlier_fraction_both=ratio(fg[ki].sum(),b),
               background_leakage_fraction=ratio((~fg).sum(),n),background_inlier_leakage_fraction=ratio((~fg[ki]).sum(),b))
    names=("mean","median","std","min","max","p10","p90","p95")
    for prefix,key in (("sift_distance","distance"),("sift_second_distance","second_distance"),
                       ("sift_ratio","ratio"),("sift_score","scores"),("lightglue_score","scores")):
        v=m[key] if prefix.startswith(branch+"_") else np.empty(0)
        for subset in ("raw","raw_inlier","raw_outlier") if prefix.startswith("lightglue") else ("raw","raw_inlier"):
            sel=v if subset=="raw" or not len(v) else v[mask if subset=="raw_inlier" else ~mask]
            stats(out,prefix+"_"+subset,sel,names)
    return out

def validate(row,schema):
    fields=schema["fields"]
    if set(row)!=set(fields):
        raise ValueError(f"Field mismatch: missing={set(fields)-set(row)}, extra={set(row)-set(fields)}")
    for k,f in fields.items():
        v=row[k]; t=f["type"]
        if v is None:
            if not f["nullable"]: raise ValueError(f"Unexpected null: {k}")
            continue
        ok=(type(v) is str and bool(v)) if t=="string" else type(v) is bool if t=="boolean" else type(v) is int if t=="integer" else type(v) in (int,float) and math.isfinite(v)
        if not ok: raise ValueError(f"Invalid {k}: {v!r}")
        if f["valid_range"] is not None:
            lo,hi=f["valid_range"]
            if (lo is not None and v<lo-1e-10) or (hi is not None and v>hi+1e-10):
                raise ValueError(f"Out of range {k}: {v}")
