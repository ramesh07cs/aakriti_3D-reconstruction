"""Pinned independent geometry pilot/full runner; pixel Sampson residuals."""
import argparse,csv,json,hashlib,time
from pathlib import Path
from datetime import datetime
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1]
FULL=ROOT/'runs/matching-full-20261218-181657-630627'
PILOT=ROOT/'runs/matching-pilot-20261218-181425-267561'
AUDIT=ROOT/'runs/geometry-inputs-20261218-185154-987453/summary.json'
INPUT=ROOT/'runs/pairing-inputs-20261218-161151-801359/input_manifest.csv'
HASH={'sift':'17213bb650f909c158fc49c833019c1c507f5226c5249af362e4fe459cb3fee4','lightglue':'c27d893dc69bb59b71afb97bf01f7c845fe693da10d547197f445c9606e45ae1'}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def residual(F,a,b):
    x=np.c_[a,np.ones(len(a))];y=np.c_[b,np.ones(len(b))];u=x@F.T;v=y@F
    den=np.sum(u[:,:2]**2+v[:,:2]**2,axis=1)
    return np.sqrt(np.divide(np.sum(y*u,axis=1)**2,den,out=np.full(len(a),np.inf),where=den>1e-30))
def fit(a,b,s,method,t):
    homography_error=False;start=time.perf_counter();n=len(a);keep=[];seen_a=set();seen_b=set()
    for i in np.argsort(-s,kind='stable'):
        x,y=tuple(a[i]),tuple(b[i])
        if x not in seen_a and y not in seen_b:keep.append(i);seen_a.add(x);seen_b.add(y)
    k=np.array(sorted(keep),dtype=int);F=np.full((3,3),np.nan);H=F.copy();native=np.zeros(n,bool);mask=native.copy();r=np.full(n,np.nan);hm=mask.copy();status='INSUFFICIENT';rank=None
    if len(k)>=8 and all(np.linalg.matrix_rank(z[k]-z[k].mean(0))==2 for z in (a,b)):
        status='NO_MODEL';cv2.setRNGSeed(42)
        if method!='FM_RANSAC' or len(k)>=15:
            try:
                f,m=cv2.findFundamentalMat(a[k],b[k],getattr(cv2,method),t,.999,10000)
            except cv2.error:
                f,m=None,None
                status='F_ESTIMATION_ERROR'
            if f is not None and m is not None and m.size==len(k) and f.shape==(3,3) and np.isfinite(f).all() and np.linalg.norm(f)>0:
                f=f/np.linalg.norm(f);sv=np.linalg.svd(f,compute_uv=False);rank=float(sv[2]/sv[1]) if sv[1]>0 else None
                if rank is not None and rank<1e-6 and sv[1]/sv[0]>1e-12:
                    F=f;r=residual(F,a,b);mask=np.isfinite(r)&(r<=t);native[k]=m.ravel().astype(bool);status='ESTIMATED'
        else:status='INSUFFICIENT_RANSAC'
        cv2.setRNGSeed(42)
        try:
            h,_=cv2.findHomography(a[k],b[k],cv2.RANSAC,t,maxIters=10000,confidence=.999)
        except cv2.error:
            h=None
            homography_error=True
        if h is not None and np.isfinite(h).all():
            H=h; q=np.c_[a,np.ones(n)]@H.T; valid=np.abs(q[:,2])>1e-12; e=np.full(n,np.inf);e[valid]=np.linalg.norm(q[valid,:2]/q[valid,2,None]-b[valid],axis=1);hm=e<=t
    unique=int(mask[k].sum());count=int(mask.sum());hr=int(hm[k].sum());v=r[mask]
    stats=dict(status=status,raw=n,unique=len(k),inliers=count,unique_inliers=unique,ratio=count/n if n else 0,unique_ratio=unique/len(k) if len(k) else 0,median_px=float(np.median(v)) if count else None,mean_px=float(v.mean()) if count else None,rmse_px=float(np.sqrt(np.mean(v*v))) if count else None,p95_px=float(np.percentile(v,95)) if count else None,homography_unique_inliers=hr,homography_dominant=bool(unique and hr>=.9*unique),rank_ratio=rank,seconds=time.perf_counter()-start,acceptance='NOT_ASSESSED',homography_error=homography_error)
    return dict(F=F,H=H,estimation_indices=k,native_inlier_mask=native,inlier_mask=mask,sampson_px=r,homography_mask=hm),stats

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['pilot','full'],default='pilot');p.add_argument('--method',choices=['FM_RANSAC','USAC_MAGSAC']);p.add_argument('--threshold',type=float);args=p.parse_args()
    if args.mode=='full' and (args.method is None or args.threshold is None):p.error('Full requires explicitly approved method and threshold')
    assert json.loads(AUDIT.read_text(encoding='utf-8-sig'))['status']=='PASS'
    cv2.setNumThreads(1);configs=[(m,t) for m in ['FM_RANSAC','USAC_MAGSAC'] for t in [1.,1.5,2.,3.]] if args.mode=='pilot' else [(args.method,args.threshold)]
    run=ROOT/'runs'/('geometry-'+args.mode+'-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'));run.mkdir();inputs={r['image_id']:r for r in read(INPUT)};selected={r['image_id_a']+'|'+r['image_id_b'] for r in read(PILOT/'selected_pairs.csv')};rows=[]
    for branch in HASH:
        manifest=FULL/branch/'match_manifest.csv';assert sha(manifest)==HASH[branch];records=read(manifest);assert len(records)==934
        for index,rec in enumerate(records,1):
            if args.mode=='full' and (index%50==0 or index==len(records)):
                print(f'{branch}: processing {index}/{len(records)}',flush=True)
            label=rec['preview_id_a']+'/'+rec['preview_id_b'];pid=rec['pair_id'];key=rec['image_id_a']+'|'+rec['image_id_b']
            if args.mode=='pilot' and key not in selected and set(label.split('/'))!={'BOTTOM-030','MID-019'}:continue
            path=FULL/rec['archive'];assert sha(path)==rec['archive_sha256']
            with np.load(path,allow_pickle=False) as z:d={k:z[k] for k in ('matches','xy_a','xy_b','scores','image_id_a','image_id_b')}
            a,b,s=d['xy_a'].astype(float),d['xy_b'].astype(float),d['scores'];imgs=[cv2.imread(str(ROOT/inputs[rec['image_id_'+j]]['png_path'])) for j in ('a','b')];assert all(im is not None for im in imgs)
            for method,t in configs:
                out,stats=fit(a,b,s,method,t);folder=run/branch/f'{method}-{t:g}';folder.mkdir(parents=True,exist_ok=True);dest=folder/(pid+'.npz');np.savez_compressed(dest,**d,**out)
                for j,xy in enumerate((a,b)):
                    h,w=imgs[j].shape[:2];q=xy[out['inlier_mask']];stats[f'grid_coverage_{j}']=len(np.unique(np.clip((q/[w,h]*8).astype(int),0,7),axis=0))/64
                rows.append(dict(branch=branch,label=label,pair_id=pid,method=method,threshold_px=t,**stats,archive=dest.relative_to(run).as_posix(),archive_sha256=sha(dest),source_sha256=sha(path)))
                if args.mode=='pilot':
                    h=max(im.shape[0] for im in imgs);w=imgs[0].shape[1];canvas=np.zeros((h,w+imgs[1].shape[1],3),np.uint8)
                    for im,x in zip(imgs,(0,w)):canvas[:im.shape[0],x:x+im.shape[1]]=im
                    for flag,color in [(False,(30,30,230)),(True,(40,220,40))]:
                        ids=np.flatnonzero(out['inlier_mask']==flag)
                        for i in ids[np.linspace(0,len(ids)-1,min(80,len(ids)),dtype=int)]:cv2.line(canvas,tuple(np.rint(a[i]).astype(int)),tuple(np.rint(b[i]).astype(int)+[w,0]),color,1,cv2.LINE_AA)
                    scale=min(1,1600/canvas.shape[1]);assert cv2.imwrite(str(dest.with_suffix('.jpg')),cv2.resize(canvas,None,fx=scale,fy=scale))
    write(run/'geometry_manifest.csv',rows)
    summary=[]
    for branch in HASH:
        for method,t in configs:
            rr=[r for r in rows if (r['branch'],r['method'],r['threshold_px'])==(branch,method,t)];ok=[r for r in rr if r['status']=='ESTIMATED'];summary.append(dict(branch=branch,method=method,threshold=t,pairs=len(rr),estimated=len(ok),unique_inliers=sum(r['unique_inliers'] for r in rr),median_unique_ratio=float(np.median([r['unique_ratio'] for r in rr])),median_residual_px=float(np.median([r['median_px'] for r in ok if r['median_px'] is not None])) if any(r['median_px'] is not None for r in ok) else None,homography_dominant=sum(r['homography_dominant'] for r in rr),seconds=sum(r['seconds'] for r in rr)))
    result=dict(status='PASS',mode=args.mode,opencv=cv2.__version__,seed=42,threads=1,confidence=.999,max_iterations=10000,script_sha256=sha(Path(__file__)),summary=summary,diagnostic=[r for r in rows if set(r['label'].split('/'))=={'BOTTOM-030','MID-019'}]);(run/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result,indent=2));print('Run:',run)
if __name__=='__main__':main()
