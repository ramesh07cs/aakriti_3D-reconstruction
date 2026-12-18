"""Aakriti Level 6: independent raw correspondence branches."""
import argparse, csv, hashlib, json, time
from datetime import datetime
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
import torch
from lightglue import LightGlue

ROOT = Path(__file__).resolve().parents[1]
PAIR = 'runs/candidate-pairs-20261218-162353-574359/candidate_pairs.csv'
REC = PAIR.replace('candidate_pairs.csv','recovery_pairs.csv')
INPUT = 'runs/pairing-inputs-20261218-161151-801359/input_manifest.csv'
SIFT = 'runs/sift-features-20261218-170559-065929/feature_manifest.csv'
SP = 'runs/superpoint-features-20261218-173738-896445/feature_manifest.csv'
AUDIT = 'runs/matching-inputs-20261218-181030-166443/summary.json'
RATIO = .75

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def require(ok, msg):
    if not ok: raise RuntimeError(msg)
def read(p):
    with (ROOT/p).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def write(p, rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def dump(p,obj): p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
def index(rows):
    d={r['image_id']:r for r in rows}; require(len(d)==len(rows)==96,'Image manifest mismatch'); return d

def classical(a,b):
    bf=cv2.BFMatcher(cv2.NORM_L2)
    knn=bf.knnMatch(a['descriptors'],b['descriptors'],k=2)
    raw=np.array([(m.queryIdx,m.trainIdx,n.trainIdx,m.distance,n.distance) for pair in knn if len(pair)==2 for m,n in [pair]],dtype=np.float64).reshape(-1,5)
    ratio=np.divide(raw[:,3],raw[:,4],out=np.ones(len(raw)),where=raw[:,4]>0)
    good=np.flatnonzero((raw[:,4]>0)&(ratio<RATIO))
    # Resolve repeated target indices by lowest ratio, then distance, then query index.
    order=sorted(good,key=lambda i:(ratio[i],raw[i,3],raw[i,0])); seen=set(); keep=[]
    for i in order:
        target=int(raw[i,1])
        if target not in seen: seen.add(target); keep.append(i)
    k=np.array(sorted(keep),dtype=np.int64)
    return dict(matches=raw[k,:2].astype(np.int32),scores=(1-ratio[k]).astype(np.float32),distance=raw[k,3].astype(np.float32),second_distance=raw[k,4].astype(np.float32),ratio=ratio[k].astype(np.float32),knn_indices=raw[:,:3].astype(np.int32),knn_distances=raw[:,3:].astype(np.float32),knn_ratios=ratio.astype(np.float32),ratio_pass_count=np.array(len(good)))

def learned(model,a,b):
    def pack(x):
        return {'keypoints':torch.from_numpy(x['xy']).float()[None].cuda(), 'descriptors':torch.from_numpy(x['descriptors']).float()[None].cuda(), 'image_size':torch.from_numpy(x['image_size_wh']).float()[None].cuda()}
    with torch.inference_mode():
        out=model({'image0':pack(a),'image1':pack(b)})
    def arr(k): return out[k][0].detach().cpu().numpy()
    return dict(matches=arr('matches').astype(np.int32),scores=arr('scores').astype(np.float32),matches0=arr('matches0'),matches1=arr('matches1'),matching_scores0=arr('matching_scores0'),matching_scores1=arr('matching_scores1'),stop=np.array(int(out['stop'])))

def validate(d,a,b):
    m=d['matches']; s=d['scores']; require(m.ndim==2 and m.shape[1]==2 and s.shape==(len(m),),'Output shape')
    require(np.isfinite(s).all() and ((s>=0)&(s<=1)).all(),'Invalid scores')
    for j,x in enumerate((a,b)):
        require(((m[:,j]>=0)&(m[:,j]<len(x['xy']))).all(),'Index bounds')
        require(len(np.unique(m[:,j]))==len(m),'Repeated feature index')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['pilot','full'],default='pilot'); args=p.parse_args()
    audit=json.loads((ROOT/AUDIT).read_text(encoding='utf-8-sig')); require(audit['status']=='PASS','Input audit missing')
    for path,h in audit['pinned_hashes'].items(): require(sha(ROOT/path)==h,'Changed input: '+path)
    pairs=read(PAIR); require(len(pairs)==934 and len(read(REC))==3626,'Pair counts')
    if args.mode=='pilot':
        groups=sorted({r['ring_pair'] for r in pairs}); chosen=[]
        for g in groups:
            rows=sorted((r for r in pairs if r['ring_pair']==g),key=lambda r:(float(r['combined_similarity']),r['image_id_a'],r['image_id_b']))
            chosen.extend([rows[0],rows[-1]])
        pairs=chosen; require(len(pairs)==12,'Pilot count')
    inputs=index(read(INPUT)); manifests={'sift':index(read(SIFT)),'lightglue':index(read(SP))}
    @lru_cache(maxsize=16)
    def load(branch,i):
        r=manifests[branch][i]; path=(ROOT/SIFT).parent/r['feature_file'] if branch=='sift' else ROOT/r['feature_path']
        require(sha(path)==r['feature_sha256'],'Archive hash mismatch')
        with np.load(path,allow_pickle=False) as z: return {k:z[k] for k in ('xy','descriptors','image_size_wh')}
    require(torch.cuda.is_available(),'CUDA required')
    model=LightGlue(features='superpoint',filter_threshold=.1).eval().cuda()
    weights=list((Path(torch.hub.get_dir())/'checkpoints').glob('*superpoint*lightglue*.pth'))
    require(any(sha(w)==audit['api_smoke_test']['weights_sha256'] for w in weights),'LightGlue weight hash mismatch')
    run=ROOT/'runs'/('matching-'+args.mode+'-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f')); run.mkdir(parents=True)
    write(run/'selected_pairs.csv',pairs)
    dump(run/'parameters.json',{'mode':args.mode,'input_audit':AUDIT,'input_hashes':audit['pinned_hashes'],'script_sha256':sha(Path(__file__)),'ratio':RATIO,'sift_unique_target':'lowest ratio then distance then query index','sift_score':'1-ratio, not probability','lightglue':dict(vars(model.conf)),'weights_sha256':audit['api_smoke_test']['weights_sha256'],'torch':torch.__version__,'opencv':cv2.__version__,'gpu':torch.cuda.get_device_name(0),'geometry_verified':False})
    results={}
    for branch in ('sift','lightglue'):
        folder=run/branch; folder.mkdir(); records=[]
        for n,r in enumerate(pairs,1):
            ia,ib=r['image_id_a'],r['image_id_b']; pid=hashlib.sha256((ia+'|'+ib).encode()).hexdigest()
            row={**r,'pair_id':pid,'branch':branch,'status':'FAILED','error':'','match_count':0,'features_a':0,'features_b':0,'seconds':None,'peak_gpu_mib':None,'score_mean':None,'score_median':None,'archive':'','archive_sha256':''}
            try:
                a,b=load(branch,ia),load(branch,ib); row.update(features_a=len(a['xy']),features_b=len(b['xy']))
                if branch=='lightglue': torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                t=time.perf_counter(); d=classical(a,b) if branch=='sift' else learned(model,a,b)
                if branch=='lightglue': torch.cuda.synchronize(); row['peak_gpu_mib']=torch.cuda.max_memory_allocated()/2**20
                row['seconds']=time.perf_counter()-t; validate(d,a,b)
                m=d['matches']; d.update(xy_a=a['xy'][m[:,0]],xy_b=b['xy'][m[:,1]],image_id_a=np.array(ia),image_id_b=np.array(ib))
                path=folder/(pid+'.npz'); np.savez_compressed(path,**d)
                row.update(status='PASS',match_count=len(m),archive=path.relative_to(run).as_posix(),archive_sha256=sha(path),score_mean=float(d['scores'].mean()) if len(m) else None,score_median=float(np.median(d['scores'])) if len(m) else None)
                if args.mode=='pilot':
                    imgs=[cv2.imread(str(ROOT/inputs[i]['png_path'])) for i in (ia,ib)]
                    require(all(im is not None for im in imgs),'Overlay image read failed')
                    canvas=np.zeros((max(im.shape[0] for im in imgs),sum(im.shape[1] for im in imgs),3),np.uint8)
                    offset=imgs[0].shape[1]
                    for im,x in zip(imgs,(0,offset)): canvas[:im.shape[0],x:x+im.shape[1]]=im
                    for j in np.linspace(0,len(m)-1,min(100,len(m)),dtype=int):
                        u=np.rint(d['xy_a'][j]).astype(int); v=np.rint(d['xy_b'][j]).astype(int)+[offset,0]
                        cv2.line(canvas,tuple(u),tuple(v),(50,220,80),1,cv2.LINE_AA)
                    scale=min(1,1600/canvas.shape[1]); canvas=cv2.resize(canvas,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                    require(cv2.imwrite(str(folder/(pid+'.jpg')),canvas),'Overlay write failed')
            except Exception as e:
                row.update(status='FAILED',error=str(e))
                if branch=='lightglue': torch.cuda.empty_cache()
            records.append(row); print(f"{branch} {n}/{len(pairs)} {r['preview_id_a']} {r['preview_id_b']} {row['status']} matches={row['match_count']} seconds={row['seconds']}",flush=True)
            write(folder/'match_manifest.csv',records)
        ok=[r for r in records if r['status']=='PASS']; counts=[r['match_count'] for r in ok]
        results[branch]={'passed':len(ok),'failed':len(records)-len(ok),'zero_matches':counts.count(0),'min':min(counts) if counts else None,'median':float(np.median(counts)) if counts else None,'max':max(counts) if counts else None,'matching_seconds':sum(r['seconds'] for r in ok)}
    passed=all(v['failed']==0 for v in results.values()); summary={'status':'PASS' if passed else 'FAILED','pairs':len(pairs),'branches':results,'geometry_verified':False}; dump(run/'summary.json',summary); print(json.dumps(summary,indent=2)); print('Run:',run); raise SystemExit(0 if passed else 1)
if __name__=='__main__': main()
