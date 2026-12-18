"""Aakriti Level 7.1: pinned saved-input audit and synthetic API smoke tests.
Run from scripts/ using the existing venv. No real-pair geometry is fitted.
--math-only tests the residual implementation without OpenCV or project data.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs'
CAND = RUNS / 'candidate-pairs-20261218-162353-574359'
INPUT = RUNS / 'pairing-inputs-20261218-161151-801359/input_manifest.csv'
SIFT = RUNS / 'sift-features-20261218-170559-065929'
SP = RUNS / 'superpoint-features-20261218-173738-896445'
INPUT_AUDIT = RUNS / 'matching-inputs-20261218-181030-166443/summary.json'
PILOT = RUNS / 'matching-pilot-20261218-181425-267561'
FULL = RUNS / 'matching-full-20261218-181657-630627'
AUDIT = RUNS / 'matching-audit-20261218-182853-742808/summary.json'
PINS = {
    INPUT: 'd14ed10555199daf32aea96e2eebf64a804aee3e05cd24506ee34c9a359b2204',
    CAND/'candidate_pairs.csv': 'fd540e10a0a7dd83765f8588e4f4cf6765f9995b5ac59bbc8f4c5131c4edb2ee',
    CAND/'recovery_pairs.csv': '589044c5828b9b406262cf762669c1bb5976aaaa1d1363dce8e85bf1b440c0f1',
    SIFT/'feature_manifest.csv': 'ca579d365fdcf5bcfc4f421bd42fe2d132f29124e4eefdc5e4b5604c8d4099f5',
    SIFT/'parameters.json': '10e6543f6c4aced713190177992740ff9f6dc68b06185bc48256fc15042a8ad1',
    SP/'feature_manifest.csv': '6b16a04324d67989adda75c18008157daac0167125b0da0f64e73d056a6db037',
    SP/'parameters.json': '5ab9e99e18a1073047190c9cc2feee04f8417579381d8eec1af14e29db1d0533',
    FULL/'sift/match_manifest.csv': '17213bb650f909c158fc49c833019c1c507f5226c5249af362e4fe459cb3fee4',
    FULL/'lightglue/match_manifest.csv': 'c27d893dc69bb59b71afb97bf01f7c845fe693da10d547197f445c9606e45ae1',
}
SCRIPT_PINS = {'run_level6_matching.py': 'e01fd0716fe7c2428e93357bca7dabb0c76c1a5e39d4a3353479f75cd816ca6f',
               'verify_level6_checkpoint.py': 'eca650c384c3dc18eda5a0ec34dc18fb6fb7a15f3f5262b5005b695ecf4ecd21'}
WEIGHT = '6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a'
SEED = 42


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def safe(base, rel):
    p = (base / rel).resolve()
    require(p.is_relative_to(base.resolve()), f'Unexpected path: {p}')
    return p


def pinned(p, h):
    require(p.is_file() and sha(p) == h, f'Hash or file mismatch: {p}')


def js(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def index(rs, key):
    d = {key(r): r for r in rs}
    require(len(d) == len(rs), 'Duplicate manifest identity')
    return d


def key(r):
    return r['image_id_a'], r['image_id_b']


def sampson_px2(F, a, b):
    """Squared first-order geometric residual. Undefined denominator -> +inf."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    require(a.shape == b.shape and a.ndim == 2 and a.shape[1] == 2, 'Bad coordinate shape')
    F = np.asarray(F, dtype=np.float64)
    require(F.shape == (3, 3) and np.isfinite(F).all(), 'Invalid F')
    scale = np.linalg.norm(F)
    require(scale > 0 and np.isfinite(scale), 'Zero/invalid F')
    F = F / scale
    x = np.column_stack((a, np.ones(len(a))))
    y = np.column_stack((b, np.ones(len(b))))
    fx = x @ F.T
    fty = y @ F
    num = np.einsum('ij,ij->i', y, fx)**2
    den = (fx[:, :2]**2).sum(1) + (fty[:, :2]**2).sum(1)
    return np.divide(num, den, out=np.full(len(a), np.inf), where=den > np.finfo(float).tiny)


def geometry_diagnostics(a, b):
    n = len(a)
    na = len(np.unique(a, axis=0)); nb = len(np.unique(b, axis=0))
    joint = len(np.unique(np.column_stack((a, b)), axis=0))
    rank_a = int(np.linalg.matrix_rank(a - a.mean(0))) if n >= 2 else 0
    rank_b = int(np.linalg.matrix_rank(b - b.mean(0))) if n >= 2 else 0
    return dict(raw=n, unique_a=na, unique_b=nb, unique_joint=joint,
                duplicate_coordinates=na < n or nb < n,
                below_8_unique=min(na, nb, joint) < 8,
                below_15_raw=n < 15, collinear=rank_a < 2 or rank_b < 2)


def synthetic():
    rng = np.random.default_rng(SEED)
    X = rng.uniform([-1.4, -1.1, 4.0], [1.4, 1.1, 9.0], (160, 3))
    K = np.array([[1000., 0., 640.], [0., 1000., 480.], [0., 0., 1.]])
    theta = .12
    R = np.array([[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]])
    t = np.array([.65, .03, .08])
    def project(Y):
        p = Y @ K.T
        return p[:, :2] / p[:, 2, None]
    a0 = project(X); b0 = project(X @ R.T + t)
    tx = np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]])
    inv = np.linalg.inv(K)
    F = inv.T @ tx @ R @ inv
    exact = sampson_px2(F, a0, b0)
    require(exact.max() < 1e-18, 'True-F exact projection residual failed')
    require(np.allclose(exact, sampson_px2(-13*F, a0, b0), atol=1e-18), 'Scale invariance failed')
    a = a0 + rng.normal(0, .25, a0.shape)
    b = b0 + rng.normal(0, .25, b0.shape)
    out = rng.choice(len(a), 40, replace=False)
    truth = np.ones(len(a), bool); truth[out] = False
    b[out] = rng.uniform([0,0], [1280,960], (len(out),2))
    d = sampson_px2(F, a, b)
    require(np.median(d[truth]) < .25 and np.median(d[~truth]) > 100, 'Synthetic residual discrimination failed')
    require(geometry_diagnostics(a[:4], b[:4])['below_8_unique'], 'Insufficient diagnostic failed')
    line = np.column_stack((np.arange(20.), np.arange(20.) * 2))
    require(geometry_diagnostics(line, line)['collinear'], 'Collinearity diagnostic failed')
    require(geometry_diagnostics(np.zeros((20,2)), b[:20])['duplicate_coordinates'], 'Duplicate diagnostic failed')
    report = dict(seed=SEED, points=len(a), injected_outliers=len(out), noise_sigma_px=.25,
                  exact_max_px2=float(exact.max()), true_inlier_median_px2=float(np.median(d[truth])),
                  true_outlier_median_px2=float(np.median(d[~truth])))
    return a, b, truth, report


def api_checks(cv2, a, b, truth):
    checks = {}
    cv2.setNumThreads(1)
    for name in ('FM_RANSAC', 'USAC_MAGSAC'):
        if not hasattr(cv2, name):
            checks[name] = {'status':'UNAVAILABLE'}; continue
        try:
            def fit():
                cv2.setRNGSeed(SEED)
                return cv2.findFundamentalMat(a, b, getattr(cv2,name), 1.5, .999, 10000)
            F, mask = fit()
            require(F is not None and F.shape == (3,3) and np.isfinite(F).all(), 'Invalid F')
            sv = np.linalg.svd(F / np.linalg.norm(F), compute_uv=False)
            require(sv[1] > 1e-12 and sv[2] / sv[1] < 1e-6, 'Numerical rank is not two')
            require(mask is not None and mask.size == len(a) and np.isin(mask,[0,1]).all(), 'Invalid estimator mask')
            d = sampson_px2(F, a, b)
            require(np.isfinite(d).all(), 'Nonfinite synthetic residuals')
            keep = d <= 1.5**2
            tp = int((keep & truth).sum()); fp = int((keep & ~truth).sum())
            recall = tp / int(truth.sum()); precision = tp / max(1,tp+fp)
            require(recall >= .85 and precision >= .90, 'Poor known-truth synthetic fit')
            F2, mask2 = fit()
            require(F2 is not None and mask2 is not None, 'Repeat estimation failed')
            Fn = F / np.linalg.norm(F); Gn = F2 / np.linalg.norm(F2)
            repeat = bool(np.array_equal(mask, mask2) and min(np.linalg.norm(Fn-Gn), np.linalg.norm(Fn+Gn)) < 1e-9)
            checks[name] = dict(status='PASS', native_inliers=int(mask.sum()), common_sampson_inliers=int(keep.sum()),
                                native_common_disagreements=int(np.count_nonzero(mask.ravel().astype(bool)!=keep)),
                                precision=precision, recall=recall, rank_ratio=float(sv[2]/sv[1]), repeat=repeat)
        except Exception as exc:
            checks[name] = dict(status='FAILED', error=str(exc))
    require(any(v['status']=='PASS' for v in checks.values()), f'No estimator passed: {checks}')
    # A minimal homography API smoke check; not a real-pair degeneracy test.
    cv2.setRNGSeed(SEED)
    H, mask = cv2.findHomography(a, a + [12., 7.], cv2.RANSAC, 1.5, maxIters=2000, confidence=.99)
    require(H is not None and H.shape==(3,3) and np.isfinite(H).all() and mask is not None and int(mask.sum())==len(a), 'Homography API smoke test failed')
    return {'fundamental':checks, 'homography':'PASS', 'threshold_px_smoke_only':1.5,
            'confidence':.999, 'max_iterations_cap':10000, 'threads':cv2.getNumThreads()}


def load_features(branch, images):
    base = SIFT if branch=='sift' else SP
    records = index(rows(base/'feature_manifest.csv'), lambda r:r['image_id'])
    require(records.keys()==images.keys(), 'Feature identities mismatch')
    features = {}; files = set()
    for i, r in records.items():
        orig = images[i]
        p = safe(base, r['feature_file']) if branch=='sift' else safe(ROOT,r['feature_path'])
        require(p.is_relative_to((base/'features').resolve()) and p not in files, 'Unexpected feature path')
        files.add(p); pinned(p,r['feature_sha256'])
        require(r['status']=='PASS' and r['preview_id']==orig['preview_id'], 'Feature record mismatch')
        with np.load(p,allow_pickle=False) as z:
            xy=z['xy']; n=int(r['retained']); size=z['image_size_wh']; risk=z['boundary_risk']
            require(xy.shape==(n,2) and np.isfinite(xy).all(), 'Invalid xy: '+i)
            require(np.array_equal(size,[int(orig['width']),int(orig['height'])]), 'Image size mismatch: '+i)
            require(((xy>=0)&(xy<size)).all(), 'Outside working image: '+i)
            require(risk.shape==(n,) and risk.dtype==np.bool_, 'Invalid mask boundary flags')
            features[i]=(xy,risk)
    require(files=={p.resolve() for p in (base/'features').glob('*.npz')}, 'Feature file inventory mismatch')
    require(sum(len(x) for x,_ in features.values())== (371946 if branch=='sift' else 339043), 'Feature total mismatch')
    return features


def audit_branch(run, branch, expected, features):
    manifest=run/branch/'match_manifest.csv'
    rec=index(rows(manifest),key)
    require(rec.keys()==expected.keys(), 'Match pair identities mismatch')
    files=set(); compact={}; diags=[]
    for ix,(pair,r) in enumerate(rec.items(),1):
        label=r['preview_id_a']+'/'+r['preview_id_b']
        try:
            require(all(r[k]==v for k,v in expected[pair].items()), 'Candidate metadata mismatch')
            pid=hashlib.sha256('|'.join(pair).encode()).hexdigest()
            require(r['status']=='PASS' and not r['error'] and r['branch']==branch and r['pair_id']==pid and r['archive']==f'{branch}/{pid}.npz', 'Invalid match record')
            p=safe(run,r['archive']); pinned(p,r['archive_sha256']); files.add(p)
            n=int(r['match_count']); a,b=(features[i] for i in pair)
            require(int(r['features_a'])==len(a[0]) and int(r['features_b'])==len(b[0]),'Feature count mismatch')
            require(math.isfinite(float(r['seconds'])) and float(r['seconds'])>=0, 'Invalid matching runtime')
            with np.load(p,allow_pickle=False) as z:
                m=z['matches']; s=z['scores']; xa=z['xy_a']; xb=z['xy_b']
                require(m.shape==(n,2) and np.issubdtype(m.dtype,np.integer) and s.shape==(n,) and np.isfinite(s).all() and ((s>=0)&(s<=1)).all(),'Invalid match indices/scores')
                require(z['image_id_a'].item()==pair[0] and z['image_id_b'].item()==pair[1],'Embedded image identity mismatch')
                for j,(xy,risk) in enumerate((a,b)):
                    col=m[:,j]
                    require(((col>=0)&(col<len(xy))).all() and len(np.unique(col))==n,'Out-of-range or repeated feature index')
                    require(np.array_equal((xa,xb)[j],xy[col]),'Coordinates differ from original pixel coordinates')
                if branch=='sift':
                    for f in ('distance','second_distance','ratio'):
                        require(z[f].shape==(n,) and np.isfinite(z[f]).all(),'Invalid SIFT auxiliary array: '+f)
                    require((z['second_distance']>0).all() and np.allclose(s,1-z['ratio'],atol=2e-6),'SIFT scores inconsistent')
                else:
                    require(z['matches0'].shape==(len(a[0]),) and z['matches1'].shape==(len(b[0]),),'LightGlue reciprocal array dimensions')
                    require(np.array_equal(z['matches0'][m[:,0]],m[:,1]) and np.array_equal(z['matches1'][m[:,1]],m[:,0]),'LightGlue reciprocity mismatch')
                    require(np.allclose(s,z['matching_scores0'][m[:,0]],atol=2e-6) and np.allclose(s,z['matching_scores1'][m[:,1]],atol=2e-6),'LightGlue confidence mismatch')
                compact[pair]=(m.copy(),s.copy())
                d=geometry_diagnostics(xa,xb)
                d.update(pair_id=pid, image_id_a=pair[0], image_id_b=pair[1], label=label, branch=branch,
                         boundary_risk_matches=int((a[1][m[:,0]]|b[1][m[:,1]]).sum()))
                diags.append(d)
        except Exception as exc:
            raise RuntimeError(f'{run.name}/{branch}/{label}: {exc}') from exc
        if ix%200==0 or ix==len(rec): print(f'{run.name} {branch}: {ix}/{len(rec)}',flush=True)
    require(files=={p.resolve() for p in (run/branch).glob('*.npz')},'Unexpected/missing match archives')
    return compact,diags


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--math-only',action='store_true'); args=parser.parse_args()
    a,b,truth,math_report=synthetic()
    print('Synthetic residual math: PASS',json.dumps(math_report),flush=True)
    if args.math_only: return
    import cv2
    require(sys.version_info[:2]==(3,11), 'Use existing Python 3.11 environment')
    require(cv2.__version__=='4.11.0' and np.__version__=='1.26.4',f'Unexpected OpenCV/NumPy: {cv2.__version__}/{np.__version__}')
    api=api_checks(cv2,a,b,truth)
    print('OpenCV synthetic API:',json.dumps(api),flush=True)
    report={'status':'PENDING','python':sys.version.split()[0],'opencv':cv2.__version__,'numpy':np.__version__, 'synthetic_math':math_report,'api':api,'geometry_verified':False,'mask_review':'PENDING','branches':{},'pins':{}}
    for p,h in PINS.items(): pinned(p,h); report['pins'][p.relative_to(ROOT).as_posix()]=h
    for name,h in SCRIPT_PINS.items():
        p=ROOT/'scripts'/name; raw=p.read_bytes(); normalized=hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()
        require(normalized==h or sha(p)==h,'Level 6 script content differs: '+name)
        report['pins'][p.relative_to(ROOT).as_posix()]=sha(p)
    inp=js(INPUT_AUDIT); audit=js(AUDIT)
    require(inp['status']==audit['status']=='PASS' and audit['geometry_verified'] is False,'Prerequisite audits missing')
    require(audit['full_run']==FULL.relative_to(ROOT).as_posix() and audit['pilot_run']==PILOT.relative_to(ROOT).as_posix(),'Wrong audited run')
    require(audit['matching_script_sha256']==SCRIPT_PINS['run_level6_matching.py'] and audit['script_sha256']==SCRIPT_PINS['verify_level6_checkpoint.py'],'Historical script provenance mismatch')
    require(audit['feature_archives_audited']==192 and audit['full_archives_audited']==1868 and audit['pilot_archives_audited']==24,'Historical audit coverage mismatch')
    for path,h in inp['pinned_hashes'].items(): pinned(safe(ROOT,path),h)
    for p in (INPUT_AUDIT,AUDIT): report['pins'][p.relative_to(ROOT).as_posix()]=sha(p)
    images=index(rows(INPUT),lambda r:r['image_id'])
    require(Counter(r['ring'] for r in images.values())=={'bottom':35,'mid':33,'top':28},'Image rings mismatch')
    require({r['session_id'] for r in images.values()}=={'Buddha-S01'},'Wrong object/session')
    candidates=index(rows(CAND/'candidate_pairs.csv'),key); recovery=index(rows(CAND/'recovery_pairs.csv'),key)
    require(len(candidates)==934 and len(recovery)==3626 and not candidates.keys()&recovery.keys() and candidates.keys()|recovery.keys()==set(itertools.combinations(sorted(images),2)),'Pair partition mismatch')
    pilot={}
    for ring in sorted({r['ring_pair'] for r in candidates.values()}):
        group=sorted((r for r in candidates.values() if r['ring_pair']==ring),key=lambda r:(float(r['combined_similarity']),*key(r)))
        for r in (group[0],group[-1]): pilot[key(r)]=r
    require(len(pilot)==12,'Unexpected historical pilot')
    for run, mode, expected in ((FULL,'full',candidates),(PILOT,'pilot',pilot)):
        require(index(rows(run/'selected_pairs.csv'),key)==expected,'Selected pairs differ')
        params=js(run/'parameters.json'); summary=js(run/'summary.json')
        require(params['mode']==mode and params['input_hashes']==inp['pinned_hashes'] and params['script_sha256']==SCRIPT_PINS['run_level6_matching.py'] and params['weights_sha256']==WEIGHT and params['ratio']==.75 and params['lightglue']['filter_threshold']==.1,'Matching run provenance mismatch')
        require(summary['status']=='PASS' and summary['pairs']==len(expected) and summary['geometry_verified'] is False,'Run summary mismatch')
        for name in ('selected_pairs.csv','parameters.json','summary.json'):
            p=run/name; report['pins'][p.relative_to(ROOT).as_posix()]=sha(p)
    require(js(FULL/'parameters.json')['lightglue']==js(PILOT/'parameters.json')['lightglue'],'Learned settings differ')
    # Validate working images/masks against original manifest (no feature re-extraction).
    for r in images.values():
        pinned(safe(ROOT,r['png_path']),r['sha256']); pinned(safe(ROOT,r['mask_path']),r['mask_sha256'])
    print('Pinned images, masks and candidate/recovery partition: PASS',flush=True)
    diagnostics=[]
    for branch,total in (('sift',34608),('lightglue',717917)):
        features=load_features(branch,images)
        historic=audit['branches'][branch]
        for run,mode in ((FULL,'full'),(PILOT,'pilot')):
            p=run/branch/'match_manifest.csv'; h=historic[mode]['manifest_sha256']; pinned(p,h); report['pins'][p.relative_to(ROOT).as_posix()]=h
        pm,pd=audit_branch(PILOT,branch,pilot,features); fm,fd=audit_branch(FULL,branch,candidates,features)
        require(all(np.array_equal(pm[k][0],fm[k][0]) and np.array_equal(pm[k][1],fm[k][1]) for k in pm),'Pilot/full correspondence or score mismatch')
        counts=[d['raw'] for d in fd]; require(sum(counts)==total,'Unexpected total raw matches')
        zero=[d['label'] for d in fd if d['raw']==0]
        require(zero==([] if branch=='sift' else ['BOTTOM-030/MID-019']),'Unexpected zero-match pairs')
        special=[d for d in fd if d['label']=='BOTTOM-030/MID-019']; require(len(special)==1,'Missing diagnostic pair')
        report['branches'][branch]=dict(archives=len(fd),pilot_archives=len(pd),exact_pilot_full=12,
             raw_matches=sum(counts),min=min(counts),median=float(np.median(counts)),max=max(counts),zero_pairs=zero,
             below_8_unique=sum(d['below_8_unique'] for d in fd),below_15_raw=sum(d['below_15_raw'] for d in fd),
             duplicate_coordinate_pairs=sum(d['duplicate_coordinates'] for d in fd),collinear_or_insufficient_pairs=sum(d['collinear'] for d in fd),diagnostic_pair=special[0])
        diagnostics.extend(fd)
    report.update(status='PASS',images=96,candidate_pairs=934,recovery_pairs=3626,feature_archives=192,script_sha256=sha(Path(__file__)))
    dest=RUNS/('geometry-inputs-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f')); dest.mkdir(exist_ok=False)
    with (dest/'pair_input_diagnostics.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(diagnostics[0])); w.writeheader(); w.writerows(diagnostics)
    (dest/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('\n===== LEVEL 7.1: PASS =====')
    print(json.dumps({k:v for k,v in report.items() if k!='pins'},indent=2,allow_nan=False))
    print('Run:',dest.relative_to(ROOT).as_posix())

if __name__=='__main__':
    try: main()
    except Exception as exc:
        print(f'===== LEVEL 7.1: FAILED =====\n{type(exc).__name__}: {exc}',file=sys.stderr)
        raise SystemExit(1)
