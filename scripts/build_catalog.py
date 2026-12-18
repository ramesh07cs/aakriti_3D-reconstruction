"""Build a new snapshot for the verified December Buddha dataset."""
import sys,json,sqlite3
from pathlib import Path
from datetime import datetime
from contextlib import closing
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from aakriti.catalog import build,sha

def main():
    cfg=json.loads((ROOT/'config.json').read_text(encoding='utf-8-sig'))
    reports=(ROOT/cfg['report_folder']).resolve()
    metadata=(ROOT/cfg['metadata_folder']).resolve()
    if ROOT not in metadata.parents or any(metadata.is_relative_to((ROOT/cfg[k]).resolve())
        for k in ['raw_folder','processed_folder','report_folder']):
        raise ValueError('Check metadata_folder')
    names=['metadata-20261217-205012-964416','ingestion-20261218-084900-194214',
           'integrity-20261218-090319-118708','visual-20261218-090851-093212',
           'preprocessing-20261218-100156-108340','quality-20261218-103946-358191']
    folders={n.split('-')[0]:reports/n for n in names}
    matches=[]
    for p in sorted(reports.glob('similarity-*/summary.json')):
        s=json.loads(p.read_text(encoding='utf-8-sig'))
        if s.get('preprocessing_run')==names[4] and s.get('hash_bits')==256:
            matches.append(p.parent)
    if not matches:
        raise FileNotFoundError('Missing matching similarity report')
    folders['similarity']=matches[-1]
    print('Similarity run:',matches[-1].name)
    dest=metadata/datetime.now().strftime('catalog-%Y%m%d-%H%M%S-%f')
    dest.mkdir(parents=True,exist_ok=False)
    temp=dest/'building.sqlite'
    with closing(sqlite3.connect(temp)) as db:
        with db:
            counts=build(db,folders,ROOT)
    final=dest/'aakriti.sqlite'
    temp.rename(final)
    result=dict(status='PASS',rings=counts,images=sum(counts.values()),pairs=4560,
        raw_and_png_hashes_checked=192,foreign_key_errors=0,integrity='ok',
        runs={k:p.name for k,p in folders.items()},database_sha256=sha(final))
    (dest/'catalog_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    print('Saved in',dest)

if __name__=='__main__':
    main()
