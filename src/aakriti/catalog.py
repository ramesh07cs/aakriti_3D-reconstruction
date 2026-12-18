"""Level 1 single-session snapshot. All inputs are read-only."""
import csv, hashlib, json, sqlite3
from pathlib import Path

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE objects(object_id TEXT PRIMARY KEY,name TEXT NOT NULL);
CREATE TABLE sessions(session_id TEXT PRIMARY KEY,object_id TEXT REFERENCES objects, basis TEXT);
CREATE TABLE runs(stage TEXT PRIMARY KEY,run_id TEXT,summary_json TEXT);
CREATE TABLE sources(report TEXT PRIMARY KEY,sha256 TEXT NOT NULL);
CREATE TABLE images(image_id TEXT PRIMARY KEY,session_id TEXT REFERENCES sessions,
 preview_id TEXT UNIQUE,ring TEXT,source_path TEXT UNIQUE,raw_path TEXT UNIQUE,
 raw_sha256 TEXT,width INTEGER,height INTEGER,orientation INTEGER,camera_model TEXT,
 focal_mm REAL,captured_at TEXT,metadata_json TEXT,integrity_json TEXT);
CREATE TABLE processed(image_id TEXT PRIMARY KEY REFERENCES images,path TEXT UNIQUE,
 sha256 TEXT,width INTEGER,height INTEGER,scale_x REAL,scale_y REAL,transform_json TEXT,dhash TEXT);
CREATE TABLE quality(image_id TEXT PRIMARY KEY REFERENCES processed,sharpness REAL,
 brightness REAL,contrast REAL,saturation_pct REAL,metrics_json TEXT);
CREATE TABLE pairs(image_a TEXT REFERENCES processed,image_b TEXT REFERENCES processed,
 hamming INTEGER CHECK(hamming BETWEEN 0 AND 256),PRIMARY KEY(image_a,image_b),CHECK(image_a<image_b));
CREATE VIEW working_images AS SELECT i.image_id,i.preview_id,i.ring,i.raw_path,
 p.path AS png_path,p.width,p.height,q.sharpness,q.brightness,q.contrast,q.saturation_pct
 FROM images i JOIN processed p USING(image_id) JOIN quality q USING(image_id);
"""

def check(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def index(rows,key):
    data = {r[key]:r for r in rows}
    check(len(data)==len(rows)==96, "Expected 96 unique rows for "+key)
    return data

def build(db, folders, root=None):
    db.executescript(SCHEMA)
    def file(stage,name):
        path=folders[stage]/name
        db.execute("INSERT INTO sources VALUES (?,?)",(path.parent.name+"/"+name,sha(path)))
        return path
    def rows(stage,name):
        with file(stage,name).open(encoding="utf-8-sig",newline="") as f:
            return list(csv.DictReader(f))
    summaries={}
    for stage,folder in folders.items():
        name="summary.json" if stage=="similarity" else stage+"_summary.json"
        data=json.loads(file(stage,name).read_text(encoding="utf-8-sig"))
        check(data.get("run_id",folder.name)==folder.name,stage+" ID mismatch")
        summaries[stage]=data
        # Keep machine-specific paths out of the portable snapshot.
        db.execute("INSERT INTO runs VALUES (?,?,?)",(stage,folder.name,json.dumps(
            {k:v for k,v in data.items() if k not in ("source_directory","destination_directory")})))
    for stage,key,parent in [('integrity','ingestion_run_id','ingestion'),('visual','integrity_run_id','integrity'),
                             ('preprocessing','integrity_run_id','integrity'),('quality','preprocessing_run','preprocessing'),
                             ('similarity','preprocessing_run','preprocessing')]:
        check(summaries[stage][key]==folders[parent].name, stage+" provenance mismatch")
    for stage,key,parent,name in [('integrity','manifest_sha256','ingestion','ingestion_manifest.csv'),
        ('preprocessing','integrity_csv_sha256','integrity','image_integrity.csv'),
        ('quality','manifest_sha256','preprocessing','preprocessing_manifest.csv'),
        ('similarity','manifest_sha256','preprocessing','preprocessing_manifest.csv')]:
        check(summaries[stage][key]==sha(folders[parent]/name),stage+" input digest mismatch")
    check(summaries['similarity']['hash_bits']==256,'Expected 256-bit hashes')
    meta=index(rows('metadata','image_metadata.csv'),'relative_path')
    ing=index(rows('ingestion','ingestion_manifest.csv'),'destination_relative_path')
    integrity=index(rows('integrity','image_integrity.csv'),'relative_path')
    previews=index(rows('visual','preview_index.csv'),'relative_path')
    png=index(rows('preprocessing','preprocessing_manifest.csv'),'source_relative_path')
    transforms=index([json.loads(line) for line in file('preprocessing','transformations.jsonl').read_text(encoding='utf-8-sig').splitlines()],'source_relative_path')
    quality=index(rows('quality','image_quality.csv'),'output_relative_path')
    hashes=index(rows('similarity','hashes.csv'),'path')
    session='Buddha-S01'
    db.execute("INSERT INTO objects VALUES ('Buddha','Buddha statue')")
    db.execute("INSERT INTO sessions VALUES (?,?,?)",(session,'Buddha','Provisional grouping from capture account. Exact capture times unknown.'))
    refs={}
    for raw,a in sorted(ing.items()):
        src=a['source_relative_path']
        m,i,v,p,t=meta[src],integrity[raw],previews[raw],png[raw],transforms[raw]
        out=p['output_relative_path']
        q,h=quality[out],hashes[out]
        rh,ph=a['source_sha256'],p['output_sha256']
        check(a['object']=='Buddha' and a['ring']==v['ring']==q['ring']==h['ring']==p['ring']==i['ring'],raw)
        check(a['verified']==i['integrity_pass']==p['pixel_verification']=='True' and t['pixel_verification'],raw)
        check(rh==a['destination_sha256']==i['actual_sha256']==p['source_sha256']==t['source_sha256']==v['sha256'],raw)
        check(out==t['output_relative_path'] and ph==q['output_sha256']==h['sha256']==t['output_sha256'],out)
        check(v['preview_id']==h['preview_id'] and q['source_relative_path']==raw,raw)
        for dim in ['width','height']:
            check(m[dim]==i[dim]==p['original_'+dim] and p['processed_'+dim]==q[dim]==str(t['processed_'+dim]),raw)
        if root is not None:
            for path,digest in [(raw,rh),(out,ph)]:
                local=(root/path).resolve()
                check(root in local.parents and sha(local)==digest,"Local file changed: "+path)
        uid='IMG-'+hashlib.sha256(json.dumps([session,src,rh]).encode()).hexdigest()
        refs[v['preview_id']]=(uid,int(h['dhash_hex'],16))
        db.execute("INSERT INTO images VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (uid,session,v['preview_id'],a['ring'],src,raw,rh,m['width'],m['height'],m['orientation'] or None,
             m['camera_model'] or None,m['focal_length_mm'] or None,m['capture_time'] or None,json.dumps(m),json.dumps(i)))
        db.execute("INSERT INTO processed VALUES (?,?,?,?,?,?,?,?,?)",
            (uid,out,ph,q['width'],q['height'],p['scale_x'],p['scale_y'],json.dumps(t),h['dhash_hex']))
        db.execute("INSERT INTO quality VALUES (?,?,?,?,?,?)",
            (uid,q['laplacian_variance'],q['mean_intensity'],q['rms_contrast'],q['any_channel_saturation_percent'],json.dumps(q)))
    for row in rows('similarity','all_pairs.csv'):
        a,x=refs[row['left']]
        b,y=refs[row['right']]
        d=int(row['hamming_bits'])
        check((x^y).bit_count()==d,"Hamming mismatch")
        db.execute("INSERT INTO pairs VALUES (?,?,?)",(*sorted((a,b)),d))
    counts=dict(db.execute("SELECT ring,count(*) FROM working_images GROUP BY ring"))
    check(counts=={'bottom':35,'mid':33,'top':28},'Ring mismatch')
    check(db.execute("SELECT count(*) FROM pairs").fetchone()[0]==4560,"Missing pairs")
    check(not db.execute("PRAGMA foreign_key_check").fetchall(),"Broken links")
    check(db.execute("PRAGMA integrity_check").fetchall()==[('ok',)],"Database integrity error")
    return counts
