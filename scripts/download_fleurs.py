#!/usr/bin/env python3
"""Download the full FLEURS validation split for en_us/ru_ru/uk_ua as local benchmark input.

FLEURS is CC-BY-SA-4.0. This script does not vendor audio into the repository; it writes
an external cache directory plus a manifest for benchmark_file.py. Audio is speech-only
public benchmark data, not music/private recordings.
"""
import argparse, concurrent.futures, hashlib, json, subprocess, urllib.request
from pathlib import Path

CONFIGS={"en":"en_us","ru":"ru_ru","uk":"uk_ua"}
API="https://datasets-server.huggingface.co/rows?dataset=google%2Ffleurs&config={cfg}&split=validation&offset={off}&length=100"

def get_rows(cfg):
    rows=[]; off=0; total=None
    while total is None or off<total:
        with urllib.request.urlopen(API.format(cfg=cfg,off=off),timeout=60) as r:
            x=json.load(r)
        total=x["num_rows_total"]
        batch=[z["row"] for z in x["rows"]]
        if not batch: break
        rows.extend(batch); off+=len(batch)
    return rows

def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def one(job):
    lang,cfg,ix,row,out=job
    fid=f"{lang}-{ix:04d}-{row['id']}"
    wav=out/(fid+'.wav')
    if not wav.exists():
        data=urllib.request.urlopen(row['audio'][0]['src'],timeout=90).read()
        tmp=out/(fid+'.tmp.wav')
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i','pipe:0','-ac','1','-ar','16000','-sample_fmt','s16',str(tmp)],input=data,check=True)
        tmp.replace(wav)
    return {
        'id':fid,'path':str(wav),'ref':row['raw_transcription'],'lang':lang,
        'bucket':'fleurs_validation','variant':'natural','split':'heldout',
        'duration':row.get('num_samples',0)/16000.0,'source':'google/fleurs validation',
        'license':'CC-BY-SA-4.0','gender':row.get('gender'), 'sha256':sha256(wav),
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='/tmp/tiny-fleurs-validation')
    ap.add_argument('--jobs',type=int,default=8)
    ap.add_argument('--limit-per-config',type=int,default=0)
    a=ap.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for lang,cfg in CONFIGS.items():
        rows=get_rows(cfg)
        if a.limit_per_config: rows=rows[:a.limit_per_config]
        jobs.extend((lang,cfg,ix,row,out) for ix,row in enumerate(rows))
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as ex:
        rows=list(ex.map(one,jobs))
    manifest=out/'manifest.jsonl'
    with open(manifest,'w',encoding='utf8') as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    meta={'dataset':'google/fleurs','split':'validation','configs':CONFIGS,'rows':len(rows),'license':'CC-BY-SA-4.0','attribution':'Google FLEURS dataset; see https://huggingface.co/datasets/google/fleurs','note':'downloaded local benchmark cache; not vendored into Tiny'}
    (out/'DATASET.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'rows':len(rows),'manifest':str(manifest)},indent=2))
if __name__=='__main__': main()
