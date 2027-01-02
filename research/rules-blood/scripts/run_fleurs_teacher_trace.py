#!/usr/bin/env python3
"""Offline teacher forced-alignment traces for licensed FLEURS Russian exact-speaker rows.

Research-only supervision generation. The instrumented teacher/model is never used by the
Pure Blood runtime. Text normalization/token IDs and provenance are recorded explicitly.
"""
import argparse,hashlib,importlib.util,json,re,subprocess,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
BIN=ROOT/'research/tinyasr-instrumented/target/release/trace_teacher'
MODEL=ROOT/'models/en-ru-uk.tzf'
MODEL_SHA='78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69'
spec=importlib.util.spec_from_file_location('tokenizer_validation',ROOT/'research/rules-blood/scripts/validate_tokenizer_roundtrip.py')
TOK=importlib.util.module_from_spec(spec);spec.loader.exec_module(TOK)
INV,PIECES=TOK.load();ALLOWED=TOK.russian_allowed(PIECES,INV['settings'])

def normalize_ref(text):
    text=re.sub(r'[^а-яёa-z0-9\s]',' ',text.lower())
    return ' '.join(text.split())

def forced_ids(text):
    words=text.split()
    if not words:return [],''
    for candidate in (' '.join([words[0][:1].upper()+words[0][1:]]+words[1:]),text):
        ids=TOK.encode_phrase(PIECES,ALLOWED,candidate)
        if ids:return ids,candidate
    return [],''

def one(job):
    x,outroot,beam,keep_matrices=job
    ids,teacher_text=forced_ids(x['normalized_text'])
    if not ids:return {'id':x['id'],'error':'tokenizer coverage failure'}
    prefix=outroot/x['id']
    final_path=Path(str(prefix)+'.final.json')
    cmd=[str(BIN),'--model',str(MODEL),'--wav',x['path'],'--out',str(prefix),'--id',x['id'],'--ref',x['normalized_text'],'--beam',str(beam),'--lang','ru','--force-ids',','.join(map(str,ids))]
    if final_path.exists():
        cp=None;wall=0.0
    else:
        t=time.time();cp=subprocess.run(cmd,capture_output=True,text=True);wall=time.time()-t
    if cp is not None and cp.returncode:return {'id':x['id'],'error':cp.stderr[-500:],'returncode':cp.returncode}
    final=json.loads(open(str(prefix)+'.final.json').read())
    if not keep_matrices:
        for p in Path(outroot).glob(x['id']+'-*.f32bin'):p.unlink()
    return {'id':x['id'],'speaker_id':x['speaker_id'],'split':x['split'],'path':x['path'],'audio_sha256':x['sha256'],'ref':x['ref'],'normalized_text':x['normalized_text'],'teacher_text':teacher_text,'force_ids':ids,'duration':x['duration'],'license':x['license'],'license_evidence':x['license_evidence'],'beam':beam,'prefix':str(prefix),'wall_seconds':wall,'encoder_frames':final['encoder_frames'],'token_count':final['token_count'],'tokens':final['tokens'],'forced_score':final.get('forced_score'),'forced_count':final.get('forced_count'),'forced_events':final.get('forced_events'),'model_sha256':MODEL_SHA,'instrumented_source':'research/tinyasr-instrumented','normalization':'lowercase, punctuation/symbols replaced by spaces, whitespace collapsed; exact teacher-cased variant recorded in teacher_text'}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',default=str(ROOT/'research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'));ap.add_argument('--out',default='/tmp/tiny-fleurs-teacher-traces');ap.add_argument('--split',default='train');ap.add_argument('--limit',type=int,default=50);ap.add_argument('--max-duration',type=float,default=8.0);ap.add_argument('--beam',type=int,default=1);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--keep-matrices',action='store_true');a=ap.parse_args()
    rows=[json.loads(x) for x in open(a.manifest)]
    rows=[x for x in rows if x['split']==a.split and x['duration']<=a.max_duration]
    rows.sort(key=lambda x:(x['duration'],x['id']))
    if a.limit:rows=rows[:a.limit]
    for x in rows:x['normalized_text']=normalize_ref(x['ref'])
    outroot=Path(a.out)/f'beam{a.beam}'/a.split;outroot.mkdir(parents=True,exist_ok=True)
    jobs=[(x,outroot,a.beam,a.keep_matrices) for x in rows]
    results=[]
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs=[ex.submit(one,j) for j in jobs]
        for i,f in enumerate(as_completed(futs),1):
            r=f.result();results.append(r)
            if i%5==0:print('done',i,'/',len(jobs),flush=True)
    results.sort(key=lambda x:x['id'])
    with open(outroot/'index.jsonl','w') as f:
        for r in results:f.write(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n')
    summary={'rows_requested':len(jobs),'rows_ok':sum('error' not in x for x in results),'rows_failed':sum('error' in x for x in results),'split':a.split,'max_duration':a.max_duration,'limit':a.limit,'workers':a.workers,'beam':a.beam,'out':str(outroot),'index':str(outroot/'index.jsonl'),'model_sha256':MODEL_SHA,'production_path_changed':False,'note':'offline teacher supervision only; final Pure Blood runtime cannot use teacher/model files'}
    (outroot/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,sort_keys=True))
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
