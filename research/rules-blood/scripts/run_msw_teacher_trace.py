#!/usr/bin/env python3
"""Run forced-alignment instrumented TinyASR traces for selected MSW Russian train clips.

Offline teacher supervision only. The resulting traces are never required by the Pure Blood runtime.
"""
import argparse,importlib.util,json,subprocess,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
BIN=ROOT/'research/tinyasr-instrumented/target/release/trace_teacher'
MODEL=ROOT/'models/en-ru-uk.tzf'
MODEL_SHA='78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69'
spec=importlib.util.spec_from_file_location('tok',ROOT/'research/rules-blood/scripts/validate_tokenizer_roundtrip.py');tok=importlib.util.module_from_spec(spec);spec.loader.exec_module(tok)
INV,PIECES=tok.load();ALLOWED=tok.russian_allowed(PIECES,INV['settings'])

def forced_ids(text):
    for v in [text[:1].upper()+text[1:],text]:
        ids=tok.encode_phrase(PIECES,ALLOWED,v)
        if ids:return ids
    return []

def choose(rows,per_label,split='train'):
    out=[]
    for lab in sorted(set(x['label'] for x in rows)):
        rr=[x for x in rows if x['split']==split and x['label']==lab]
        rr=sorted(rr,key=lambda x:x['speaker_id'])
        out.extend(rr if per_label==0 else rr[:per_label])
    return out

def one(job):
    x,outroot,beam,keep=job
    prefix=outroot/x['id'];final_path=Path(str(prefix)+'.final.json')
    ids=forced_ids(x['text'])
    if not final_path.exists():
        cmd=[str(BIN),'--model',str(MODEL),'--wav',x['path'],'--out',str(prefix),'--id',x['id'],'--ref',x['text'],'--beam',str(beam),'--lang','ru','--force-ids',','.join(map(str,ids))]
        cp=subprocess.run(cmd,capture_output=True,text=True)
        if cp.returncode:return {'id':x['id'],'error':cp.stderr[-500:],'returncode':cp.returncode}
    final=json.loads(open(final_path).read())
    if not keep:
        for p in Path(outroot).glob(x['id']+'-*.f32bin'):p.unlink()
    ev=[z for z in final.get('forced_events',[]) if not z.get('blank')]
    return {'id':x['id'],'label':x['label'],'split':x['split'],'speaker_id':x['speaker_id'],'forced_score':final.get('forced_score'),'forced_count':final.get('forced_count'),'nonblank_forced_events':len(ev),'token_count':final.get('token_count'),'encoder_frames':final.get('encoder_frames'),'ids':ids,'prefix':str(prefix)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',default=str(ROOT/'research/rules-blood/data/msw-ru-100-manifest.jsonl'));ap.add_argument('--out',default='/tmp/msw-teacher-traces');ap.add_argument('--beam',type=int,default=1);ap.add_argument('--per-label',type=int,default=8);ap.add_argument('--split',default='train',choices=['train','validation','heldout']);ap.add_argument('--jobs',type=int,default=8);ap.add_argument('--keep-matrices',action='store_true');a=ap.parse_args()
    rows=[json.loads(x) for x in open(a.manifest)];chosen=choose(rows,a.per_label,a.split)
    outroot=Path(a.out)/f'beam{a.beam}'/f'{a.split}{a.per_label}';outroot.mkdir(parents=True,exist_ok=True)
    t=time.time();outs=[]
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs=[ex.submit(one,(x,outroot,a.beam,a.keep_matrices)) for x in chosen]
        for i,f in enumerate(as_completed(futs),1):
            outs.append(f.result())
            if i%100==0:print(json.dumps({'done':i,'of':len(futs),'seconds':time.time()-t}),flush=True)
    errs=[x for x in outs if 'error' in x];good=[x for x in outs if 'error' not in x]
    idx=outroot/'index.jsonl'
    with open(idx,'w') as f:
        for x in sorted(good,key=lambda x:x['id']):f.write(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n')
    summary={'out':str(outroot),'rows_requested':len(chosen),'rows':len(good),'errors':len(errs),'per_label':a.per_label,'beam':a.beam,'wall_seconds':time.time()-t,'model_sha256':MODEL_SHA,'production_path_changed':False,'index':str(idx)}
    (outroot/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
