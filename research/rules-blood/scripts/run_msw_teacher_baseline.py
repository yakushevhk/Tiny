#!/usr/bin/env python3
"""Measure offline teacher TinyASR exact-word ceiling on MSW Russian clips.

Research-only controlled comparison. The teacher is never part of the Pure Blood runtime.
"""
import argparse,hashlib,json,re,subprocess,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
BIN=ROOT/'research/tinyasr-instrumented/target/release/trace_teacher'
MODEL=ROOT/'models/en-ru-uk.tzf'
MODEL_SHA='78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69'

def norm(s):
    s=s.lower().replace('ё','е')
    s=re.sub(r'[^0-9a-zа-я]+',' ',s,flags=re.I)
    return re.sub(r'\s+',' ',s).strip()

def one(job):
    x,outroot,beam,keep=job
    prefix=outroot/x['id'];final_path=Path(str(prefix)+'.final.json')
    if not final_path.exists():
        cmd=[str(BIN),'--model',str(MODEL),'--wav',x['path'],'--out',str(prefix),'--id',x['id'],'--ref',x['text'],'--beam',str(beam),'--lang','ru']
        cp=subprocess.run(cmd,capture_output=True,text=True)
        if cp.returncode:return {'id':x['id'],'error':cp.stderr[-500:],'returncode':cp.returncode}
    final=json.loads(open(final_path).read())
    if not keep:
        for p in Path(outroot).glob(x['id']+'-*.f32bin'):p.unlink()
    hyp=''.join(z.get('piece','') for z in final.get('tokens',[])).replace('▁',' ')
    return {'id':x['id'],'split':x['split'],'true':x['label'],'speaker_id':x['speaker_id'],'teacher_raw':hyp,'teacher_norm':norm(hyp),'correct':norm(hyp)==norm(x['label']),'tokens':final.get('tokens',[]),'encoder_frames':final.get('encoder_frames'),'prefix':str(prefix)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',default=str(ROOT/'research/rules-blood/data/msw-ru-100-manifest.jsonl'));ap.add_argument('--split',default='validation');ap.add_argument('--out',default='/tmp/msw-teacher-baseline');ap.add_argument('--beam',type=int,default=4);ap.add_argument('--jobs',type=int,default=8);ap.add_argument('--keep-matrices',action='store_true');ap.add_argument('--result',default=str(ROOT/'research/rules-blood/results/msw100-teacher-baseline.json'));a=ap.parse_args()
    rows=[json.loads(x) for x in open(a.manifest)];rows=[x for x in rows if a.split=='all' or x['split']==a.split]
    outroot=Path(a.out)/f'beam{a.beam}'/a.split;outroot.mkdir(parents=True,exist_ok=True)
    t=time.time();outs=[]
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs=[ex.submit(one,(x,outroot,a.beam,a.keep_matrices)) for x in rows]
        for i,f in enumerate(as_completed(futs),1):
            outs.append(f.result())
            if i%100==0:print(json.dumps({'done':i,'of':len(rows),'seconds':time.time()-t}),flush=True)
    errs=[x for x in outs if 'error' in x];good=[x for x in outs if 'error' not in x]
    by={}
    for x in good:
        z=by.setdefault(x['true'],[0,0]);z[0]+=x['correct'];z[1]+=1
    summary={'split':a.split,'rows':len(rows),'errors':len(errs),'correct':sum(x['correct'] for x in good),'exact_word_accuracy':sum(x['correct'] for x in good)/max(1,len(good)),'beam':a.beam,'wall_seconds':time.time()-t,'model_sha256':MODEL_SHA,'note':'Teacher is the instrumented original TinyASR offline research copy; it is not available to the Pure Blood runtime. Exact match after lowercase/punctuation normalization.'}
    Path(a.result).write_text(json.dumps({'summary':summary,'rows':sorted(outs,key=lambda x:x['id']),'per_word':{k:{'correct':v[0],'rows':v[1],'accuracy':v[0]/v[1]} for k,v in sorted(by.items())},'errors':errs},ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
