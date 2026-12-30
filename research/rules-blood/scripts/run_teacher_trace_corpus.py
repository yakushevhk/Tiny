#!/usr/bin/env python3
"""Run the isolated instrumented TinyASR teacher over licensed MSC Russian recordings.

Research-only offline tracing. This does not modify or invoke the production bridge and is
never part of the Pure Blood runtime.
"""
import argparse,hashlib,importlib.util,json,os,re,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
BIN=ROOT/'research/tinyasr-instrumented/target/release/trace_teacher'
MODEL=ROOT/'models/en-ru-uk.tzf'

_TOK_SPEC=importlib.util.spec_from_file_location('tokenizer_validation',ROOT/'research/rules-blood/scripts/validate_tokenizer_roundtrip.py')
_TOK=importlib.util.module_from_spec(_TOK_SPEC);_TOK_SPEC.loader.exec_module(_TOK)
_INV,_PIECES=_TOK.load()
_ALLOWED=_TOK.russian_allowed(_PIECES,_INV['settings'])

def forced_ids_for_text(text):
    words=text.lower().split()
    if not words:return []
    variants=[]
    first=words[0][:1].upper()+words[0][1:]
    variants.append(' '.join([first]+words[1:]))
    variants.append(' '.join(words))
    for v in variants:
        ids=_TOK.encode_phrase(_PIECES,_ALLOWED,v)
        if ids:return ids
    return []

MODEL_SHA='78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69'

def slug(x):return re.sub(r'[^A-Za-z0-9_.-]+','_',x)

def choose(rows,per_label,split):
    rows=[x for x in rows if split=='all' or x['split']==split]
    groups={}
    for x in rows:groups.setdefault(x['label'],{}).setdefault(x['session_proxy'],[]).append(x)
    out=[]
    for label in sorted(groups):
        sessions=sorted(groups[label])
        for files in groups[label].values():files.sort(key=lambda x:x['id'])
        picked=[]
        # Round-robin sessions so small limits do not collapse to one recording session proxy.
        for j in range(max(len(groups[label][s]) for s in sessions)):
            for s in sessions:
                if j<len(groups[label][s]) and len(picked)<per_label:picked.append(groups[label][s][j])
            if len(picked)>=per_label:break
        out.extend(picked[:per_label])
    return sorted(out,key=lambda x:x['id'])

def file_hashes(prefix):
    out={}
    for p in sorted(Path(prefix).parent.glob(Path(prefix).name+'-*')):
        if p.suffix=='.f32bin':out[p.name]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',default=str(ROOT/'research/rules-blood/data/msc-ru-manifest.jsonl'))
    ap.add_argument('--out',default='/tmp/tiny-teacher-traces')
    ap.add_argument('--beam',type=int,default=1)
    ap.add_argument('--split',default='train')
    ap.add_argument('--per-label',type=int,default=2)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--keep-stacks',action='store_true')
    ap.add_argument('--force',action='store_true')
    args=ap.parse_args()
    rows=[json.loads(x) for x in open(args.manifest)]
    chosen=choose(rows,args.per_label,args.split)
    if args.limit:chosen=chosen[:args.limit]
    outroot=Path(args.out)/f'beam{args.beam}'/args.split
    outroot.mkdir(parents=True,exist_ok=True)
    index_path=outroot/'index.jsonl'
    done=set()
    if index_path.exists():done={json.loads(x)['id'] for x in open(index_path)}
    n=0;fail=0
    with open(index_path,'a') as index:
        for x in chosen:
            if x['id'] in done:continue
            name=slug(x['id'])
            prefix=outroot/name
            t0=time.time()
            force_ids=forced_ids_for_text(x['text']) if args.force else []
            cmd=[str(BIN),'--model',str(MODEL),'--wav',x['path'],'--out',str(prefix),'--id',x['id'],'--ref',x['text'],'--beam',str(args.beam),'--lang','ru']
            if force_ids:cmd += ['--force-ids',','.join(map(str,force_ids))]
            cp=subprocess.run(cmd,capture_output=True,text=True)
            wall=time.time()-t0
            if cp.returncode:
                fail+=1;print('FAIL',x['id'],cp.stderr[:300]);continue
            final=json.loads(open(str(prefix)+'.final.json').read())
            events=[]
            with open(str(prefix)+'.events.jsonl') as f:events=[json.loads(line) for line in f]
            hashes=file_hashes(str(prefix))
            if not args.keep_stacks:
                for p in sorted(Path(outroot).glob(name+'-encoder_stack*.f32bin'))+sorted(Path(outroot).glob(name+'-encoder_pre_downsample_full.f32bin')):
                    p.unlink()
            row={
                'id':x['id'],'label':x['label'],'text':x['text'],'split':x['split'],'session':x['session_proxy'],'path':x['path'],'audio_sha256':x['sha256'],
                'beam':args.beam,'force_ids':force_ids,'forced_score':final.get('forced_score'),'forced_count':final.get('forced_count'),'forced_events':final.get('forced_events'),'prefix':str(prefix),'wall_seconds':wall,'encoder_frames':final['encoder_frames'],'token_count':final['token_count'],'tokens':final['tokens'],
                'joiner_steps':sum(1 for e in events if e['type']=='joiner_step'),'beam_candidates':sum(1 for e in events if e['type']=='beam_candidate'),
                'matrix_files':hashes,'model_sha256':MODEL_SHA,'instrumented_source':'research/tinyasr-instrumented','production_path_changed':False,
            }
            index.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n');index.flush()
            n+=1
            if n%20==0:print('traced',n,'of',len(chosen))
    summary={'out':str(outroot),'index':str(index_path),'rows_requested':len(chosen),'rows_new':n,'failures':fail,'beam':args.beam,'split':args.split,'per_label':args.per_label,'keep_stacks':args.keep_stacks}
    (outroot/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,sort_keys=True))
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
