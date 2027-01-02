#!/usr/bin/env python3
"""Run rule-only Blood runtime on silence, deterministic noise, and licensed OOV speech."""
import argparse,hashlib,json,math,struct,subprocess,wave
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'research/rules-blood/results'
TMP=Path('/tmp/tiny-rules-negative')
TMP.mkdir(exist_ok=True)

def write_wav(path,x,sr=16000):
    q=np.clip(np.round(x*32767),-32768,32767).astype('<i2')
    with wave.open(str(path),'wb') as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(sr);w.writeframes(q.tobytes())

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--binary',default='/tmp/tiny-rules');ap.add_argument('--rules',default=str(ROOT/'research/rules-blood/artifacts/rules-c-dtw.json'));ap.add_argument('--streaming',action='store_true');ap.add_argument('--chunk-ms',type=int,default=20);ap.add_argument('--silence-ms',type=int,default=100);a=ap.parse_args()
    rows=[]
    for seconds in [0.5,1.0,3.0,5.0]:
        p=TMP/f'silence-{seconds}s.wav';write_wav(p,np.zeros(int(16000*seconds)))
        rows.append({'id':p.stem,'kind':'silence','path':str(p),'split':'negative','label':'<non-speech>','source_sha256':sha(p),'license':'generated deterministic control'})
    rng=np.random.default_rng(20261230)
    for seed in [1,2]:
        for amp in [0.0005,0.001,0.003,0.01,0.03,0.1]:
            for seconds in [0.5,1.0,3.0]:
                nr=np.random.default_rng(20261230+seed)
                x=nr.standard_normal(int(16000*seconds))*amp
                p=TMP/f'white-{amp}-{seconds}s-{seed}.wav';write_wav(p,x)
                rows.append({'id':p.stem,'kind':'white-noise','path':str(p),'split':'negative','label':'<non-speech>','source_sha256':sha(p),'license':'generated deterministic control'})
    # Constant-tone non-speech controls: exercise VAD/feature path without counting tones as Russian recognition.
    for freq in [110.0,220.0,330.0,440.0,660.0,880.0,1000.0,1500.0,2500.0,4000.0]:
        t=np.arange(16000)/16000;x=.08*np.sin(2*np.pi*freq*t)
        p=TMP/f'tone-{freq}.wav';write_wav(p,x)
        rows.append({'id':p.stem,'kind':'tone','path':str(p),'split':'negative','label':'<non-speech>','source_sha256':sha(p),'license':'generated deterministic control'})
    fleurs=sorted(Path('/tmp/tiny-fleurs-validation').glob('ru-*.wav'))[:50]
    for p in fleurs:
        rows.append({'id':'fleurs-'+p.stem,'kind':'oov-continuous-russian','path':str(p),'split':'negative','label':'<out-of-vocabulary>','source_sha256':sha(p),'license':'FLEURS validation local cache; dataset card observed CC-BY-4.0; not vendored'})
    mp=TMP/'negative-manifest.jsonl'
    with open(mp,'w') as f:
        for x in rows:f.write(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n')
    raw=TMP/'negative-output.jsonl'
    streaming=bool(getattr(a,'streaming',False))
    if streaming:
        cmd=[a.binary,'batch-stream',a.rules,str(mp),'negative',str(a.chunk_ms),str(a.silence_ms)]
    else:
        cmd=[a.binary,'batch',a.rules,str(mp),'negative']
    cp=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    raw.write_text(cp.stdout)
    lines=[json.loads(x) for x in cp.stdout.splitlines() if x.strip()]
    if not streaming:
        outs=lines
        for x,o in zip(rows,outs):o.update({'kind':x['kind'],'source_sha256':x['source_sha256'],'license':x['license'],'expected':x['label']})
        by={}
        for o in outs:
            k=o['kind'];by.setdefault(k,{'rows':0,'accepted':0,'rejected_or_empty':0,'false_accept':0,'empty':0})
            z=by[k];z['rows']+=1;z['accepted']+=bool(o.get('accepted'));z['rejected_or_empty']+=bool(o.get('rejected') or o.get('pred')=='unknown');z['false_accept']+=bool(o.get('accepted'));z['empty']+=not bool(o.get('accepted'))
        summary={'command':' '.join(cmd),'returncode':cp.returncode,'rows':len(outs),'by_kind':by,'note':'accepted in-vocabulary output on non-speech/OOV input is counted as false accept. Tones are controls only, never Russian speech evidence.'}
        payload={'summary':summary,'rows':outs}
        outname='rules-negative-controls.json'
    else:
        meta={x['id']:x for x in rows};grouped={x['id']:[] for x in rows}
        for x in lines:
            m=meta[x['id']];x.update({'kind':m['kind'],'source_sha256':m['source_sha256'],'license':m['license'],'expected':m['label']})
            grouped.setdefault(x['id'],[]).append(x)
        by={};outs=[]
        for id,evrows in sorted(grouped.items()):
            kind=meta[id]['kind'];z=by.setdefault(kind,{'rows':0,'accepted_final_rows':0,'accepted_stable_rows':0,'accepted_any_rows':0,'accepted_final_events':0,'accepted_stable_events':0,'accepted_partial_events':0})
            finals=[x for x in evrows if x['event']['type']=='final' and x['event'].get('accepted')]
            stables=[x for x in evrows if x['event']['type']=='stable' and x['event'].get('accepted')]
            partials=[x for x in evrows if x['event']['type']=='partial' and x['event'].get('accepted')]
            z['rows']+=1;z['accepted_final_rows']+=bool(finals);z['accepted_stable_rows']+=bool(stables);z['accepted_any_rows']+=bool(finals or stables or partials)
            z['accepted_final_events']+=len(finals);z['accepted_stable_events']+=len(stables);z['accepted_partial_events']+=len(partials)
            outs.extend(evrows)
        summary={'command':' '.join(cmd),'returncode':cp.returncode,'rows':len(grouped),'by_kind':by,'note':'Streaming continuous-speech fragmentation can produce multiple accepted events per input. Any accepted in-vocabulary event on non-speech/OOV input is a false accept; tones are controls only, never Russian speech evidence.'}
        payload={'summary':summary,'rows':outs}
        outname='rules-negative-controls-streaming.json'
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/outname).write_text(json.dumps(payload,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
