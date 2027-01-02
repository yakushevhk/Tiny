#!/usr/bin/env python3
"""Digital clean/quiet/noise/tempo/clipping stress evaluation for the Pure Blood rule runtime.
These are controlled transformations of licensed isolated commands, not claims about
natural fast speech, whisper, accents, or microphone hardware."""
import argparse,hashlib,json,subprocess,wave
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'research/rules-blood/results'
TMP=Path('/tmp/tiny-rules-robustness');TMP.mkdir(exist_ok=True)

def readwav(p):
    with wave.open(p,'rb') as w:return np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float64)/32768.0

def write_wav(path,x):
    q=np.clip(np.round(x*32767),-32768,32767).astype('<i2')
    with wave.open(str(path),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(q.tobytes())

def resample_linear(x,ratio):
    # ratio >1 means faster/shorter digital playback.
    n=max(16,int(round(len(x)/ratio)));pos=np.linspace(0,len(x)-1,n)
    lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,len(x)-1);t=pos-lo
    return x[lo]*(1-t)+x[hi]*t

def add_noise(x,snr,rng):
    rms=np.sqrt(np.mean(x*x))+1e-12;nrms=rms/(10**(snr/20))
    return x+rng.standard_normal(len(x))*nrms

def runset(binary,rules,manifest):
    cp=subprocess.run([binary,'batch',rules,str(manifest),'stress'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    return cp,[json.loads(x) for x in cp.stdout.splitlines() if x.strip()]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--binary',default='/tmp/tiny-rules');ap.add_argument('--rules',default=str(ROOT/'research/rules-blood/artifacts/rules-c-dtw.json'));ap.add_argument('--limit',type=int,default=0);a=ap.parse_args()
    rows=[json.loads(x) for x in open(ROOT/'research/rules-blood/data/msc-ru-manifest.jsonl')]
    rows=[x for x in rows if x['split']=='heldout']
    if a.limit:rows=rows[:a.limit]
    rng=np.random.default_rng(20261230);out=[]
    variants=[('clean',lambda x,seed:x),('quiet-0.5',lambda x,seed:x*.5),('quiet-0.25',lambda x,seed:x*.25),('noise-20db',lambda x,seed:add_noise(x,20,np.random.default_rng(seed))),('noise-10db',lambda x,seed:add_noise(x,10,np.random.default_rng(seed))),('noise-0db',lambda x,seed:add_noise(x,0,np.random.default_rng(seed))),('tempo-0.8',lambda x,seed:resample_linear(x,.8)),('tempo-1.2',lambda x,seed:resample_linear(x,1.2)),('tempo-1.4',lambda x,seed:resample_linear(x,1.4)),('clipped',lambda x,seed:np.clip(x*2.0,-.95,.95))]
    for x in rows:
        base=readwav(x['path'])
        for name,fn in variants:
            y=fn(base,int.from_bytes(hashlib.sha256(x['id'].encode()).digest()[:4],'little'))
            safe=x['id'].replace('/','_')+'-'+name+'.wav';p=TMP/safe;write_wav(p,y)
            out.append({'id':x['id']+'|'+name,'base_id':x['id'],'variant':name,'path':str(p),'split':'stress','label':x['label'],'expected_text':x['text'],'license':x['license'],'source_sha256':x['sha256'],'transformed_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'transform':'digital-only controlled stress'})
    mp=TMP/'stress-manifest.jsonl'
    with open(mp,'w') as f:
        for x in out:f.write(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n')
    cp,preds=runset(a.binary,a.rules,mp)
    meta={x['id']:x for x in out}
    for p in preds:p.update({k:meta[p['id']][k] for k in ['variant','base_id','license','source_sha256','transformed_sha256','transform']})
    by={}
    for p in preds:
        z=by.setdefault(p['variant'],{'rows':0,'correct':0,'accepted':0,'accepted_correct':0,'false_accept':0,'rejected_correct':0,'empty_or_unknown':0})
        z['rows']+=1;ok=p['true']==p['pred'];z['correct']+=ok;z['accepted']+=bool(p.get('accepted'));z['accepted_correct']+=bool(p.get('accepted')) and ok;z['false_accept']+=bool(p.get('accepted')) and not ok;z['rejected_correct']+=(not p.get('accepted')) and ok;z['empty_or_unknown']+=p.get('pred')=='unknown'
    for z in by.values():
        z['top1_accuracy']=z['correct']/z['rows'];z['coverage']=z['accepted']/z['rows'];z['accepted_accuracy']=z['accepted_correct']/max(1,z['accepted']);z['false_accept_rate_of_accepted']=z['false_accept']/max(1,z['accepted']);z['overall_correct_counting_reject_wrong']=z['accepted_correct']/z['rows']
    summary={'rows':len(preds),'returncode':cp.returncode,'binary':a.binary,'rules':a.rules,'by_variant':by,'note':'Digital transformations only: quiet is not human whisper; tempo is not natural fast speech; noise is deterministic synthetic additive white noise.'}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'rules-robustness.json').write_text(json.dumps({'summary':summary,'rows':preds},ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
