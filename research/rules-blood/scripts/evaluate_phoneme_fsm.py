#!/usr/bin/env python3
"""Offline hypothesis-C ablation: crude concatenative orthographic-unit FSM templates.

This is deliberately explicit and non-neural. It is not a validated phonetic WFST:
MSC has no aligned phonetic transcript, so broad orthography-inspired units are
uniformly segmented. The result is a boundary/negative-evidence experiment.
"""
import hashlib,json,sys,wave
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).parent))
from msc_features import extract,CEP
from dtw_numba import dtw_matrix,pack
OUT=ROOT/'research/rules-blood';RES=OUT/'results';ART=OUT/'artifacts'
U=8

def readwav(p):
    with wave.open(p,'rb') as w:
        assert w.getframerate()==16000 and w.getnchannels()==1 and w.getsampwidth()==2
        return np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float64)/32768.0

def delta_rows(f):
    out=np.zeros_like(f)
    for i in range(len(f)):out[i]=(f[min(len(f)-1,i+1)]-f[max(0,i-1)])*0.5
    return out

def uv_features(x):
    f=extract(x,trim=True,normalize=True)[:,:CEP].copy();sd=f.std(axis=0)+1e-6;f=f/sd
    return np.concatenate([f,delta_rows(f)],axis=1)

def resample_rows(x,n=U):
    if len(x)==0:return np.zeros((n,x.shape[1] if x.ndim==2 else 26))
    if len(x)==1:return np.repeat(x,n,axis=0)
    pos=np.linspace(0,len(x)-1,n);lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,len(x)-1);f=pos-lo
    return x[lo]*(1-f[:,None])+x[hi]*f[:,None]

def acc(rows,feats,templates,eval_ix):
    test=[];tl=[];tt=[]
    for i in eval_ix:test.append(feats[i]);tl.append(len(feats[i]));tt.append(rows[i]['label'])
    temps=[];pl=[];labs=[]
    for lab,fr in templates:
        temps.append(fr);pl.append(len(fr));labs.append(lab)
    X,L=pack(test);T,TL=pack(temps)
    dm=dtw_matrix(X,L,T,TL)
    pred=[labs[int(np.argmin(dm[k]))] for k in range(len(test))]
    return sum(p==t for p,t in zip(pred,tt))/len(tt),pred

def build(rows,feats,train,conditioned=False):
    units={}
    for i in train:
        seq=rows[i]['phonemes'];f=feats[i];n=len(f);p=len(seq)
        for j,u in enumerate(seq):
            key=u+((':start' if j==0 else ':end' if j==p-1 else ':mid') if conditioned else '')
            a=int(round(j*n/p));b=max(a+1,int(round((j+1)*n/p)))
            units.setdefault(key,[]).append(resample_rows(f[a:b],U))
    protos={u:np.mean(np.stack(xs),axis=0) for u,xs in units.items() if len(xs)>=2}
    templates=[];missing={};fsm=[]
    seen={}
    for x in rows:
        if x['label'] in seen:continue
        seen[x['label']]=x
    for lab in sorted(seen):
        x=seen[lab];seq=x['phonemes'];keys=[]
        for j,u in enumerate(seq):keys.append(u+((':start' if j==0 else ':end' if j==len(seq)-1 else ':mid') if conditioned else ''))
        miss=[u for u in keys if u not in protos]
        if miss:missing[lab]=miss;continue
        templates.append((lab,np.concatenate([protos[u] for u in keys],axis=0)))
        states=[f'{lab}:s{k}' for k in range(len(keys)+1)]
        fsm.append({'label':lab,'text':x['text'],'start':states[0],'final':states[-1],'states':states,'edges':[{'src':states[k],'dst':states[k+1],'unit':keys[k]} for k in range(len(keys))]})
    return protos,templates,fsm,missing

def main():
    rows=[json.loads(x) for x in open(OUT/'data/msc-ru-manifest.jsonl')]
    cache=Path('/tmp/msc-uv-features-cache.npz');cm=Path('/tmp/msc-uv-features-cache.json');msha=hashlib.sha256((OUT/'data/msc-ru-manifest.jsonl').read_bytes()).hexdigest()
    if cache.exists() and cm.exists() and json.loads(cm.read_text()).get('manifest_sha256')==msha:
        z=np.load(cache,allow_pickle=True);feats=list(z['features'])
    else:
        feats=[]
        for i,x in enumerate(rows):
            feats.append(uv_features(readwav(x['path'])))
            if (i+1)%250==0:print('features',i+1,flush=True)
        np.savez(cache,features=np.array(feats,dtype=object));cm.write_text(json.dumps({'manifest_sha256':msha}))
    train=[i for i,x in enumerate(rows) if x['split']=='train'];validation=[i for i,x in enumerate(rows) if x['split']=='validation'];heldout=[i for i,x in enumerate(rows) if x['split']=='heldout']
    result={'note':'crude orthographic acoustic units uniformly segmented; no aligned phonetic transcript or true WFST weights; offline experiment only'}
    artifacts={}
    for conditioned in [False,True]:
        name='position-conditioned' if conditioned else 'plain-units'
        protos,templates,fsm,missing=build(rows,feats,train,conditioned)
        va,_=acc(rows,feats,templates,validation);ha,pred=acc(rows,feats,templates,heldout)
        result[name]={'unit_count':len(protos),'covered_labels':len(templates),'missing_labels':missing,'validation_accuracy':va,'heldout_accuracy':ha,'template_frames_per_word':'8 frames per unit'}
        art={'format':'tiny-rules-orthographic-fsm-v1','license':'CC-BY-4.0','attribution':'MSC raw Russian subset; unit prototypes derived only from train rows','warning':'orthographic units, uniformly segmented; not validated phonetic WFST','unit_frames':U,'conditioned_positions':conditioned,'units':{u:np.round(x,6).tolist() for u,x in sorted(protos.items())},'lexicon_fsm':fsm}
        fn='rules-c-phoneme-fsm-positioned.json' if conditioned else 'rules-c-phoneme-fsm-plain.json'
        (ART/fn).write_text(json.dumps(art,ensure_ascii=False,separators=(',',':')))
        artifacts[fn]={'sha256':hashlib.sha256((ART/fn).read_bytes()).hexdigest(),'bytes':(ART/fn).stat().st_size}
    result['artifacts']=artifacts
    (RES/'msc-phoneme-fsm-results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
