#!/usr/bin/env python3
"""Build/evaluate fully causal-EMA-normalized speech-only MSW DTW rules.

EMA cepstral mean normalization uses train-pooled initial mean/scales and only
current/past frames. This script is offline induction; the resulting artifact is
explicit acoustic templates and normalization constants, with no teacher/ML runtime.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).parent))
import build_msw_speech_rules as SM
from build_rule_artifacts import readwav,dba_clusters,label_scores
from build_teacher_rules import delta_rows
from msc_features import frames_from_pcm,cmvn,CEP
from dtw_numba import dtw_matrix_band,pack
OUT=ROOT/'research/rules-blood'

def trimmed(row):
    f=frames_from_pcm(readwav(row['path']));e=f[:,CEP]
    ids=np.where(e>=e.max()+np.log(.005))[0]
    a=max(0,int(ids[0])-6);b=min(len(f),int(ids[-1])+7)
    return f[a:b]

def pooled_stats(rows):
    pool=np.concatenate([trimmed(x)[:,:CEP] for x in rows if x['split']=='train'],axis=0)
    return pool.mean(axis=0),pool.std(axis=0)+1e-6

def backward_delta_rows(f):
    out=np.zeros_like(f)
    for i in range(len(f)):out[i]=f[i]-(f[i-1] if i else f[i])
    return out

def ema_transform(z,mean,scales,alpha=0.05,average_frames=2):
    c=z[:,:CEP].astype(float).copy();m=mean.copy();out=np.empty_like(c)
    for i in range(len(c)):
        m=(1.0-alpha)*m+alpha*c[i]
        out[i]=(c[i]-m)/scales
    out=out*SM.W
    n=(len(out)//average_frames)*average_frames
    if n>=average_frames and average_frames>1:out=out[:n].reshape(n//average_frames,average_frames,out.shape[1]).mean(axis=1)
    return np.concatenate([out,backward_delta_rows(out)],axis=1)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',default=str(OUT/'data/msw-ru-distinct50-d3-train80-manifest.jsonl'));ap.add_argument('--alpha',type=float,default=.05);ap.add_argument('--average-frames',type=int,default=2);ap.add_argument('--skip-heldout',action='store_true');ap.add_argument('--out',default=str(OUT/'artifacts/rules-msw-distinct50-train80-speech-ema.json'));ap.add_argument('--eval-out',default=str(OUT/'results/msw-distinct50-train80-speech-ema-eval.json'));a=ap.parse_args()
    t0=time.time();rows=SM.load_rows(a.manifest);mean,scales=pooled_stats(rows)
    raws=[trimmed(x) for x in rows];feats=[ema_transform(z,mean,scales,a.alpha,a.average_frames) for z in raws]
    labels=sorted(set(x['label'] for x in rows));templates=[]
    for lab in labels:
        ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
        for proto,members in dba_clusters([feats[i] for i in ids],1,iters=4):templates.append({'label':lab,'source':'msw-train80-ema-causal-dba','sources':[rows[i]['id'] for i in ids],'frames':proto})
    evals={}
    for split in ['validation']+([] if a.skip_heldout else ['heldout']):
        ev,labs,S=SM.evaluate(rows,feats,templates,split)
        # validation-only rejection scan; heldout uses frozen validation point
        if split=='validation':
            best=None
            dist=np.array([x['distance'] for x in ev]);marg=np.array([x['margin'] for x in ev])
            for md in np.quantile(dist,np.linspace(.5,1.0,81)):
                for mm in np.linspace(0,.3,121):
                    z=SM.stats(SM.rejection(ev,md,mm))
                    key=(z['accepted_correct_all'] if z['coverage']>=.85 and z['false_accept_rate_of_accepted']<.05 else -1,z['coverage'],-z['false_accept_rate_of_accepted'])
                    if best is None or key>best[0]:best=(key,md,mm,z)
            md,mm=best[1],best[2];valbest=best[3]
        else:
            md=evals['validation']['max_distance'];mm=evals['validation']['min_margin']
        zrows=SM.rejection(ev,md,mm);st=SM.stats(zrows);st['max_distance']=md;st['min_margin']=mm;st['rows_detail']=zrows;evals[split]=st
    labelmeta=[{'id':x,'text':x,'phonemes':[]} for x in labels]
    artifact={'format':'tiny-rules-v1','mode':'dtw','license':'CC-BY-4.0','attribution':'Explicit speech-only whole-word DTW baseline induced from MLCommons MSW Russian v1.0 with fully causal EMA cepstral mean normalization. No teacher TinyASR or neural inference.','frontend':'mfcc13 selective lifter causal EMA mean fixed train scales backward-delta edge-preserve rel0005 pad6 avg2 delta','feature_weights':[float(x) for x in SM.W],'frontend_trim_rel':.005,'frontend_trim_pad_frames':6,'frontend_average_frames':a.average_frames,'frontend_delta':True,'frontend_energy_zcr':False,'frontend_normalization':'ema-causal','frontend_backward_delta':True,'frontend_ema_alpha':a.alpha,'frontend_train_mean':[float(x) for x in mean],'frontend_train_scales':[float(x) for x in scales],'dtw_band':8,'tempo_cascade_threshold':0.0,'labels':labelmeta,'templates':[dict(z,frames=z['frames'].round(6).tolist()) for z in templates],'reject':{'max_distance':evals['validation']['max_distance'],'min_margin':evals['validation']['min_margin']},'provenance':{'manifest':a.manifest,'manifest_sha256':hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),'normalization':'EMA mean initialized at train pooled mean; scales fixed train pooled std; update before subtracting each current frame','speaker_split':'custom exact hashed speaker-disjoint train/validation/heldout; zero speaker overlap'}}
    out=Path(a.out);out.write_text(json.dumps(artifact,ensure_ascii=False,separators=(',',':')))
    result={'artifact':str(out),'artifact_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'artifact_bytes':out.stat().st_size,'alpha':a.alpha,'seconds':time.time()-t0,'evaluation':evals,'validation_selection':'rejection scan validation only; heldout evaluated once after artifact freeze'}
    Path(a.eval_out).write_text(json.dumps(result,ensure_ascii=False,indent=2,default=lambda o:int(o) if hasattr(o,'item') else str(o)))
    print(json.dumps({'artifact_sha256':result['artifact_sha256'],'validation':{k:v for k,v in evals['validation'].items() if k!='rows_detail'},'heldout':({k:v for k,v in evals['heldout'].items() if k!='rows_detail'} if 'heldout' in evals else None),'average_frames':a.average_frames,'seconds':result['seconds']},ensure_ascii=False,default=lambda o:int(o) if hasattr(o,'item') else str(o)))
if __name__=='__main__':main()
