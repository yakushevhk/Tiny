#!/usr/bin/env python3
"""Build/evaluate explicit speech-only whole-word DTW rules for MSW Russian 100.

This is the speaker-disjoint scaling baseline. It uses licensed isolated-word recordings only;
no TinyASR teacher is used in this script. Validation is used for rejection calibration and
heldout is reported once for the selected artifact.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).parent))
from build_rule_artifacts import readwav,dba_clusters,label_scores
from build_teacher_rules import uv_detail,delta_rows
from msc_features import frames_from_pcm,speech_segment,cmvn,CEP
from dtw_numba import dtw_matrix_band,pack

OUT=ROOT/'research/rules-blood'
W=np.array([1.0]*5+[0.55]*8)

def feat(path, rel=0.005, pad=6, avg=2):
    # Validation-selected explicit frontend: preserve weak word edges, UV-scale cepstra,
    # average three adjacent frames as deterministic smoothing/down-sampling, then append delta.
    f=frames_from_pcm(readwav(path))
    e=f[:,CEP]
    ids=np.where(e>=e.max()+np.log(rel))[0]
    a=max(0,int(ids[0])-pad);b=min(len(f),int(ids[-1])+pad+1)
    z=cmvn(f[a:b])[:,:CEP]
    z=z/(z.std(axis=0)+1e-6)
    z=z[:,:13]*W
    n=(len(z)//avg)*avg
    if n>=avg:z=z[:n].reshape(n//avg,avg,z.shape[1]).mean(axis=1)
    return np.concatenate([z,delta_rows(z)],axis=1)

def load_rows(path):return [json.loads(x) for x in open(path)]

def evaluate(rows,feats,templates,split):
    ids=[i for i,x in enumerate(rows) if x['split']==split]
    X,L=pack([feats[i] for i in ids],maxlen=200);T,TL=pack([x['frames'] for x in templates],maxlen=200)
    D=dtw_matrix_band(X,L,T,TL,8,False)
    labs,S=label_scores(D,list(range(len(templates))),[x['label'] for x in templates])
    order=np.argsort(S,axis=1);out=[]
    for ii,x in enumerate(ids):
        s=S[ii];o=order[ii];best=labs[o[0]];margin=(s[o[1]]-s[o[0]]) if len(o)>1 else 1.0
        out.append({'id':rows[x]['id'],'true':rows[x]['label'],'pred':best,'distance':float(s[o[0]]),'margin':float(margin),'correct':best==rows[x]['label'],'speaker_id':rows[x]['speaker_id'],'word':rows[x]['label']})
    return out,labs,S

def rejection(rows,max_distance,min_margin):
    z=[]
    for x in rows:
        accepted=x['distance']<=max_distance and x['margin']>=min_margin
        z.append(dict(x,accepted=accepted,false_accept=accepted and not x['correct'],accepted_correct=accepted and x['correct']))
    return z

def stats(rows):
    accepted=sum(x['accepted'] for x in rows);ac=sum(x['accepted_correct'] for x in rows);fa=sum(x['false_accept'] for x in rows)
    return {'rows':len(rows),'raw_correct':sum(x['correct'] for x in rows),'raw_accuracy':sum(x['correct'] for x in rows)/len(rows),'accepted':accepted,'coverage':accepted/len(rows),'accepted_correct':ac,'accepted_correct_all':ac/len(rows),'accepted_accuracy':ac/max(1,accepted),'false_accept':fa,'false_accept_rate_of_accepted':fa/max(1,accepted)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',default=str(OUT/'data/msw-ru-100-manifest.jsonl'));ap.add_argument('--clusters',type=int,default=4);ap.add_argument('--out',default=str(OUT/'artifacts/rules-msw100-speech-dtw.json'));ap.add_argument('--eval-out',default=str(OUT/'results/msw100-speech-eval.json'));a=ap.parse_args()
    rows=load_rows(a.manifest);labels=sorted(set(x['label'] for x in rows));print(json.dumps({'rows':len(rows),'labels':len(labels),'stage':'features'}),flush=True)
    t0=time.time();feats=[feat(x['path']) for x in rows];print(json.dumps({'stage':'features-done','seconds':time.time()-t0,'lengths':[min(len(x) for x in feats),max(len(x) for x in feats)]}),flush=True)
    by_label={}
    for li,lab in enumerate(labels):
        ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
        seqs=[feats[i] for i in ids]
        variants=[]
        for proto,members in dba_clusters(seqs,a.clusters,iters=4):
            variants.append({'label':lab,'source':'speech-only-msw-whole-word-dba','sources':[rows[int(np.array(ids)[members].tolist()[k])]['id'] for k in range(len(members))],'frames':proto})
        by_label[lab]=variants
        if li%10==9:print(json.dumps({'stage':'prototypes','done':li+1,'of':len(labels),'seconds':time.time()-t0}),flush=True)
    # Round-robin variants make exact top-two cutoff pruning effective: every label is
    # represented after the first len(labels) templates rather than only at the end.
    templates=[]
    for rank in range(a.clusters):
        for lab in labels:
            if rank<len(by_label[lab]):templates.append(by_label[lab][rank])
    eval_templates=[dict(z,frames=np.array(z['frames'])) for z in templates]
    print(json.dumps({'stage':'validation-eval','templates':len(templates),'seconds':time.time()-t0}),flush=True)
    val,labs,Sv=evaluate(rows,feats,eval_templates,'validation')
    best=None
    scan=[]
    for md in np.quantile([x['distance'] for x in val],np.linspace(.5,1.0,81)):
        for mm in np.linspace(0.0,.30,121):
            rr=rejection(val,float(md),float(mm));st=stats(rr)
            scan.append({'max_distance':float(md),'min_margin':float(mm),**st})
    feasible=[z for z in scan if z['coverage']>=.85 and z['false_accept_rate_of_accepted']<.05]
    if feasible:
        chosen=max(feasible,key=lambda z:(z['accepted_correct_all'],z['coverage'],-z['false_accept_rate_of_accepted']))
    else:
        # If the strict target is not yet feasible, choose a conservative high-precision
        # operating point rather than hiding the coverage/accuracy tradeoff behind raw accuracy.
        precise=[z for z in scan if z['coverage']>=.70]
        chosen=max(precise or scan,key=lambda z:(-z['false_accept_rate_of_accepted'],z['accepted_correct_all'],z['coverage']))
    md,mm=chosen['max_distance'],chosen['min_margin'];vst={k:v for k,v in chosen.items() if k not in ('max_distance','min_margin')}
    vrej=rejection(val,md,mm)
    print(json.dumps({'stage':'heldout-eval-once','validation':vst,'max_distance':md,'min_margin':mm,'seconds':time.time()-t0}),flush=True)
    hold,_,_=evaluate(rows,feats,eval_templates,'heldout');hrej=rejection(hold,md,mm);hst=stats(hrej)
    for z in templates:z['frames']=[[float(v) for v in row] for row in z['frames']]
    labelmeta=[{'id':x,'text':x,'phonemes':[]} for x in labels]
    artifact={'format':'tiny-rules-v1','mode':'dtw','license':'CC-BY-4.0','attribution':'Explicit speech-only whole-word DTW baseline induced from MLCommons Multilingual Spoken Words Russian v1.0 CC-BY-4.0. No teacher TinyASR or neural inference is used. Speaker-disjoint deterministic hash split.','frontend':'mfcc13+selective-lifter-uv-edge-preserve-rel0005-pad6-avg2-delta-25ms-10ms-explicit-fft','feature_weights':[float(x) for x in W],'frontend_trim_rel':0.005,'frontend_trim_pad_frames':6,'frontend_average_frames':2,'frontend_delta':True,'dtw_band':8,'tempo_cascade_threshold':0.0,'stable_repeat_margin':0.3,'stable_single_margin':1.0,'stable_min_completion':0.6,'stable_max_distance':2.8,'labels':labelmeta,'templates':templates,'reject':{'max_distance':md,'min_margin':mm},'validation_selection':{'clusters_per_label':a.clusters,'train_unique_speakers_per_label':min(len(set(x['speaker_id'] for x in rows if x['split']=='train' and x['label']==lab)) for lab in labels),'reject':'validation-only fine scan; strict coverage>=85% and false-accept<5% when feasible, otherwise conservative high-precision fallback','heldout_policy':'report once after validation selection; do not iteratively tune on heldout'},'provenance':{'manifest':str(a.manifest),'dataset':'MLCommons Multilingual Spoken Words Russian v1.0 CC-BY-4.0'}}
    out=Path(a.out);out.write_text(json.dumps(artifact,ensure_ascii=False,separators=(',',':')))
    result={'artifact':str(out),'artifact_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'artifact_bytes':out.stat().st_size,'labels':len(labels),'templates':len(templates),'validation':vst,'heldout':hst,'reject':{'max_distance':md,'min_margin':mm},'seconds':time.time()-t0,'validation_scan':scan,'rows':{'validation':vrej,'heldout':hrej}}
    Path(a.eval_out).write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:result[k] for k in ['artifact_sha256','artifact_bytes','labels','templates','validation','heldout','seconds']},ensure_ascii=False))
if __name__=='__main__':main()
