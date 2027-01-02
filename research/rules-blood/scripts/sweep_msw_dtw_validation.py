#!/usr/bin/env python3
"""Validation-only MSW DTW feature/prototype sweep. Never evaluates heldout."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).parent))
from build_rule_artifacts import readwav,dba_clusters,label_scores
from build_teacher_rules import uv_detail,delta_rows
from dtw_numba import dtw_matrix,pack
OUT=ROOT/'research/rules-blood'
W=np.array([1.0]*5+[0.55]*8)

def feat(path,mode):
    if mode.startswith('rawdelta-'):
        base,a,b=uv_detail(readwav(path),'uv','cep');base=base[:,:13]*W
        return np.concatenate([base,delta_rows(base)],axis=1)
    if mode=='static-lifter':
        base,a,b=uv_detail(readwav(path),'uv','cep');return base[:,:13]*W
    if mode=='static-raw':
        base,a,b=uv_detail(readwav(path),'uv','cep');return base[:,:13]
    if mode=='cmvn-static':
        base,a,b=uv_detail(readwav(path),'cmvn','cep');return base[:,:13]*W
    if mode=='no-cmvn-static':
        base,a,b=uv_detail(readwav(path),'none','cep');return base[:,:13]*W
    raise ValueError(mode)

def eval_config(rows,feats,clusters):
    labels=sorted(set(x['label'] for x in rows));templates=[]
    for lab in labels:
        ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
        for proto,members in dba_clusters([feats[i] for i in ids],clusters,iters=3):templates.append({'label':lab,'frames':proto})
    ids=[i for i,x in enumerate(rows) if x['split']=='validation']
    X,L=pack([feats[i] for i in ids],maxlen=200);T,TL=pack([x['frames'] for x in templates],maxlen=200)
    D=dtw_matrix(X,L,T,TL);labs,S=label_scores(D,list(range(len(templates))),[x['label'] for x in templates])
    pred=[labs[i] for i in S.argmin(1)]
    correct=sum(rows[i]['label']==p for i,p in zip(ids,pred))
    by={}
    for i,p in zip(ids,pred):
        z=by.setdefault(rows[i]['label'],[0,0]);z[0]+=rows[i]['label']==p;z[1]+=1
    return {'clusters':clusters,'templates':len(templates),'validation_correct':correct,'validation_rows':len(ids),'validation_accuracy':correct/len(ids),'worst_words':sorted((v[0]/v[1],k) for k,v in by.items())[:10]}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',default=str(OUT/'data/msw-ru-100-manifest.jsonl'));ap.add_argument('--out',default=str(OUT/'results/msw100-dtw-validation-sweep.json'));a=ap.parse_args()
    rows=[json.loads(x) for x in open(a.manifest)];results=[];t=time.time()
    for mode in ['static-lifter','rawdelta-lifter','static-raw','cmvn-static','no-cmvn-static']:
        feats=[feat(x['path'],mode) for x in rows]
        for clusters in [1,2,4,8]:
            r=eval_config(rows,feats,clusters);r['mode']=mode;r['seconds']=time.time()-t;results.append(r)
            print(json.dumps(r,ensure_ascii=False),flush=True)
    Path(a.out).write_text(json.dumps({'note':'Validation-only sweep; no heldout rows evaluated here.','results':results},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
