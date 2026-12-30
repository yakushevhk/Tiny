#!/usr/bin/env python3
"""Validation-only duration-normalized DTW constraint/prototype variants for MSW100."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).parent))
from build_rule_artifacts import readwav,dba_clusters,medoids_for,label_scores
from build_teacher_rules import uv_detail,delta_rows
from dtw_numba import dtw_matrix_band,pack
OUT=ROOT/'research/rules-blood'
W=np.array([1.0]*5+[0.55]*8)

def feat(path,mode):
    base,a,b=uv_detail(readwav(path),'uv','cep');base=base[:,:13]*W
    if mode=='delta':return np.concatenate([base,delta_rows(base)],axis=1)
    return base

def make_templates(rows,feats,clusters,kind):
    labels=sorted(set(x['label'] for x in rows));templates=[]
    for lab in labels:
        ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
        seqs=[feats[i] for i in ids]
        if kind=='dba':
            for proto,members in dba_clusters(seqs,clusters,iters=3):templates.append({'label':lab,'frames':proto})
        else:
            centers,D=medoids_for(seqs,clusters)
            for c in centers:templates.append({'label':lab,'frames':seqs[c]})
    # round-robin variants
    by={}
    for z in templates:by.setdefault(z['label'],[]).append(z)
    out=[]
    for rank in range(clusters):
        for lab in labels:
            if rank<len(by[lab]):out.append(by[lab][rank])
    return out

def evaluate(rows,feats,templates,band,cosine):
    ids=[i for i,x in enumerate(rows) if x['split']=='validation']
    X,L=pack([feats[i] for i in ids],maxlen=200);T,TL=pack([x['frames'] for x in templates],maxlen=200)
    D=dtw_matrix_band(X,L,T,TL,band,1 if cosine else 0)
    labs,S=label_scores(D,list(range(len(templates))),[x['label'] for x in templates])
    pred=[labs[i] for i in S.argmin(1)];correct=sum(rows[i]['label']==p for i,p in zip(ids,pred))
    return correct,len(ids),correct/len(ids)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default=str(OUT/'results/msw100-dtw-variants-validation.json'));a=ap.parse_args()
    rows=[json.loads(x) for x in open(OUT/'data/msw-ru-100-manifest.jsonl')];results=[];t=time.time()
    for mode in ['static','delta']:
        feats=[feat(x['path'],mode) for x in rows]
        for kind in ['dba','medoid']:
            for clusters in [1,4]:
                templates=make_templates(rows,feats,clusters,kind)
                for band in [0,2,4,8,12,16]:
                    for cosine in [False,True]:
                        c,n,acc=evaluate(rows,feats,templates,band,cosine)
                        r={'mode':mode,'prototype':kind,'clusters':clusters,'templates':len(templates),'band':band,'cosine':cosine,'validation_correct':c,'validation_rows':n,'validation_accuracy':acc,'seconds':time.time()-t}
                        results.append(r);print(json.dumps(r),flush=True)
    Path(a.out).write_text(json.dumps({'note':'Validation-only DTW variants; no heldout rows evaluated.','results':results},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
