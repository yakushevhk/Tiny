#!/usr/bin/env python3
"""Validation-only test of teacher-guided train clip selection for MSW whole-word DTW.

The teacher does not recognize at runtime; forced-alignment diagnostics only rank/filter
licensed training clips offline. Same-count deterministic controls separate data quantity
from actual teacher benefit.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).parent))
from build_rule_artifacts import readwav,dba_clusters,label_scores
from msc_features import frames_from_pcm,speech_segment
from build_teacher_rules import uv_detail,delta_rows
from dtw_numba import dtw_matrix,pack
OUT=ROOT/'research/rules-blood'
W=np.array([1.0]*5+[0.55]*8)

def mk(base):
 z=base[:,:13]*W;return np.concatenate([z,delta_rows(z)],axis=1)

def trace_metrics(rows,trace_dir):
    out={}
    for fp in Path(trace_dir).glob('*.final.json'):
        x=json.load(open(fp));rid=x['id'];matches=[r for r in rows if r['id']==rid]
        if not matches:continue
        r=matches[0];fr=frames_from_pcm(readwav(r['path']));tr,a,b=speech_segment(fr)
        n=x['forced_curve_tokens'];T=x['forced_curve_frames'];states=x.get('forced_curve_states',n+1)
        tok=np.array([np.nan if v is None else v for v in x['forced_curve_token_logps']],float).reshape(states,T)[:n]
        peaks=np.argmax(np.nan_to_num(tok,nan=-999),axis=1)*4 if len(tok) else np.array([])
        inside=np.mean((peaks>=a-4)&(peaks<=b+4)) if len(peaks) else 0.0
        span=(peaks[-1]-peaks[0])/max(1,b-a) if len(peaks)>1 else 0.0
        first_gap=(peaks[0]-a)/max(1,b-a) if len(peaks) else 1.0
        last_gap=(b-peaks[-1])/max(1,b-a) if len(peaks) else 1.0
        score=x.get('forced_score') or -999.0
        out[rid]={'score':score,'score_per_token':score/max(1,n),'inside':float(inside),'span':float(span),'first_gap':float(first_gap),'last_gap':float(last_gap),'boundary':float(inside*min(1.0,max(0.0,span))*max(0.0,min(1.0,first_gap*3))*max(0.0,min(1.0,last_gap*3)))}
    return out

def evaluate(rows,feats,selection):
    templates=[]
    for lab in sorted(set(x['label'] for x in rows)):
        ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
        ids=[i for i in ids if selection(rows[i])]
        for proto,members in dba_clusters([feats[i] for i in ids],4,iters=3):templates.append({'label':lab,'frames':proto})
    ids=[i for i,x in enumerate(rows) if x['split']=='validation']
    X,L=pack([feats[i] for i in ids],maxlen=200);T,TL=pack([x['frames'] for x in templates],maxlen=200)
    D=dtw_matrix(X,L,T,TL);labs,S=label_scores(D,list(range(len(templates))),[x['label'] for x in templates]);pred=[labs[i] for i in S.argmin(1)]
    corr=sum(rows[i]['label']==p for i,p in zip(ids,pred));return {'validation_correct':corr,'validation_rows':len(ids),'validation_accuracy':corr/len(ids)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--traces',default='/tmp/msw-teacher-traces/beam1/train24');ap.add_argument('--out',default=str(OUT/'results/msw100-teacher-selection-validation.json'));a=ap.parse_args()
    rows=[json.loads(x) for x in open(OUT/'data/msw-ru-100-manifest.jsonl')]
    base=list(np.load('/tmp/msw-basefeats.npz',allow_pickle=True)['base']);feats=[mk(x) for x in base]
    tm=trace_metrics(rows,a.traces);print(json.dumps({'trace_rows':len(tm)}),flush=True)
    methods={}
    methods['all24']=lambda r:True
    for k in [8,12]:
        for key in ['score_per_token','boundary','score']:
            # Rank within each label so every word keeps the same number of examples.
            ranks=set()
            for lab in sorted(set(x['label'] for x in rows)):
                ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab and x['id'] in tm]
                ids=sorted(ids,key=lambda i:(tm[rows[i]['id']][key],rows[i]['id']),reverse=True)
                for i in ids[:k]:ranks.add(rows[i]['id'])
            methods[f'top{k}-{key}']=lambda r,ranks=frozenset(ranks):r['id'] in ranks
            rb=set()
            for lab in sorted(set(x['label'] for x in rows)):
                ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab and x['id'] in tm]
                ids=sorted(ids,key=lambda i:(tm[rows[i]['id']][key],rows[i]['id']))
                for i in ids[:k]:rb.add(rows[i]['id'])
            methods[f'bottom{k}-{key}-control']=lambda r,rb=frozenset(rb):r['id'] in rb
            det=set()
            for lab in sorted(set(x['label'] for x in rows)):
                ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
                ids=sorted(ids,key=lambda i:rows[i]['speaker_id'])
                for i in ids[:k]:det.add(rows[i]['id'])
            methods[f'first{k}-speaker-control']=lambda r,det=frozenset(det):r['id'] in det
    results=[];t=time.time()
    for name,fn in methods.items():
        r=evaluate(rows,feats,fn);r['method']=name;r['seconds']=time.time()-t;results.append(r)
        print(json.dumps(r),flush=True)
    Path(a.out).write_text(json.dumps({'note':'Validation-only teacher-guided training-row selection; no heldout rows evaluated. Bottom and same-count deterministic controls are included.','trace_metrics':tm,'results':results},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
