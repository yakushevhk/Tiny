#!/usr/bin/env python3
"""Select teacher-guided composite variants by induction-set DTW distance.

Offline research only. The lifter/keep count are validation-selected; this script uses only
train/induction rows to choose which composite variants survive, then optionally evaluates
validation/heldout for reporting. It does not invoke teacher inference.
"""
import argparse,sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
import build_teacher_rules as b
from build_rule_artifacts import readwav
from dtw_numba import dtw_matrix,pack
ROOT=Path(__file__).resolve().parents[3]

def load_scaled(path,w):
    art=json.load(open(path));templates=[]
    for z in art['lexicon']:
        q=dict(z);q['frames']=np.array(z['frames'],dtype=float)[:,:len(w)]*w;templates.append(q)
    return art,templates

def feature(row,w):
    return b.with_delta(b.uv_detail(readwav(row['path']))[0])[:,:len(w)]*w

def main():
    ap=argparse.ArgumentParser();ap.add_argument('src');ap.add_argument('dst');ap.add_argument('--keep',type=int,default=8);ap.add_argument('--weights',default='1,1,1,1,1,0.55,0.55,0.55,0.55,0.55,0.55,0.55,0.55');ap.add_argument('--evaluate',action='store_true')
    a=ap.parse_args();w=np.array([float(x) for x in a.weights.split(',')])
    rows=[json.loads(x) for x in open(ROOT/'research/rules-blood/data/msc-ru-manifest.jsonl')]
    art,templates=load_scaled(a.src,w)
    used=set(u['id'] for u in art['provenance']['used_rows']);ids=[i for i,x in enumerate(rows) if x['id'] in used]
    feats=[feature(rows[i],w) for i in ids]
    X,L=pack(feats);T,TL=pack([x['frames'] for x in templates],maxlen=160);D=dtw_matrix(X,L,T,TL)
    out=[]
    for lab in sorted(set(x['label'] for x in templates)):
        ti=[i for i,x in enumerate(templates) if x['label']==lab];ri=[k for k,i in enumerate(ids) if rows[i]['label']==lab]
        scores=sorted((float(np.mean(D[ri,t])),float(np.min(D[ri,t])),t) for t in ti)
        for _,__,t in scores[:a.keep]:
            q=dict(templates[t]);q['frames']=q['frames'].tolist();out.append(q)
    z=dict(art);z['lexicon']=out;z['variant_selection']={'method':'lowest mean DTW distance on induction rows per label after static lifter','keep_per_label':a.keep,'candidates':len(templates),'induction_rows':len(ids),'weights':a.weights}
    Path(a.dst).write_text(json.dumps(z,ensure_ascii=False,separators=(',',':')))
    summ={'templates':len(out),'dst':a.dst}
    if a.evaluate:
        templ=[]
        for q in out:r=dict(q);r['frames']=np.array(q['frames'],dtype=float);templ.append(r)
        for split in ['validation','heldout']:
            ids2=[i for i,x in enumerate(rows) if x['split']==split];ff=[feature(rows[i],w) for i in ids2]
            X2,L2=pack(ff);T2,TL2=pack([x['frames'] for x in templ],maxlen=160);D2=dtw_matrix(X2,L2,T2,TL2)
            labs,S=b.label_scores(D2,list(range(len(templ))),[x['label'] for x in templ]);order=np.argsort(S,axis=1)
            corr=sum(rows[i]['label']==labs[o[0]] for o,i in zip(order,ids2))
            summ[split]={'raw_top1':corr/len(ids2),'correct':corr,'rows':len(ids2)}
    print(json.dumps(summ,ensure_ascii=False))
if __name__=='__main__':main()
