#!/usr/bin/env python3
"""Fit explicit linear continuous-OOV rejection evidence from speaker-disjoint train rows.

Research-only artifact generation. Inputs are Pure Blood streaming hypothesis events produced
without the previous linear acceptance layer. The resulting artifact remains explicit DSP/rules:
no teacher/model/runtime ML dependency.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

FEATURE_NAMES=[
 'segmental_score_capped','speech_distance','speech_margin','duration_ratio','pre_activity',
 'input_frames','template_frames','teacher_distance','teacher_margin','teacher_agree',
 'pre_activity_long','pre_silence_seconds','hybrid_distance','hybrid_margin','continuous_score_capped','continuous_minus_isolated','onset_ratio','offset_ratio','onset_slope','offset_slope']

def rows_from_events(path):
    rows={}
    for line in open(path):
        o=json.loads(line);e=o.get('event',{})
        if e.get('type') not in ('final','unknown') or not e.get('label'):
            continue
        rows.setdefault(o['id'],[]).append((o,e))
    return rows

def features(e):
    template=max(1,e.get('template_frames',1))
    seg=e.get('segmental_score',1e100)
    if seg>2.0:seg=2.0
    return np.array([
        seg,min(e.get('speech_distance',0.0),10.0),min(e.get('speech_margin',0.0),5.0),
        min(e.get('input_frames',0)/template,3.0),e.get('pre_activity',0.0),
        float(e.get('input_frames',0)),float(template),
        max(e.get('teacher_distance',0.0),-10.0),min(e.get('teacher_margin',0.0),5.0),
        1.0 if e.get('teacher_agree') else 0.0,
        e.get('pre_activity_long',0.0),e.get('pre_silence_ms',0)/1000.0,
        max(e.get('distance',0.0),-10.0),min(e.get('margin',0.0),5.0),
        min(e.get('continuous_score',1e100),2.0),max(-2.0,min(2.0,min(e.get('continuous_score',1e100),2.0)-seg)),
        e.get('onset_ratio',0.0),e.get('offset_ratio',0.0),e.get('onset_slope',0.0),e.get('offset_slope',0.0)],dtype=float)

def dataset(isolated_path,continuous_path):
    X=[];y=[];w=[];src=[]
    iso=rows_from_events(isolated_path);cont=rows_from_events(continuous_path)
    for rid,es in iso.items():
        for o,e in es:
            correct=e['label']==o.get('true')
            X.append(features(e));y.append(1 if correct else 0);w.append(1.0 if correct else 2.0);src.append(('iso',rid,correct,e))
    for rid,es in cont.items():
        for o,e in es:
            X.append(features(e));y.append(0);w.append(2.0);src.append(('cont',rid,False,e))
    return np.vstack(X),np.array(y),np.array(w),src,iso,cont

def fit(X,y,w,C=0.5):
    mean=X.mean(axis=0);scale=X.std(axis=0)+1e-9
    Z=(X-mean)/scale
    clf=LogisticRegression(C=C,max_iter=5000,class_weight=None,solver='lbfgs')
    clf.fit(Z,y,sample_weight=w)
    return mean,scale,clf.coef_[0],float(clf.intercept_[0])

def logits(rows,mean,scale,coef,intercept):
    out={}
    for rid,es in rows.items():
        z=[]
        for o,e in es:
            x=(features(e)-mean)/scale
            z.append((float(intercept+x@coef),o,e))
        out[rid]=z
    return out

def scan(iso_scores,cont_scores,thresholds):
    rows=[]
    for th in thresholds:
        correct=wrong=0
        for rid,z in iso_scores.items():
            okc=any(q>=th and e['label']==o.get('true') for q,o,e in z)
            okw=any(q>=th and e['label']!=o.get('true') for q,o,e in z)
            correct+=okc;wrong+=okw
        false=sum(any(q>=th for q,o,e in z) for z in cont_scores.values())
        ni=len(iso_scores);nc=len(cont_scores)
        rows.append({'threshold':th,'iso_correct_rows':correct,'iso_correct_rate':correct/ni,'iso_wrong_rows':wrong,'iso_wrong_rate':wrong/ni,'continuous_false_rows':false,'continuous_false_rate':false/nc})
    return rows

def update_artifact(base,out,mean,scale,coef,intercept,threshold,stable_threshold):
    a=json.load(open(base))
    a['accept_feature_mean']=mean.tolist();a['accept_feature_scale']=scale.tolist()
    a['accept_linear_coef']=coef.tolist();a['accept_linear_intercept']=intercept
    a['accept_linear_threshold_logit']=threshold
    # The stable path uses the same evidence but a validation-selected stricter threshold.
    a['stable_accept_feature_mean']=mean.tolist();a['stable_accept_feature_scale']=scale.tolist()
    a['stable_accept_linear_coef']=coef.tolist();a['stable_accept_linear_intercept']=intercept
    a['stable_accept_linear_threshold_logit']=stable_threshold
    a['continuous_rejection_training']={
        'feature_names':FEATURE_NAMES,
        'positive_examples':'correct isolated command endpoint hypotheses from exact speaker-disjoint train split',
        'negative_examples':'wrong isolated endpoint hypotheses plus all command-like endpoint hypotheses in licensed FLEURS continuous train rows',
        'model':'scikit-learn L2 logistic regression, offline only; runtime evaluates one explicit linear rule',
        'runtime_dependencies':'none; no teacher/model/ML/ONNX/network'
    }
    Path(out).write_text(json.dumps(a,ensure_ascii=False,separators=(',',':')))
    return {'out':out,'sha256':__import__('hashlib').sha256(Path(out).read_bytes()).hexdigest(),'bytes':Path(out).stat().st_size}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--isolated-train-events',required=True)
    ap.add_argument('--continuous-train-events',required=True)
    ap.add_argument('--base-artifact',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--summary',required=True)
    ap.add_argument('--C',type=float,default=0.5)
    ap.add_argument('--stable-margin',type=float,default=0.5)
    ap.add_argument('--stable-endpoint-chunks',type=int,default=2)
    a=ap.parse_args()
    X,y,w,src,iso,cont=dataset(a.isolated_train_events,a.continuous_train_events)
    mean,scale,coef,intercept=fit(X,y,w,a.C)
    isco=logits(iso,mean,scale,coef,intercept);csco=logits(cont,mean,scale,coef,intercept)
    qs=np.quantile(np.concatenate([np.array([q for z in isco.values() for q,o,e in z]),np.array([q for z in csco.values() for q,o,e in z])]),np.linspace(0.01,0.99,99))
    table=scan(isco,csco,sorted(set(float(x) for x in qs)))
    feasible=[r for r in table if r['continuous_false_rate']<=0.02]
    if feasible:best=max(feasible,key=lambda r:(r['iso_correct_rate'],-r['iso_wrong_rate']))
    else:best=max(table,key=lambda r:(r['iso_correct_rate']-r['continuous_false_rate'],-r['iso_wrong_rate']))
    # Never choose looser than centered logit zero; OOV rejection is the purpose of this layer.
    threshold=max(0.0,best['threshold'])
    table=scan(isco,csco,[threshold])+table
    info=update_artifact(a.base_artifact,a.out,mean,scale,coef,intercept,threshold,threshold+a.stable_margin)
    aa=json.load(open(a.out));aa['stable_endpoint_silence_chunks']=a.stable_endpoint_chunks;Path(a.out).write_text(json.dumps(aa,ensure_ascii=False,separators=(',',':')))
    import hashlib;info={'out':a.out,'sha256':hashlib.sha256(Path(a.out).read_bytes()).hexdigest(),'bytes':Path(a.out).stat().st_size}
    summary={'train_examples':len(y),'positive_examples':int(y.sum()),'negative_examples':int((1-y).sum()),'isolated_train_rows':len(iso),'continuous_train_rows':len(cont),'C':a.C,'feature_names':FEATURE_NAMES,'mean':mean.tolist(),'scale':scale.tolist(),'coef':coef.tolist(),'intercept':intercept,'chosen':table[0],'scan':table[1:],'artifact':info,'stable_threshold':threshold+a.stable_margin}
    Path(a.summary).write_text(json.dumps(summary,ensure_ascii=False,indent=2,sort_keys=True))
    print(json.dumps({'examples':len(y),'positive':int(y.sum()),'chosen':table[0],'artifact':info},ensure_ascii=False))
if __name__=='__main__':main()
