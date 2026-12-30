#!/usr/bin/env python3
"""Evaluate injected-WAV rule-stream events against energy-derived speech boundaries."""
import argparse,json,statistics,wave
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]

def readwav(p):
    with wave.open(p,'rb') as w:return np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float64)/32768.0

def bounds(x):
    if len(x)<400:return None
    nfr=1+(len(x)-400)//160
    idx=np.arange(nfr)[:,None]*160+np.arange(400)[None,:]
    raw=x[idx];ms=np.mean(raw*raw,axis=1)+1e-15;log=np.log(ms)
    act=np.where(log>=log.max()+np.log(.08))[0]
    if not len(act):return None
    return {'onset':float(act[0]*160/16000),'word_end':float((act[-1]*160+400)/16000),'eof':float(len(x)/16000)}

def pct(xs,p):
    if not xs:return None
    xs=sorted(xs);k=(len(xs)-1)*p/100;lo=int(k);hi=min(lo+1,len(xs)-1);f=k-lo
    return xs[lo]*(1-f)+xs[hi]*f

def main():
    ap=argparse.ArgumentParser();ap.add_argument('events');ap.add_argument('--manifest',default=str(ROOT/'research/rules-blood/data/msc-ru-manifest.jsonl'));ap.add_argument('--out',default=str(ROOT/'research/rules-blood/results/rules-stream-eval.json'));a=ap.parse_args()
    meta={x['id']:x for x in map(json.loads,open(a.manifest))}
    rows={}
    for line in open(a.events):
        x=json.loads(line);rows.setdefault(x['id'],{'true':x['true'],'events':[]})['events'].append(x['event'])
    metrics=[];missing=[]
    for id,r in rows.items():
        base=id.split('|')[0]
        if base not in meta:missing.append(id);continue
        x=readwav(meta[base]['path']);b=bounds(x)
        if not b:missing.append(id);continue
        ev=r['events'];true=r['true']
        first_any=next((e for e in ev if e['type']=='partial' and e.get('accepted')),None)
        first_correct=next((e for e in ev if e['type']=='partial' and e.get('accepted') and e.get('label')==true),None)
        stable_correct=next((e for e in ev if e['type']=='stable' and e.get('label')==true and e.get('accepted')),None)
        stable_first=next((e for e in ev if e['type']=='stable'),None)
        final=next((e for e in reversed(ev) if e['type']=='final'),None)
        unknown=next((e for e in reversed(ev) if e['type']=='unknown'),None)
        labels=[]
        for e in ev:
            if e['type']=='partial' and (not labels or labels[-1]!=e['label']):labels.append(e['label'])
        m={'id':id,'true':true,**b,'first_any_at':first_any and first_any['at'],'first_correct_at':first_correct and first_correct['at'],'stable_correct_at':stable_correct and stable_correct['at'],'final_at':final and final['at'],'final_label':final and final.get('label'),'final_correct':bool(final and final.get('label')==true and final.get('accepted')),'first_stable_label':stable_first and stable_first.get('label'),'first_stable_correct':bool(stable_first and stable_first.get('label')==true),'first_stable_wrong':bool(stable_first and stable_first.get('label')!=true),'unknown':bool(unknown),'partial_count':sum(e['type']=='partial' for e in ev),'revision_count':max(0,len(labels)-1),'wrong_partial_count':sum(e['type']=='partial' and e.get('label')!=true for e in ev)}
        for key,at in [('onset_to_first_any',m['first_any_at']),('onset_to_first_correct',m['first_correct_at']),('word_end_to_stable_correct',m['stable_correct_at']),('word_end_to_final',m['final_at']),('eof_to_final',m['final_at'])]:
            if at is not None:
                base_time=m['onset'] if key.startswith('onset') else m['word_end'] if key.startswith('word_end') else m['eof']
                m[key]=at-base_time
        metrics.append(m)
    def vals(k):return [x[k] for x in metrics if x.get(k) is not None]
    summary={'rows':len(metrics),'missing':len(missing),'first_any_coverage':len(vals('first_any_at'))/len(metrics),'first_correct_coverage':len(vals('first_correct_at'))/len(metrics),'stable_correct_coverage':len(vals('stable_correct_at'))/len(metrics),'final_correct_coverage':sum(x['final_correct'] for x in metrics)/len(metrics),'unknown_rate':sum(x['unknown'] for x in metrics)/len(metrics),'first_stable_wrong_count':sum(x.get('first_stable_wrong') for x in metrics),'first_stable_wrong_rate':sum(x.get('first_stable_wrong') for x in metrics)/len(metrics),'first_stable_correct_count':sum(x.get('first_stable_correct') for x in metrics),'first_stable_correct_coverage':sum(x.get('first_stable_correct') for x in metrics)/len(metrics),'first_stable_accuracy':sum(x.get('first_stable_correct') for x in metrics)/max(1,sum(x.get('first_stable_correct') for x in metrics)+sum(x.get('first_stable_wrong') for x in metrics)),'revision_mean':statistics.mean(x['revision_count'] for x in metrics),'wrong_partial_mean':statistics.mean(x['wrong_partial_count'] for x in metrics),'latency':{},'note':'Event timestamps are deterministic input-timeline positions from injected offline WAV. They exclude wall-clock processing jitter; CPU/audio evidence is reported separately.'}
    for k in ['onset_to_first_any','onset_to_first_correct','word_end_to_stable_correct','word_end_to_final','eof_to_final']:
        v=vals(k);summary['latency'][k]={'n':len(v),'mean':statistics.mean(v) if v else None,'p50':pct(v,50),'p95':pct(v,95),'max':max(v) if v else None}
    Path(a.out).write_text(json.dumps({'summary':summary,'rows':metrics,'missing_ids':missing},ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
