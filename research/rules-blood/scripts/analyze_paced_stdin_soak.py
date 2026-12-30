#!/usr/bin/env python3
"""Attach paced-soak stream events to injected rows and compute accuracy/latency."""
import json,statistics,sys
from pathlib import Path

def main(path):
    x=json.load(open(path));inj=x['injected'];events=x['events']
    for z in inj:
        z['end_at']=z['started_at']+z['bytes']/32000.0
    rows=[]
    for z in inj:
        ev=[e for e in events if z['started_at']<=e.get('at',-1)<z['end_at']+0.15]
        finals=[e for e in ev if e.get('type') in ('final','unknown')]
        stables=[e for e in ev if e.get('type')=='stable']
        row=dict(z)
        row['final']=finals[-1] if finals else None
        row['first_stable']=stables[0] if stables else None
        row['events']=len(ev)
        rows.append(row)
    final_rows=[z for z in rows if z['final']]
    correct=sum(z['final'].get('label')==z['label'] for z in final_rows)
    st=[z for z in rows if z['first_stable']]
    stcorrect=sum(z['first_stable'].get('label')==z['label'] for z in st)
    def q(vals):
        vals=sorted(vals)
        if not vals:return {}
        return {'p50':vals[len(vals)//2],'p95':vals[int(.95*(len(vals)-1))],'mean':statistics.mean(vals)}
    out={'rows':len(rows),'rows_with_final':len(final_rows),'missing_final':len(rows)-len(final_rows),'final_correct':correct,'final_accuracy_of_injected':correct/max(1,len(rows)),'stable_rows':len(st),'stable_coverage':len(st)/max(1,len(rows)),'stable_correct':stcorrect,'stable_first_accuracy':stcorrect/max(1,len(st)),'stable_correct_per_injected':stcorrect/max(1,len(rows)),'stable_after_row_start':q([z['first_stable']['at']-z['started_at'] for z in st]),'final_after_audio_end':q([z['final']['at']-(z['started_at']+(z['bytes']-6400)/32000.0) for z in final_rows]),'note':'latencies are paced-stream estimates; row end excludes the synthetic 200ms reset gap'}
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else '/home/ubuntu/repos/Tiny/research/rules-blood/results/rules-paced-stdin-soak.json')
