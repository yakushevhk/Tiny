#!/usr/bin/env python3
"""Paired same-recording comparison of rule-stream events and teacher live injected results."""
import json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];RES=ROOT/'research/rules-blood/results'

def pct(xs,p):
    if not xs:return None
    xs=sorted(xs);k=(len(xs)-1)*p/100;lo=int(k);hi=min(lo+1,len(xs)-1);f=k-lo
    return xs[lo]*(1-f)+xs[hi]*f

def stat(xs):
    return {'n':len(xs),'mean':statistics.mean(xs) if xs else None,'p50':pct(xs,50),'p95':pct(xs,95),'max':max(xs) if xs else None}

def main():
    tr=[json.loads(x) for x in open(RES/'teacher-live-msc-heldout/results.jsonl')]
    ids=[x['id'] for x in tr]
    ev=json.load(open(RES/'rules-stream-eval.json'))['rows'];ev={x['id']:x for x in ev}
    batch={json.loads(x)['id']:json.loads(x) for x in open(RES/'rules-heldout-blood.jsonl')}
    paired=[x for x in ids if x in ev and x in batch]
    tsel=[x for x in tr if x['id'] in paired]
    rsel=[ev[x] for x in paired]
    bsel=[batch[x] for x in paired]
    def vals(rows,k):return [x[k] for x in rows if x.get(k) is not None]
    out={
      'rows':len(paired),
      'ids':paired,
      'method_note':'Teacher numbers are wall-clock injected realtime measurements including process scheduling. Rule numbers are deterministic input-timeline event positions excluding scheduling jitter; CPU/audio evidence is separate. Both use identical MSC recording IDs, neither is microphone evidence.',
      'teacher':{
        'wer_mean_rowwise':sum(x['wer'] for x in tsel)/len(tsel),
        'empty_hyp_rate':sum(x['empty_hyp'] for x in tsel)/len(tsel),
        'first_partial_after_onset':stat([x for x in vals(tsel,'time_to_first_partial_after_onset_wall') if x>0]),
        'stable_word_after_onset':stat([x for x in vals(tsel,'time_to_stable_word_after_onset_wall') if x>0]),
        'final_after_input_eof':stat(vals(tsel,'time_to_final_after_input_wall')),
        'overflow_rows':sum(bool(x.get('overflow_events')) for x in tsel),
      },
      'rules':{
        'raw_top1_accuracy':sum(x['pred']==x['true'] for x in bsel)/len(bsel),
        'accepted_coverage':sum(bool(x.get('accepted')) for x in bsel)/len(bsel),
        'accepted_correct_over_all':sum(bool(x.get('accepted')) and x['pred']==x['true'] for x in bsel)/len(bsel),
        'error_counting_reject':1-sum(bool(x.get('accepted')) and x['pred']==x['true'] for x in bsel)/len(bsel),
        'first_correct_partial_after_onset':stat(vals(rsel,'onset_to_first_correct')),
        'stable_correct_after_onset':stat([x['stable_correct_at']-x['onset'] for x in rsel if x.get('stable_correct_at') is not None]),
        'stable_correct_after_word_end':stat(vals(rsel,'word_end_to_stable_correct')),
        'final_after_eof':stat(vals(rsel,'eof_to_final')),
        'final_correct_coverage':sum(x['final_correct'] for x in rsel)/len(rsel),
        'first_stable_wrong_rate':sum(x.get('first_stable_wrong') for x in rsel)/len(rsel),
      }
    }
    p=RES/'rules-vs-teacher-live-paired100.json';p.write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print(json.dumps({k:out[k] for k in ['rows','teacher','rules']},ensure_ascii=False))
if __name__=='__main__':main()
