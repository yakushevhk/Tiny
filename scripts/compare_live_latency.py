#!/usr/bin/env python3
"""Paired bootstrap comparison for injected-live wall-clock latency artifacts."""
import argparse,json,random,statistics

def pct(xs,p):
    if not xs:return 0
    xs=sorted(xs);k=(len(xs)-1)*p/100;lo=int(k);hi=min(lo+1,len(xs)-1);f=k-lo
    return xs[lo]*(1-f)+xs[hi]*f

def rows(p):
    return {r['id']:r for r in map(json.loads,open(p,encoding='utf8')) if r.get('done') and not r['done'].get('error')}

def metrics(rs):
    return {
      'ttfp_p50':pct([r['time_to_first_partial_wall'] for r in rs if r.get('time_to_first_partial_wall')],50),
      'ttfp_mean':statistics.mean([r['time_to_first_partial_wall'] for r in rs if r.get('time_to_first_partial_wall')]) if rs else 0,
      'final_after_audio_p50':pct([r['time_to_final_wall']-r.get('duration',0) for r in rs],50),
      'final_after_audio_mean':statistics.mean([r['time_to_final_wall']-r.get('duration',0) for r in rs]) if rs else 0,
      'wer_mean':statistics.mean([r.get('wer',0) for r in rs]) if rs and any('wer' in r for r in rs) else None,
    }

def main():
    ap=argparse.ArgumentParser();ap.add_argument('baseline');ap.add_argument('candidate');ap.add_argument('--boot',type=int,default=4000);a=ap.parse_args()
    b=rows(a.baseline);c=rows(a.candidate);ids=sorted(set(b)&set(c))
    if not ids:raise SystemExit('no paired rows')
    rng=random.Random(9103); deltas={'ttfp':[], 'final_after_audio':[], 'wer':[]}
    for i in ids:
        deltas['ttfp'].append(c[i]['time_to_first_partial_wall']-b[i]['time_to_first_partial_wall'])
        deltas['final_after_audio'].append((c[i]['time_to_final_wall']-c[i].get('duration',0))-(b[i]['time_to_final_wall']-b[i].get('duration',0)))
        if 'wer' in b[i] and 'wer' in c[i]: deltas['wer'].append(c[i].get('wer',0)-b[i].get('wer',0))
    out={'rows':len(ids),'baseline':metrics([b[i] for i in ids]),'candidate':metrics([c[i] for i in ids]),'paired_candidate_minus_baseline':{}}
    for k,xs in deltas.items():
        if not xs: continue
        mean=statistics.mean(xs); boots=[]
        for _ in range(a.boot): boots.append(statistics.mean(rng.choice(xs) for _ in xs))
        boots.sort();out['paired_candidate_minus_baseline'][k]={'mean':mean,'ci95':[boots[int(.025*(len(boots)-1))],boots[int(.975*(len(boots)-1))]]}
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
