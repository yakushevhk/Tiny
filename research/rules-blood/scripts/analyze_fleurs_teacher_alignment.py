#!/usr/bin/env python3
"""Analyze full offline FLEURS teacher forced-alignment traces with exact provenance."""
import json,hashlib,statistics
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
TRACE=Path('/tmp/tiny-fleurs-teacher-traces/beam1/train')
OUT=ROOT/'research/rules-blood/results/fleurs-teacher-alignment-analysis.json'

def q(xs):
    xs=sorted(float(x) for x in xs)
    if not xs:return {}
    return {'min':xs[0],'p50':xs[len(xs)//2],'p90':xs[int(len(xs)*.9)],'p95':xs[int(len(xs)*.95)],'max':xs[-1],'mean':sum(xs)/len(xs)}

def main():
    rows=[json.loads(x) for x in open(TRACE/'index.jsonl')]
    token_freq={};piece_freq={};tok_dur=[];blank_dur=[];emit_gaps=[];lags=[];words=set();word_tokens=0;missing=[];scores=[]
    for r in rows:
        fp=Path(r['prefix']+'.final.json')
        if not fp.exists():missing.append(r['id']);continue
        x=json.load(open(fp));scores.append(float(x.get('forced_score') or 0))
        ev=x.get('forced_events') or []
        nonblank=[z for z in ev if not z.get('blank')]
        for z in ev:
            if z.get('blank'):blank_dur.append(z.get('duration',0))
            else:
                tok_dur.append(z.get('duration',0));token_freq[z['id']]=token_freq.get(z['id'],0)+1;piece_freq[z['piece']]=piece_freq.get(z['piece'],0)+1
        for a,b in zip(nonblank,nonblank[1:]):emit_gaps.append((b['frame']-a['frame'])*0.04)
        # activation peak lag relative to exact forced emission frame, in seconds
        if 'forced_curve_tokens' in x:
            n=x['forced_curve_tokens'];T=x['forced_curve_frames'];states=x.get('forced_curve_states',n+1)
            tok=np.array([np.nan if v is None else v for v in x['forced_curve_token_logps']],float).reshape(states,T)[:n]
            for u,z in enumerate(nonblank):
                if u<len(tok):
                    peak=int(np.argmax(np.nan_to_num(tok[u],nan=-999)))
                    lags.append((z['frame']-peak)*0.04)
        cur=[]
        for z in nonblank:
            if z['piece'].startswith('▁') and cur:
                words.add(''.join(cur).replace('▁',''));word_tokens+=1;cur=[]
            cur.append(z['piece'])
        if cur:words.add(''.join(cur).replace('▁',''));word_tokens+=1
    inv=json.load(open(ROOT/'research/rules-blood/inventory/tokenizer-vocabulary-3104.json'))
    pieces=inv.get('pieces',[]) if isinstance(inv,dict) else []
    used=set(token_freq)
    out={
      'trace_index':str(TRACE/'index.jsonl'),'trace_index_sha256':hashlib.sha256((TRACE/'index.jsonl').read_bytes()).hexdigest(),
      'model_sha256':'78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69','rows':len(rows),'missing':missing,
      'speaker_ids':sorted(set(x['speaker_id'] for x in rows)),'split':'custom train only; validation/heldout untouched',
      'total_seconds':sum(float(x.get('duration') or 0) for x in rows),
      'forced_score':q(scores),'token_tdt_duration_output_frames':q(tok_dur),'blank_tdt_duration_output_frames':q(blank_dur),
      'nonblank_emission_gap_seconds':q(emit_gaps),'activation_peak_to_forced_emission_lag_seconds':q(lags),
      'token_inventory':{'inventory_size':3104,'used_unique_token_ids':len(used),'used_fraction':len(used)/3104,'top':sorted([(v,k) for k,v in token_freq.items()],reverse=True)[:30]},
      'piece_examples':sorted([(v,k) for k,v in piece_freq.items()],reverse=True)[:30],
      'lexicon':{'unique_word_strings_grouped_by_word_initial_pieces':len(words),'word_groups':word_tokens,'sample':sorted(words)[:40]},
      'note':'TDT duration is a transition skip, not acoustic phone duration. Emission frames and activation curves are offline teacher supervision only.'
    }
    # attach piece strings for top token IDs from inventory when available
    idpiece={}
    for z in pieces:
        if isinstance(z,dict) and 'id' in z and 'piece' in z:idpiece[int(z['id'])]=z['piece']
    out['token_inventory']['top']=[{'count':v,'id':k,'piece':idpiece.get(k,'')} for k,v in sorted(token_freq.items(),key=lambda z:z[1],reverse=True)[:40]]
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print(json.dumps({k:out[k] for k in ['rows','total_seconds','missing']}|{'token_used':len(used),'unique_words':len(words),'out':str(OUT)},ensure_ascii=False))
if __name__=='__main__':main()
