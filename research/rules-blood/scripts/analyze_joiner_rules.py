#!/usr/bin/env python3
"""Quantify exact joiner pairwise-rule feasibility from pinned TZF3 weights."""
import hashlib,json,random,re,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'research/tinyasr-reverse/scripts'))
from tzf import Tzf
OUT=ROOT/'research/rules-blood/inventory'

def pair_stats(W,B,a,b):
    d=W[a]-W[b];bd=float(B[a]-B[b]);l1=np.abs(d);s=float(l1.sum())
    return {'bias_delta':bd,'lower_bound':bd-s,'upper_bound':bd+s,'l1':s,'always_decisive':bool(bd-s>0 or bd+s<0)}

def prune_stats(W,B,a,b):
    d=W[a]-W[b];bd=float(B[a]-B[b]);o=np.argsort(-np.abs(d));out=[]
    for k in [8,16,32,64,128,256,384,512]:
        keep=o[:k];res=float(np.abs(d[o[k:]]).sum()) if k<len(d) else 0.0
        # Worst-case omitted hidden contribution can flip the kept decision if it exceeds kept margin.
        kept=float(np.dot(d[keep],np.sign(d[keep]))+bd) # maximally favorable illustrative, not evidence
        out.append({'kept_coefficients':k,'omitted_l1_worst_case':res,'omitted_share':res/float(np.abs(d).sum()) if np.abs(d).sum() else 0.0,'exact_without_hidden_distribution':res==0.0})
    return out

def main():
    z=Tzf(str(ROOT/'models/en-ru-uk.tzf'))
    W=z.tensor('joiner.output_linear.weight');B=z.tensor('joiner.output_linear.bias')
    D=z.tensor('joiner.duration_linear.weight');DB=z.tensor('joiner.duration_linear.bias')
    ru=[i for i,p in enumerate(z.pieces) if re.search('[А-Яа-яЁё]',p)]
    rng=random.Random(20261230);pairs=[]
    seen=set()
    while len(pairs)<5000:
        a,b=rng.sample(ru,2);key=(min(a,b),max(a,b))
        if key in seen:continue
        seen.add(key);pairs.append((a,b))
    rows=[pair_stats(W,B,a,b) for a,b in pairs]
    decisive=sum(x['always_decisive'] for x in rows)
    bias_only=sum(abs(x['bias_delta'])>=x['l1'] for x in rows)
    l1=np.array([x['l1'] for x in rows]);bd=np.array([abs(x['bias_delta']) for x in rows])
    examples=[]
    for a,b in [(1570,1167),(1109,1085),(1570,0),(ru[0],ru[1])]:
        examples.append({'a':a,'piece_a':z.pieces[a],'b':b,'piece_b':z.pieces[b],**pair_stats(W,B,a,b),'pruning':prune_stats(W,B,a,b)})
    dur=[]
    for a in range(5):
        row=[]
        for b in range(5):
            if a!=b:row.append({'a':a,'b':b,**pair_stats(D,DB,a,b)})
        dur.append(row)
    flat=l1.reshape(-1)
    obj={
      'artifact':'models/en-ru-uk.tzf','artifact_sha256':hashlib.sha256((ROOT/'models/en-ru-uk.tzf').read_bytes()).hexdigest(),
      'source':'pinned official TelegramMessenger/TinyASR weight artifact; analysis only, no weight modification',
      'joiner_rule':'A beats B iff dot(W[A]-W[B], tanh(encoder_projection+decoder_projection)) + bias_delta > 0',
      'hidden_boundary':'joiner hidden vector is bounded componentwise to (-1,1) but is produced by neural encoder+decoder activations; no independent acoustic input variables are available inside this inequality',
      'cyrillic_piece_count':len(ru),'sampled_cyrillic_pairs':len(rows),
      'sample_result':{'always_decisive_pairs':decisive,'always_decisive_rate':decisive/len(rows),'bias_dominates_pairs':bias_only,'bias_dominates_rate':bias_only/len(rows),'l1_mean':float(l1.mean()),'l1_p50':float(np.quantile(l1,.5)),'l1_p95':float(np.quantile(l1,.95)),'abs_bias_mean':float(bd.mean()),'bias_over_l1_mean':float((bd/np.maximum(l1,1e-9)).mean())},
      'examples':examples,'duration_pair_examples':dur,
      'negative_conclusion':'Exact inequalities are mathematically real but almost never standalone decisive under the full hidden box. Pruning them is not exact without a distribution over hidden activations, and extracting that distribution still requires neural activations or speech-derived empirical data.'
    }
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'joiner-margin-feasibility.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    print(json.dumps({'decisive_rate':decisive/len(rows),'pairs':len(rows),'out':str(OUT/'joiner-margin-feasibility.json')}))
if __name__=='__main__':main()
