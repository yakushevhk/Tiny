#!/usr/bin/env python3
"""Compute controlled-tempo per-variant and paired-vs-clean audit metrics."""
import json, random, statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
IN = ROOT / "research/model-forensics/results/tempo-file-results.jsonl"
OUT = ROOT / "research/model-forensics/results/tempo-variant-analysis.json"


def pct(xs, p):
    if not xs: return None
    xs = sorted(xs); k = (len(xs)-1)*p/100; lo=int(k); hi=min(lo+1,len(xs)-1); f=k-lo
    return xs[lo]*(1-f)+xs[hi]*f


def boot_ci(vals, iterations=2000, seed=23):
    vals=list(vals)
    if not vals: return [None,None]
    rng=random.Random(seed); means=[]; n=len(vals)
    for _ in range(iterations):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n))/n)
    means.sort()
    return [means[int(.025*(iterations-1))], means[int(.975*(iterations-1))]]


def group(rows):
    refs=sum(r.get('ref_words',0) for r in rows)
    errs=sum(r.get('edit_errors',0) for r in rows)
    digit_ref=sum(r.get('digit_ref',0) for r in rows)
    digit_exact=sum(r.get('digit_exact',0) for r in rows)
    proper_ref=sum(r.get('proper_ref',0) for r in rows)
    proper_exact=sum(r.get('proper_exact',0) for r in rows)
    dc=[r.get('digit_content_accuracy') for r in rows if r.get('digit_content_accuracy') is not None]
    return {
        'n':len(rows), 'pooled_wer':errs/max(1,refs), 'mean_row_wer':statistics.mean([r.get('wer',0) for r in rows]) if rows else None,
        'wer_mean_ci95':boot_ci([r.get('wer',0) for r in rows]),
        'cer_mean':statistics.mean([r.get('cer',0) for r in rows]) if rows else None,
        'digit_exact_accuracy':digit_exact/max(1,digit_ref), 'digit_content_mean':statistics.mean(dc) if dc else None,
        'proper_name_accuracy':proper_exact/max(1,proper_ref) if proper_ref else None,
        'first_missing':sum(bool(r.get('first_missing')) for r in rows), 'last_missing':sum(bool(r.get('last_missing')) for r in rows),
        'empty_hyp':sum(bool(r.get('empty_hyp')) for r in rows), 'duplicate_pairs':sum(r.get('duplicate_pairs',0) for r in rows),
        'timestamp_bad':sum(not r.get('timestamp_monotonic',True) for r in rows),
        'rtf_p50':pct([r.get('rtf',0) for r in rows],50), 'rtf_p95':pct([r.get('rtf',0) for r in rows],95),
        'elapsed_p50':pct([r.get('elapsed',0) for r in rows],50), 'elapsed_p95':pct([r.get('elapsed',0) for r in rows],95),
    }


def main():
    rows=[json.loads(x) for x in IN.read_text().splitlines() if x.strip()]
    byv=defaultdict(list); bybase=defaultdict(dict)
    for r in rows:
        byv[r['variant']].append(r)
        base=r['id'].rsplit('-',1)[0]
        bybase[base][r['variant']]=r
    variants={k:group(v) for k,v in sorted(byv.items())}
    comparisons={}
    for v in sorted(byv):
        if v=='clean16k': continue
        diffs=[]; digitdiff=[]; pairs=0
        for base,d in bybase.items():
            if v in d and 'clean16k' in d:
                diffs.append(d[v]['wer']-d['clean16k']['wer'])
                pairs+=1
        comparisons[v+'_minus_clean16k']={'paired_scripts':pairs,'mean_row_wer_delta':statistics.mean(diffs) if diffs else None,'delta_mean_ci95':boot_ci(diffs),'note':'positive means worse than clean16k on the same synthetic script'}
    bysplit=defaultdict(list)
    for r in rows: bysplit[r['split']].append(r)
    out={'generated_by':'research/model-forensics/scripts/summarize_tempo_variants.py','input':str(IN),'caveat':'digital tempo perturbation of Piper synthetic speech, not naturally fast/slow human speech','variants':variants,'paired_comparisons':comparisons,'splits':{k:group(v) for k,v in sorted(bysplit.items())}}
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print(json.dumps({'ok':True,'out':str(OUT),'variants':{k:{'wer':v['pooled_wer'],'rtf':v['rtf_p50']} for k,v in variants.items()},'comparisons':comparisons},indent=2))


if __name__=='__main__': main()
