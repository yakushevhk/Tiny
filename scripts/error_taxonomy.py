#!/usr/bin/env python3
"""Write a small raw error-taxonomy artifact for a benchmark results.jsonl file."""
import argparse,json
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('results');ap.add_argument('--out',required=True);ap.add_argument('--worst',type=int,default=10);a=ap.parse_args()
    rows=[json.loads(x) for x in open(a.results,encoding='utf8')]
    valid=[r for r in rows if not r.get('error') and not r.get('cancelled')]
    worst=sorted(valid,key=lambda r:(r.get('wer',0),r.get('cer',0)),reverse=True)[:a.worst]
    out={
      'source':a.results,
      'rows':len(rows),
      'valid':len(valid),
      'worst_rows':[{k:r.get(k) for k in ['id','lang','bucket','variant','wer','cer','ref','hyp']} for r in worst],
      'first_missing_ids':[r['id'] for r in valid if r.get('first_missing')],
      'last_missing_ids':[r['id'] for r in valid if r.get('last_missing')],
      'empty_hyp_ids':[r['id'] for r in valid if r.get('empty_hyp')],
      'error_rows':sum(1 for r in rows if r.get('error')),
      'cancelled_rows':sum(1 for r in rows if r.get('cancelled')),
      'duplicate_rows':sum(1 for r in valid if r.get('duplicate_pairs',0)>0),
      'timestamp_bad_rows':sum(1 for r in valid if not r.get('timestamp_monotonic',True)),
      'top_note':'worst_rows are raw examples for error taxonomy, not a claim they are representative',
    }
    p=Path(a.out);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
