#!/usr/bin/env python3
"""Check committed benchmark summaries against row-level first/last/empty/duplicate counts."""
import glob,json,os,sys

def main(root='benchmark/results'):
    bad=[]
    for rp in sorted(glob.glob(os.path.join(root,'*results.jsonl'))):
        rows=[json.loads(x) for x in open(rp,encoding='utf8')]
        sp=rp.replace('results.jsonl','summary.json')
        if not os.path.exists(sp): continue
        summary=json.load(open(sp,encoding='utf8')); overall=summary.get('overall',{})
        valid=[r for r in rows if not r.get('error') and not r.get('cancelled')]
        # Current file/live summaries report speech rows in `overall` and expose
        # non-speech controls separately as `non_speech`.
        valid=[r for r in valid if r.get('bucket')!='non-speech control']
        for key in ['first_missing','last_missing','empty_hyp']:
            if key in overall:
                got=sum(bool(r.get(key)) for r in valid)
                if got!=overall[key]: bad.append((rp,key,overall[key],got))
        if 'duplicate_pairs' in overall:
            got=sum(int(r.get('duplicate_pairs',0)) for r in valid)
            if got!=overall['duplicate_pairs']: bad.append((rp,'duplicate_pairs',overall['duplicate_pairs'],got))
    for row in bad: print(row)
    print(f'consistency mismatches: {len(bad)}')
    return 1 if bad else 0
if __name__=='__main__': raise SystemExit(main(sys.argv[1] if len(sys.argv)>1 else 'benchmark/results'))
