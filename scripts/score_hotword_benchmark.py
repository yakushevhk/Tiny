#!/usr/bin/env python3
"""Score hotword benchmark rows: target exactness plus false positives on control buckets."""
import argparse,json,re,sys
from pathlib import Path

def norm(s):
    return re.sub(r"[^\w]+"," ",s.lower().replace("ё","е"),flags=re.UNICODE).strip()

def has_phrase(text,phrase):
    return norm(phrase) in norm(text)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('results',nargs='+'); ap.add_argument('--targets',default='Ася Морозова,Nokia,WiFi,FIC West,Amber Vale')
    a=ap.parse_args()
    targets=[x.strip() for x in a.targets.split(',') if x.strip()]
    for path in a.results:
        rows=[json.loads(x) for x in open(path,encoding='utf8')]
        hot=[r for r in rows if r.get('bucket')=='hotword' and not r.get('error')]
        ctl=[r for r in rows if r.get('bucket')!='hotword' and not r.get('error')]
        out={'file':path,'rows':len(rows),'hotword_rows':len(hot),'control_rows':len(ctl),'wer':sum(r.get('wer',0) for r in rows if not r.get('error'))/max(1,len([r for r in rows if not r.get('error')]))}
        for t in targets:
            expected=[r for r in hot if has_phrase(r.get('ref',''),t)]
            out[t]={'expected_rows':len(expected),'exact_in_hotword_hyp':sum(has_phrase(r.get('hyp',''),t) for r in expected),'false_positive_control_rows':sum(has_phrase(r.get('hyp',''),t) for r in ctl)}
        out['any_target_false_positive_control_rows']=sum(any(has_phrase(r.get('hyp',''),t) for t in targets) for r in ctl)
        print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__': main()
