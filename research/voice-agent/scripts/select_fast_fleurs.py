#!/usr/bin/env python3
"""Select relative-fast public-license Russian FLEURS validation rows by rough words/sec.

Rows are not redistributed: the output manifest references the user's local FLEURS
validation cache produced by scripts/download_fleurs.py. "Relative-fast" means top
speaking-rate within the available public validation split, not a claim of exceptionally
fast natural speech; silence/trimming can affect the rough rate estimate.
"""
import argparse,json
from pathlib import Path

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('fleurs_results'); ap.add_argument('--out',required=True); ap.add_argument('--limit',type=int,default=24); a=ap.parse_args()
 rows=[]
 for line in open(a.fleurs_results,encoding='utf8'):
  r=json.loads(line)
  if r.get('lang')!='ru' or r.get('error') or not Path(r.get('path','')).exists(): continue
  rate=(r.get('ref_words') or 0)/max(.001,r.get('duration') or 0)
  if rate>0:
   rows.append({**r,'speech_rate_words_s':rate})
 rows.sort(key=lambda r:r['speech_rate_words_s'],reverse=True)
 sel=[]
 for i,r in enumerate(rows[:a.limit]):
  sel.append({
   'id':f'fleursfast-{i:02d}-{r["id"]}','path':r['path'],'ref':r['ref'],'lang':'ru','split':'heldout',
   'bucket':'fleurs relative-fast human','variant':'fleurs-natural-relative-fast','duration':r['duration'],
   'source':'google/fleurs validation','license':'CC-BY-SA-4.0','sha256':r['sha256'],
   'human':True,'synthetic':False,'human_whisper':False,
   'speech_rate_words_s':round(r['speech_rate_words_s'],4),
   'note':'relative-fast within local public FLEURS RU validation by rough reference-words/audio-duration; not labelled exceptionally fast speech'
  })
 out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in sel))
 summary={'rows':len(sel),'min_rate':min(r['speech_rate_words_s'] for r in sel),'max_rate':max(r['speech_rate_words_s'] for r in sel),'mean_rate':sum(r['speech_rate_words_s'] for r in sel)/len(sel),'license':'CC-BY-SA-4.0','not_redistributed':True,'method':'top reference words per audio-duration second within local RU FLEURS validation rows'}
 Path(str(out)+'.summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
