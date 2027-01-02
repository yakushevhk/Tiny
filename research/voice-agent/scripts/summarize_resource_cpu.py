#!/usr/bin/env python3
"""Summarize positive per-interval process-tree CPU seconds for monitored benchmark JSON files."""
import argparse,glob,json
from pathlib import Path

def cpu_seconds(path):
 r=json.load(open(path)); ss=r.get('samples') or []; total=0.0
 for prev,cur in zip(ss,ss[1:]):
  dt=cur.get('wall',0)-prev.get('wall',0)
  if dt>0 and cur.get('cpu_percent',0)>0: total += cur['cpu_percent']/100.0*dt
 return {'path':str(path),'cpu_seconds':total,'peak_rss_kib':r.get('peak_rss_kib'),'end_rss_kib':r.get('end_rss_kib'),'cpu_percent_p50':r.get('cpu_percent_p50'),'cpu_percent_p95':r.get('cpu_percent_p95'),'duration_wall':r.get('duration_wall')}
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('files',nargs='+'); ap.add_argument('--out'); a=ap.parse_args()
 rows=[]
 for f in a.files:
  for p in [Path(x) for x in sorted(glob.glob(f))] if any(c in f for c in '*?[') else [Path(f)]:
   if p.exists(): rows.append(cpu_seconds(p))
 text=json.dumps({'method':'positive per-interval process-tree CPU integral','rows':rows},indent=2)+'\n'
 if a.out: Path(a.out).write_text(text)
 print(text,end='')
if __name__=='__main__': main()
