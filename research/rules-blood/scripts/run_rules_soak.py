#!/usr/bin/env python3
"""Accelerated 30-minute injected-file soak for the rule-only runtime.
This is deterministic offline injection, not realtime microphone capture."""
import argparse,hashlib,json,resource,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'research/rules-blood/results';TMP=Path('/tmp/tiny-rules-soak');TMP.mkdir(exist_ok=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--binary',default='/tmp/tiny-rules');ap.add_argument('--rules',default=str(ROOT/'research/rules-blood/artifacts/rules-c-dtw.json'));ap.add_argument('--minutes',type=float,default=30.0);a=ap.parse_args()
    base=[x for x in map(json.loads,open(ROOT/'research/rules-blood/data/msc-ru-manifest.jsonl')) if x['split']=='heldout']
    rows=[];dur=0.0;i=0
    while dur<a.minutes*60:
        x=base[i%len(base)];rows.append({'id':f'soak-{i}-'+x['id'],'label':x['label'],'text':x['text'],'path':x['path'],'split':'soak'});dur+=x['duration'];i+=1
    mp=TMP/'soak-manifest.jsonl'
    with open(mp,'w') as f:
        for x in rows:f.write(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n')
    outp=OUT/'rules-soak-30min-events.jsonl'
    r0=resource.getrusage(resource.RUSAGE_CHILDREN);t=time.time()
    with open(outp,'w') as f:cp=subprocess.run([a.binary,'batch-stream',a.rules,str(mp),'soak','20','100'],stdout=f,stderr=subprocess.PIPE,text=True)
    wall=time.time()-t;r1=resource.getrusage(resource.RUSAGE_CHILDREN);cpu=r1.ru_utime+r1.ru_stime-r0.ru_utime-r0.ru_stime
    ids=set();events=0;stable=0;final=0;unknown=0
    for line in open(outp):
        x=json.loads(line);ids.add(x['id']);events+=1;stable+=x['event']['type']=='stable';final+=x['event']['type']=='final';unknown+=x['event']['type']=='unknown'
    summary={'rows':len(rows),'simulated_audio_seconds':dur,'wall_seconds':wall,'cpu_seconds':cpu,'cpu_per_audio_second':cpu/dur,'maxrss_kib_children':r1.ru_maxrss,'completed_row_ids':len(ids),'missing_rows':len(rows)-len(ids),'events':events,'stable_events':stable,'final_events':final,'unknown_events':unknown,'returncode':cp.returncode,'stderr':cp.stderr[-2000:],'note':'accelerated deterministic injected-file soak; it proves no row loss in offline streaming simulation, not realtime microphone behavior'}
    (OUT/'rules-soak-30min-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
