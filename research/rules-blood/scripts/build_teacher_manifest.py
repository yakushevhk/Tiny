#!/usr/bin/env python3
"""Build the tiny-bridge benchmark manifest for the same MSC heldout recordings."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'research/rules-blood'
p=OUT/'data/msc-heldout-teacher-manifest.jsonl'
rows=[]
for line in open(OUT/'data/msc-ru-manifest.jsonl'):
    x=json.loads(line)
    if x['split']!='heldout':continue
    rows.append({'id':x['id'],'path':x['path'],'ref':x['text'],'lang':'ru','split':'heldout','bucket':'isolated-command','variant':'clean','duration':x['duration']})
with open(p,'w') as f:
    for x in rows:f.write(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n')
print(json.dumps({'path':str(p),'rows':len(rows),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()},ensure_ascii=False))
