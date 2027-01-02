# Freeze the existing upstream rejection speaker split and add pure-Cyrillic long rows to adaptation train only.
import json
split=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-upstream-rejection-speakers.json'))
reserve=set(split['reserve_speakers'])
rows=[json.loads(x) for x in open('/tmp/fleurs-ru-upstream-train-pure30-pcm16-manifest.jsonl')]
out=[]
for r in rows:
 if r['speaker_id'] not in reserve:
  x=dict(r);x['split']='adapttrain';x['note']='pure30 expansion; speaker not in frozen upstream reserve-negative set; new speakers are assigned adaptation-only to preserve split freeze'
  out.append(x)
for fn in ['/tmp/fleurs-ru-upstream-adapttrain-pure30-manifest.jsonl','/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-upstream-adapttrain-pure30-manifest.jsonl']:
 with open(fn,'w') as f:
  for x in out:f.write(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n')
print('rows',len(out),'speakers',len(set(x['speaker_id'] for x in out)),'hours',sum(x['duration'] for x in out)/3600)
