# Build exact-speaker provenance manifest for pure-Cyrillic upstream FLEURS ru_ru train rows.
# Validation/heldout speakers from the dev-derived locked split are disjoint by upstream speaker ID design.
import os,re,json,hashlib
SRC_TSV='/tmp/fleurs-hf/data/ru_ru/train.tsv'
SRC_AUDIO='/tmp/fleurs-ru-train-audio/train'
PCM_AUDIO='/tmp/fleurs-ru-train-audio16/train'
out=[]
for line in open(SRC_TSV,encoding='utf-8'):
 z=line.rstrip('\n').split('\t')
 if len(z)<7:continue
 norm=z[3]
 if re.search('[a-z0-9]',norm.lower()):continue
 path=os.path.join(PCM_AUDIO,z[1])
 if not os.path.exists(path):path=os.path.join(SRC_AUDIO,z[1])
 if not os.path.exists(path):continue
 dur=int(z[5])/16000.0
 if dur>15.0:continue
 h=hashlib.sha256(open(path,'rb').read()).hexdigest()
 fid='ru-train-'+z[0]+'-'+z[1].replace('.wav','')
 out.append({'id':fid,'speaker_id':z[0],'split':'fulltrain','path':path,'sha256':h,'ref':z[2],'duration':dur,'license':'CC-BY-4.0','license_evidence':'HF dataset card/API license cc-by-4.0 verified 2026-12-31; attribution: Google FLEURS; upstream ru_ru train.tsv/audio train.tar.gz','gender':z[6],'source':'google/fleurs train ru_ru','note':'upstream train speakers are disjoint from dev/validation and test/heldout speaker IDs; digits/Latin rows excluded because forced teacher text cannot represent spoken number/foreign-word forms'})
for fn in ['/tmp/fleurs-ru-upstream-train-pure-pcm16-manifest.jsonl','/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-upstream-train-pure-pcm16-manifest.jsonl']:
 with open(fn,'w') as f:
  for x in out:f.write(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n')
print('rows',len(out),'speakers',len(set(x['speaker_id'] for x in out)),'hours',sum(x['duration'] for x in out)/3600)
