# Build and convert all pure-Cyrillic upstream FLEURS train rows through 30s (adds long rows omitted by the first <=15s manifest).
import os,re,json,hashlib
import numpy as np
from scipy.io import wavfile
SRC_TSV='/tmp/fleurs-hf/data/ru_ru/train.tsv';SRC_AUDIO='/tmp/fleurs-ru-train-audio/train';PCM_AUDIO='/tmp/fleurs-ru-train-audio16/train'
out=[];converted=0
for line in open(SRC_TSV,encoding='utf-8'):
 z=line.rstrip('\n').split('\t')
 if len(z)<7:continue
 norm=z[3]
 if re.search('[a-z0-9]',norm.lower()):continue
 dur=int(z[5])/16000.0
 if dur>30.0:continue
 src=os.path.join(SRC_AUDIO,z[1]);dst=os.path.join(PCM_AUDIO,z[1])
 if not os.path.exists(src):continue
 if not os.path.exists(dst):
  sr,x=wavfile.read(src)
  if sr!=16000:continue
  y=np.clip(x*32767.0,-32768,32767).astype('<i2') if x.dtype.kind=='f' else x.astype('<i2')
  wavfile.write(dst,16000,y);converted+=1
 h=hashlib.sha256(open(dst,'rb').read()).hexdigest();fid='ru-train-'+z[0]+'-'+z[1].replace('.wav','')
 out.append({'id':fid,'speaker_id':z[0],'split':'fulltrain','path':dst,'sha256':h,'ref':z[2],'duration':dur,'license':'CC-BY-4.0','license_evidence':'HF dataset card/API license cc-by-4.0 verified 2026-12-31; attribution: Google FLEURS; upstream ru_ru train.tsv/audio train.tar.gz','gender':z[6],'source':'google/fleurs train ru_ru','note':'pure-Cyrillic rows through 30s; digits/Latin rows excluded because forced teacher text cannot represent spoken number/foreign-word forms'})
for fn in ['/tmp/fleurs-ru-upstream-train-pure30-pcm16-manifest.jsonl','/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-upstream-train-pure30-pcm16-manifest.jsonl']:
 with open(fn,'w') as f:
  for x in out:f.write(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n')
print('rows',len(out),'speakers',len(set(x['speaker_id'] for x in out)),'hours',sum(x['duration'] for x in out)/3600,'converted',converted)
