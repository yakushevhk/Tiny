import os,json
import numpy as np
from scipy.io import wavfile
from multiprocessing import Pool
rows=[json.loads(x) for x in open('/tmp/fleurs-ru-upstream-train-pure-manifest.jsonl')]
def one(r):
 src=r['path'];dst=src.replace('/tmp/fleurs-ru-train-audio/train/','/tmp/fleurs-ru-train-audio16/train/')
 os.makedirs(os.path.dirname(dst),exist_ok=True)
 if not os.path.exists(dst):
  sr,x=wavfile.read(src)
  if sr!=16000:raise ValueError('bad sr')
  if x.dtype.kind=='f':y=np.clip(x*32767.0,-32768,32767).astype('<i2')
  else:y=x.astype('<i2')
  wavfile.write(dst,16000,y)
 return dst
with Pool(8) as p:dsts=p.map(one,rows,chunksize=8)
for r,d in zip(rows,dsts):r['path']=d
# Hashes must refer to the exact int16 files consumed by the teacher.
import hashlib
for r in rows:r['sha256']=hashlib.sha256(open(r['path'],'rb').read()).hexdigest()
with open('/tmp/fleurs-ru-upstream-train-pure-pcm16-manifest.jsonl','w') as f:
 for r in rows:f.write(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n')
open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-upstream-train-pure-pcm16-manifest.jsonl','w').write(open('/tmp/fleurs-ru-upstream-train-pure-pcm16-manifest.jsonl').read())
print('converted',len(rows))
