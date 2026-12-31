# Compare pinned tinyasr.blood full-context CPU encoder output with exact upstream instrumented traces.
# Offline oracle validation only; no runtime dependency.
import json,subprocess,struct,os
from pathlib import Path
import numpy as np
from multiprocessing import Pool
REF='/tmp/tinyasrbloodbin-emu';MODEL='/home/ubuntu/repos/Tiny/models/en-ru-uk.tzf';OUT=Path('/tmp/tinyasrblood-ref-enc-check');OUT.mkdir(exist_ok=True)
rows=[]
for line in open('/tmp/tiny-fleurs-teacher-traces-exact-activations88/beam1/validation/index.jsonl'):
 r=json.loads(line);rows.append(r)
 if len(rows)>=int(os.environ.get('ROWS','10')):break

def work(r):
 wav=r['path'] if 'path' in r else '/tmp/tiny-fleurs-validation/'+r['id']+'.wav'
 out=OUT/(r['id']+'.bin')
 if not out.exists():
  env=dict(os.environ);env['TA_ENC_DUMP_STDOUT']='1'
  p=subprocess.run([REF,'transcribe',MODEL,wav,'--cpu'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,timeout=int(os.environ.get('TIMEOUT','30')))
  if p.returncode!=0 or len(p.stdout)<8:return {'id':r['id'],'error':p.stderr.decode(errors='replace')[-200:]}
  out.write_bytes(p.stdout)
 b=out.read_bytes();t=struct.unpack('<I',b[:4])[0];R=np.frombuffer(b[4:],dtype='<f4').reshape(t,512)
 up=Path(r['prefix']+'-encoder_output.f32bin')
 if not up.exists():return {'id':r['id'],'error':'missing upstream'}
 U=np.fromfile(up,dtype='<f4').reshape(-1,512);n=min(len(R),len(U))
 cos=[]
 for i in range(n):cos.append(float(np.dot(R[i],U[i])/(np.linalg.norm(R[i])*np.linalg.norm(U[i])+1e-9)))
 return {'id':r['id'],'frames_ref':len(R),'frames_upstream':len(U),'mean_cos':float(np.mean(cos)),'min_cos':float(np.min(cos)),'mae':float(np.abs(R[:n]-U[:n]).mean()),'max_abs':float(np.abs(R[:n]-U[:n]).max())}
if __name__=='__main__':
 with Pool(5) as p:res=p.map(work,rows)
 for x in res:print(json.dumps(x,ensure_ascii=False),flush=True)
 good=[x for x in res if 'mean_cos' in x];print(json.dumps({'rows':len(res),'ok':len(good),'mean_cos_avg':float(np.mean([x['mean_cos'] for x in good])),'mean_mae':float(np.mean([x['mae'] for x in good]))},ensure_ascii=False))
