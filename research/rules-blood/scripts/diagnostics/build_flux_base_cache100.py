# Cache compact trimmed explicit DSP trajectories and flux segment intervals for context sweeps.
import sys,json,numpy as np,time,pickle,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));segbyid={r['id']:r for r in art['provenance']['used_rows']}
def basefor(x):return B.uv_detail(readwav(x['path']),'uv','cep-energy')[0].astype(np.float16)
t0=time.time();out={}
for x in rows:
 if x['split']=='train' and x['id'] in segbyid:
  out[x['id']]={'label':x['label'],'split':'train','base':basefor(x),'segments':segbyid[x['id']]['segments']}
 elif x['split']=='validation':
  out[x['id']]={'label':x['label'],'split':'validation','base':basefor(x),'segments':[]}
pickle.dump(out,open('/tmp/msw100-flux-base-cache.pkl','wb'))
print('base cache rows',len(out),'sec',time.time()-t0,'bytes',os.path.getsize('/tmp/msw100-flux-base-cache.pkl'),flush=True)
