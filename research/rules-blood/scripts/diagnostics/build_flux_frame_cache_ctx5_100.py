# Frame cache with +-50ms context for short compositional phone/phase targets.
import sys,json,numpy as np,time,pickle
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));segbyid={r['id']:r for r in art['provenance']['used_rows']}
def basefor(x):return B.uv_detail(readwav(x['path']),'uv','cep-energy')[0]
def addwin(base,f,past=5,future=5):
 pad=np.pad(base,((past,future),(0,0)),mode='edge');cc=max(0,min(len(base)-1,f))+past
 return pad[cc-past:cc+future+1].reshape(-1)
t0=time.time();X=[];ri=[]
for x in rows:
 if x['split']!='train' or x['id'] not in segbyid:continue
 base=basefor(x)
 for key,fa,fb in segbyid[x['id']]['segments']:
  for f in range(fa,fb):X.append(addwin(base,f).astype(np.float16));ri.append(x['id'])
out={'X':np.array(X,dtype=np.float16),'row':np.array(ri)}
pickle.dump(out,open('/tmp/msw100-flux-frame-cache-ctx5.pkl','wb'))
print('cache',out['X'].shape,'sec',time.time()-t0)
