# Build reusable flux-segmented acoustic frame cache for symbolic-bridge experiments.
# Offline research only; stores float16 explicit DSP windows plus piece/tri-context targets.
import sys,json,numpy as np,time,pickle
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));byid={x['id']:x for x in rows}
segbyid={r['id']:r for r in art['provenance']['used_rows']}
def basefor(x):return B.uv_detail(readwav(x['path']),'uv','cep-energy')[0]
def addwin(base,f,past=10,future=10):
 pad=np.pad(base,((past,future),(0,0)),mode='edge');cc=max(0,min(len(base)-1,f))+past
 return pad[cc-past:cc+future+1].reshape(-1)
def center(key):
 p=key.split('|');return p[1] if len(p)==3 else key
t0=time.time();X=[];yp=[];yt=[];ri=[];pieces=set();tris=set()
for x in rows:
 if x['split']!='train' or x['id'] not in segbyid:continue
 base=basefor(x)
 for key,fa,fb in segbyid[x['id']]['segments']:
  cp=center(key);pieces.add(cp);tris.add(key)
  for f in range(fa,fb):X.append(addwin(base,f).astype(np.float16));yp.append(cp);yt.append(key);ri.append(x['id'])
pieces=sorted(pieces);tris=sorted(tris);pi={p:i for i,p in enumerate(pieces)};ti={p:i for i,p in enumerate(tris)}
out={'X':np.array(X,dtype=np.float16),'yp':np.array([pi[x] for x in yp],dtype=np.int16),'yt':np.array([ti[x] for x in yt],dtype=np.int16),'row':np.array(ri),'pieces':pieces,'tris':tris}
pickle.dump(out,open('/tmp/msw100-flux-frame-cache.pkl','wb'))
print('cache frames',out['X'].shape,'pieces',len(pieces),'tris',len(tris),'sec',time.time()-t0,'bytes',__import__('os').path.getsize('/tmp/msw100-flux-frame-cache.pkl'),flush=True)
