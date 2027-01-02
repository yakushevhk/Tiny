# Validation control for explicit active-duration penalty over variance-DTW scores.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'))
dur={};allv=[]
for r in art['provenance']['used_rows']:
 if not r['segments']:continue
 d=np.log(max(2,r['segments'][-1][2]));dur.setdefault(r['label'],[]).append(d);allv.append(d)
stats={k:(float(np.mean(v)),float(np.var(v)+1e-3)) for k,v in dur.items()};gm=float(np.mean(allv));gv=float(np.var(allv)+1e-3)
z=np.load('/tmp/msw100-alltrain-k1-validation.npz',allow_pickle=True);S=z['S'];labs=list(z['labs']);true=z['true'];labix=np.array([labs.index(x) for x in true])
val=[x for x in rows if x['split']=='validation'];vd=np.array([np.log(len(B.uv_detail(readwav(x['path']),'uv','cep-energy')[0])) for x in val])
print('loaded',len(vd),'sec',time.time())
base=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9)
for scale in [.05,.1,.2,.4]:
 D=np.zeros_like(base)
 for j,lab in enumerate(labs):
  mu,var=stats.get(lab,(gm,gv));D[:,j]=scale*(vd-mu)**2/var
 best=[]
 for lam in [0,.005,.01,.02,.04,.08,.16]:
  Z=base+lam*D;best.append((np.mean(np.argmin(Z,1)==labix),lam,scale))
 print('scale',scale,sorted(best,reverse=True)[:3],flush=True)
np.savez('/tmp/msw100-duration-penalty-validation.npz',D=D,vd=vd,labs=np.array(labs),true=true)
