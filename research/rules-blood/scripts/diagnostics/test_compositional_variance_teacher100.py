# Validation experiment: unit-shared diagonal variance for teacher-guided compositional templates.
# Unlike whole-word variance, each context-dependent phone-group variance is pooled across all words using that unit.
import sys,json,numpy as np,time,pickle,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
import build_teacher_rules as B
from build_rule_artifacts import readwav,dtw_path
from numba import njit,prange
B.uv_detail=TM.uv_detail_loose_energy
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
art=json.load(open('/tmp/rules-msw100-train80-teacher-compositional.json'))
t0=time.time();rawunits,lex0=pickle.load(open('/tmp/msw100-rawunits-cache.pkl','rb'))
# per-unit alignment variance against the exact DBA prototype stored in compositional artifact
unitvar={}
missing=[]
for key,u in art['units'].items():
 if key not in rawunits:missing.append(key);continue
 cen=np.array(u['frames'],float);acc=np.zeros_like(cen);cnt=np.zeros(len(cen))+1e-9
 for item in rawunits[key]:
  f=item['frames'];pi,pj,_=dtw_path(f,cen)
  for a,b in zip(pi,pj):acc[b]+=(f[a]-cen[b])**2;cnt[b]+=1
 unitvar[key]=acc/cnt[:,None]
print('unitvars',len(unitvar),'missing',len(missing),'sec',time.time()-t0,flush=True)
# compose variance sequence exactly parallel to concatenated unit prototypes
templates=[]
for x in art['lexicon']:
 vs=[]
 for key in x['unit_keys']:
  if key not in unitvar:vs=[];break
  vs.append(unitvar[key])
 if vs:templates.append({'label':x['label'],'frames':np.array(x['frames'],float),'var':np.concatenate(vs,axis=0)})
print('templates',len(templates),'len mismatches',sum(len(t['frames'])!=len(t['var']) for t in templates),flush=True)
# features
feats=[]
for x in rows:feats.append(B.with_delta(B.uv_detail(readwav(x['path']),'uv','cep-energy')[0],'cep-energy'))
@njit(cache=True)
def dtw_weighted_one(a,b,var,floor):
 n=len(a);m=len(b);d=a.shape[1];inf=1e100;cost=np.full((n+1,m+1),inf);cost[0,0]=0.0
 for i in range(1,n+1):
  for j in range(1,m+1):
   c=0.0
   for k in range(d):
    z=a[i-1,k]-b[j-1,k];c+=z*z/(var[j-1,k]+floor)
   c/=d
   best=cost[i-1,j]
   if cost[i,j-1]<best:best=cost[i,j-1]
   if cost[i-1,j-1]<best:best=cost[i-1,j-1]
   cost[i,j]=best+c
 return cost[n,m]/(n+m)
@njit(parallel=True,cache=True)
def eval_weighted(feats_arr,feats_lens,temps_arr,temps_lens,vars_arr,floor):
 n=len(feats_lens);nt=len(temps_lens);out=np.empty((n,nt))
 for ii in prange(n):
  fl=feats_lens[ii];a=feats_arr[ii,:fl]
  for j in range(nt):
   tl=temps_lens[j];out[ii,j]=dtw_weighted_one(a,temps_arr[j,:tl],vars_arr[j,:tl],floor)
 return out
def packfixed(xs,maxlen=180):
 lens=np.array([min(len(x),maxlen) for x in xs]);m=max(lens);d=xs[0].shape[1];arr=np.zeros((len(xs),m,d))
 for i,x in enumerate(xs):arr[i,:len(x)]=x[:len(x)]
 return arr,lens
validx=[i for i,x in enumerate(rows) if x['split']=='validation']
X,Xl=packfixed([feats[i] for i in validx]);T,Tl=packfixed([x['frames'] for x in templates]);V,Vl=packfixed([x['var'] for x in templates])
labs=[x['label'] for x in templates];true=[rows[i]['label'] for i in validx]
best=None
for floor in [1e9,1.0,.7,.5,.3,.2,.1,.05]:
 S=eval_weighted(X,Xl,T,Tl,V,floor);pred=np.argmin(S,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(S[i])[:5]] for i in range(len(true)))/len(true)
 print('floor',floor,'acc',acc,'top5',top5,'sec',time.time()-t0,flush=True)
 if best is None or acc>best[0]:best=(acc,floor,S)
np.savez('/tmp/msw100-teacher-compvar-validation.npz',S=best[2],labs=np.array(labs),true=np.array(true),floor=best[1])
# combine with var-ez speech
try:
 zs=np.load('/tmp/msw100-speech-var-ez-validation.npz',allow_pickle=True);Ss=zs['S'];St=best[2]
 res=[]
 for w in np.linspace(0,1,21):
  Zs=(Ss-Ss.mean(1,keepdims=True))/(Ss.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9);Z=(1-w)*Zs+w*Zt
  pred=np.argmin(Z,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(Z[i])[:5]] for i in range(len(true)))/len(true);res.append((acc,top5,w))
 print('combo speech+compvar teacher',sorted(res,reverse=True)[:6],flush=True)
except Exception as e:print('combo skip',e)
