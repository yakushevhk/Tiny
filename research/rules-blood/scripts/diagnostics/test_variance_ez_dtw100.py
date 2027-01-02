# Combined validation experiment: causal energy/ZCR features + empirical per-template diagonal variance weighting.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
from build_rule_artifacts import dba,dtw_path
from numba import njit,prange
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
sa=json.load(open('/tmp/rules-msw100-train80-speech-ema.json'));mean=np.array(sa['frontend_train_mean']);scales=np.array(sa['frontend_train_scales'])
def feat(row):
 z=C.trimmed(row);base=C.ema_transform(z,mean,scales,sa['frontend_ema_alpha'],2)
 ee=z[:,13].astype(float);zc=z[:,14].astype(float);ee=(ee-ee.mean())/(ee.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 extra=np.column_stack([ee,zc]);n=(len(extra)//2)*2;extra=extra[:n].reshape(n//2,2,2).mean(1)
 L=len(base);extra=extra[:L]
 if len(extra)<L:extra=np.pad(extra,((0,L-len(extra)),(0,0)),mode='edge')
 return np.concatenate([base,.5*extra[:,0:1],.5*extra[:,1:2]],axis=1)
t0=time.time();feats=[feat(x) for x in rows]
templates=[]
for lab in sorted(set(x['label'] for x in rows)):
 ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
 templates.append({'label':lab,'frames':dba([feats[i] for i in ids],iters=4)})
vars=[]
for tem in templates:
 ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==tem['label']]
 cen=tem['frames'];acc=np.zeros_like(cen);cnt=np.zeros(len(cen))+1e-9
 for i in ids:
  pi,pj,_=dtw_path(feats[i],cen)
  for a,b in zip(pi,pj):acc[b]+=(feats[i][a]-cen[b])**2;cnt[b]+=1
 vars.append(acc/cnt[:,None])
print('built',time.time()-t0,flush=True)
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
def packfixed(xs):
 lens=np.array([len(x) for x in xs]);m=max(lens);d=xs[0].shape[1];arr=np.zeros((len(xs),m,d))
 for i,x in enumerate(xs):arr[i,:len(x)]=x
 return arr,lens
validx=[i for i,x in enumerate(rows) if x['split']=='validation']
X,Xl=packfixed([feats[i] for i in validx]);T,Tl=packfixed([x['frames'] for x in templates]);V,Vl=packfixed(vars)
labs=[x['label'] for x in templates];true=[rows[i]['label'] for i in validx]
best=None
for floor in [1e9,1.0,.7,.5,.3,.2,.1]:
 S=eval_weighted(X,Xl,T,Tl,V,floor);pred=np.argmin(S,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(S[i])[:5]] for i in range(len(true)))/len(true)
 print('floor',floor,'acc',acc,'top5',top5,'sec',time.time()-t0,flush=True)
 if best is None or acc>best[0]:best=(acc,floor,S)
# combine best with teacher matrix
z=np.load('/tmp/msw100-validation-score-matrices.npz',allow_pickle=True);St=z['St']
S=best[2];res=[]
for w in np.linspace(0,1,21):
 Zs=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9);Z=(1-w)*Zs+w*Zt
 pred=np.argmin(Z,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(Z[i])[:5]] for i in range(len(true)))/len(true);res.append((acc,top5,w))
print('best combo',sorted(res,reverse=True)[:6],flush=True)
np.savez('/tmp/msw100-speech-var-ez-validation.npz',S=S,labs=np.array(labs),true=np.array(true),floor=best[1])
