# Validation-only proper variable-duration diagonal-Gaussian segmental DP.
import sys,json,numpy as np,time,pickle
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
import build_teacher_rules as B
from build_rule_artifacts import readwav,dtw_path
from numba import njit,prange
B.uv_detail=TM.uv_detail_loose_energy
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
art=json.load(open('/tmp/rules-msw100-train80-teacher-compositional.json'));rawunits,lex0=pickle.load(open('/tmp/msw100-rawunits-cache.pkl','rb'))
t0=time.time();keys=[];labelseq={}
for x in art['lexicon']:
 seq=[]
 for key in x['unit_keys']:
  if key not in keys:keys.append(key)
  seq.append(keys.index(key))
 labelseq[x['label']]=seq
protos=[];vars=[];dm=[];ds=[]
# unit-shared variance aligned to DBA prototype, same as compositional variance experiment but retained per unit
trainfeats={}
for key in keys:
 proto=np.array(art['units'][key]['frames'],float);protos.append(proto)
 acc=np.zeros_like(proto);cnt=np.zeros(len(proto))+1e-9;lens=[]
 for item in rawunits[key]:
  f=item['frames'];lens.append(len(f));pi,pj,_=dtw_path(f,proto)
  for aa,bb in zip(pi,pj):acc[bb]+=(f[aa]-proto[bb])**2;cnt[bb]+=1
 var=acc/cnt[:,None];vars.append(var);lens=np.array(lens,float);dm.append(lens.mean());ds.append(lens.std()+1)
K=max(len(x) for x in protos);D=protos[0].shape[1];P=np.zeros((len(protos),K,D));V=np.ones((len(protos),K,D));PL=np.array([len(x) for x in protos])
for i,(x,v) in enumerate(zip(protos,vars)):P[i,:len(x)]=x;V[i,:len(x)]=v
dm=np.array(dm);ds=np.array(ds)
print('units ready sec',time.time()-t0,flush=True)
@njit(cache=True)
def unit_cost_gauss(frames,start,end,proto,var,klen,floor,logdet_weight):
 L=end-start
 if L<=0:return 1e9
 cost=0.0
 for k in range(klen):
  pos=k*(L-1)/(klen-1) if klen>1 else 0.0
  lo=int(np.floor(pos));hi=lo+1
  if hi>=L:hi=L-1
  frac=pos-lo;ss=0.0
  for d in range(frames.shape[1]):
   xv=frames[start+lo,d]*(1-frac)+frames[start+hi,d]*frac
   z=xv-proto[k,d];vv=var[k,d]+floor;ss+=z*z/vv+logdet_weight*np.log(vv)
  cost+=ss
 return cost/(2*klen*frames.shape[1])
@njit(cache=True)
def score_seq(frames,seq,P,V,PL,dm,ds,durweight,dev,floor,logdet_weight):
 T=len(frames);U=len(seq);dp=np.full((U+1,T+1),1e18);dp[0,0]=0.0
 for ui in range(1,U+1):
  ux=seq[ui-1];mean=dm[ux];sd=ds[ux];lo=int(np.floor(mean-dev*sd));hi=int(np.ceil(mean+dev*sd))+1
  if lo<1:lo=1
  for t in range(1,T+1):
   best=1e18;maxd=hi
   if maxd>t:maxd=t
   for dur in range(lo,maxd+1):
    p=t-dur;prev=dp[ui-1,p]
    if prev<1e17:
     c=unit_cost_gauss(frames,p,t,P[ux],V[ux],PL[ux],floor,logdet_weight);dz=(dur-mean)/sd;tot=prev+c+durweight*dz*dz
     if tot<best:best=tot
   dp[ui,t]=best
 return dp[U,T]/U
@njit(parallel=True,cache=True)
def eval_scores(X,XL,SEQ,SL,P,V,PL,dm,ds,durweight,dev,floor,logdet_weight):
 out=np.empty((len(XL),len(SL)))
 for ri in prange(len(XL)):
  f=X[ri,:XL[ri]]
  for li in range(len(SL)):out[ri,li]=score_seq(f,SEQ[li,:SL[li]],P,V,PL,dm,ds,durweight,dev,floor,logdet_weight)
 return out
validx=[i for i,x in enumerate(rows) if x['split']=='validation'];feats=[]
for i in validx:feats.append(B.with_delta(B.uv_detail(readwav(rows[i]['path']),'uv','cep-energy')[0],'cep-energy'))
maxT=max(len(x) for x in feats);D=feats[0].shape[1];X=np.zeros((len(feats),maxT,D));XL=np.array([len(x) for x in feats])
for i,x in enumerate(feats):X[i,:len(x)]=x
labs=sorted(labelseq);maxU=max(len(labelseq[x]) for x in labs);SEQ=np.zeros((len(labs),maxU),dtype=np.int64);SL=np.array([len(labelseq[x]) for x in labs])
for i,x in enumerate(labs):SEQ[i,:len(labelseq[x])]=labelseq[x]
true=[rows[i]['label'] for i in validx]
best=None
for floor in [1.0,.7,.3,.1]:
 for ldw in [0,1.0]:
  S=eval_scores(X,XL,SEQ,SL,P,V,PL,dm,ds,.1,2.0,floor,ldw);pred=np.argmin(S,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(S[i])[:5]] for i in range(len(true)))/len(true)
  print('floor',floor,'ldw',ldw,'acc',acc,'top5',top5,'sec',time.time()-t0,flush=True)
  if best is None or acc>best[0]:best=(acc,floor,ldw,S)
print('best',best[:3],flush=True);np.savez('/tmp/msw100-variable-gaussian-segmental-validation.npz',S=best[3],labs=np.array(labs),true=np.array(true),floor=best[1],ldw=best[2])
# fusion sweep
sp=np.load('/tmp/msw100-speech-var-ez-validation.npz',allow_pickle=True);te=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);Ss=sp['S'];St=te['S'];S=best[3]
res=[]
for ws in [.5,.6,.7,.8]:
 for wt in [.1,.2,.3]:
  for wg in [.05,.1,.2,.4]:
   Zs=(Ss-Ss.mean(1,keepdims=True))/(Ss.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9);Zg=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9)
   Z=ws*Zs+wt*Zt+wg*Zg;pred=np.argmin(Z,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);res.append((acc,ws,wt,wg))
print('fusion best',sorted(res,reverse=True)[:8],flush=True)
