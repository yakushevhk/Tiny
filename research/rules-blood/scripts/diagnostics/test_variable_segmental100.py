# Core validation experiment: proper variable-duration segmental DP with teacher-derived DBA unit prototypes.
# Unlike canonical fixed-length reranking, this evaluates the actual compositional recognizer form.
import sys,json,numpy as np,time,pickle
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from numba import njit,prange
B.uv_detail=TM.uv_detail_loose_energy
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
art=json.load(open('/tmp/rules-msw100-train80-teacher-compositional.json'));rawunits,lex0=pickle.load(open('/tmp/msw100-rawunits-cache.pkl','rb'))
t0=time.time()
# unit table in lexicon order of first appearance
keys=[];labelseq={}
for x in art['lexicon']:
 seq=[]
 for key in x['unit_keys']:
  if key not in keys:keys.append(key)
  seq.append(keys.index(key))
 labelseq[x['label']]=seq
protos=[];dm=[];ds=[]
for key in keys:
 protos.append(np.array(art['units'][key]['frames'],float))
 lens=np.array([len(z['frames']) for z in rawunits[key]],float);dm.append(lens.mean());ds.append(lens.std()+1.0)
# pad prototypes
K=max(len(x) for x in protos);D=protos[0].shape[1];P=np.zeros((len(protos),K,D));PL=np.array([len(x) for x in protos])
for i,x in enumerate(protos):P[i,:len(x)]=x
dm=np.array(dm);ds=np.array(ds)
print('units',len(keys),'maxK',K,'sec',time.time()-t0,flush=True)
@njit(cache=True)
def unit_cost(frames,start,end,proto,klen):
 L=end-start
 if L<=0:return 1e9
 cost=0.0
 for k in range(klen):
  if klen>1:pos=k*(L-1)/(klen-1)
  else:pos=0.0
  lo=int(np.floor(pos));hi=lo+1
  if hi>=L:hi=L-1
  frac=pos-lo
  ss=0.0
  for d in range(frames.shape[1]):
   xv=frames[start+lo,d]*(1-frac)+frames[start+hi,d]*frac
   z=xv-proto[k,d];ss+=z*z
  cost+=ss
 return cost/(klen*frames.shape[1])
@njit(cache=True)
def score_seq(frames,seq,P,PL,dm,ds,durweight,dev):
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
     c=unit_cost(frames,p,t,P[ux],PL[ux]);dz=(dur-mean)/sd;tot=prev+c+durweight*dz*dz
     if tot<best:best=tot
   dp[ui,t]=best
 return dp[U,T]/U
@njit(parallel=True,cache=True)
def eval_scores(featsarr,flen,seqarr,seqlen,P,PL,dm,ds,durweight,dev):
 out=np.empty((len(flen),len(seqlen)))
 for ri in prange(len(flen)):
  f=featsarr[ri,:flen[ri]]
  for li in range(len(seqlen)):
   out[ri,li]=score_seq(f,seqarr[li,:seqlen[li]],P,PL,dm,ds,durweight,dev)
 return out
validx=[i for i,x in enumerate(rows) if x['split']=='validation']
feats=[]
for i in validx:feats.append(B.with_delta(B.uv_detail(readwav(rows[i]['path']),'uv','cep-energy')[0],'cep-energy'))
# pack
maxT=max(len(x) for x in feats);D=feats[0].shape[1];X=np.zeros((len(feats),maxT,D));XL=np.array([len(x) for x in feats])
for i,x in enumerate(feats):X[i,:len(x)]=x
labs=sorted(labelseq);maxU=max(len(labelseq[x]) for x in labs);SEQ=np.zeros((len(labs),maxU),dtype=np.int64);SL=np.array([len(labelseq[x]) for x in labs])
for i,x in enumerate(labs):SEQ[i,:len(labelseq[x])]=labelseq[x]
true=[rows[i]['label'] for i in validx]
for dw in [0,.1,.3,1.0]:
 for dev in [2.0,3.0]:
  S=eval_scores(X,XL,SEQ,SL,P,PL,dm,ds,dw,dev);pred=np.argmin(S,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(S[i])[:5]] for i in range(len(true)))/len(true)
  print('dw',dw,'dev',dev,'acc',acc,'top5',top5,'sec',time.time()-t0,flush=True)
  if dw==.3 and dev==2.0:np.savez('/tmp/msw100-variable-segmental-validation.npz',S=S,labs=np.array(labs),true=np.array(true))
# oracle combination ranks with speech/teacher matrices
try:
 z=np.load('/tmp/msw100-variable-segmental-validation.npz',allow_pickle=True);S=z['S']
 sp=np.load('/tmp/msw100-speech-var-ez-validation.npz',allow_pickle=True);te=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True)
 Ss=sp['S'];St=te['S']
 res=[]
 for ws in [.5,.6,.7,.8]:
  for wt in [.1,.2,.3]:
   for wg in [.1,.2,.4,.8]:
    Zs=(Ss-Ss.mean(1,keepdims=True))/(Ss.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9);Zg=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9)
    Z=ws*Zs+wt*Zt+wg*Zg;pred=np.argmin(Z,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);res.append((acc,ws,wt,wg))
 print('fusion best',sorted(res,reverse=True)[:8],flush=True)
except Exception as e:print('fusion skip',e)
