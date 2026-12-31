# Strict segmental decoding of dense triphone-phase posterior ceiling.
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from numba import njit,prange
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');train=[x for x in rows if x['split']=='train'];val=[x for x in rows if x['split']=='validation'];tp=pickle.load(open('/tmp/msw100-mfa-uniform-phone-targets.pkl','rb'));pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'];model=pickle.load(open('/tmp/msw100-symbolic-mfa-adtriphase-uniform-allframe-model.pkl','rb'));names=model['names'];ni={k:i for i,k in enumerate(names)};byid={x['id']:x for x in train}
def rowdata(rid):
 x=byid[rid];phones=[p.casefold() for p in pron[x['label']]['phones']];pos=tp['postargets'][rid];bypos={}
 for f,u in pos.items():bypos.setdefault(u,[]).append(f)
 return phones,pos,{u:sorted(v) for u,v in bypos.items()}
def basekey(phones,u):
 p=phones[u];l='<w>' if u==0 else phones[u-1];r='</w>' if u+1==len(phones) else phones[u+1];return l+'|'+p+'|'+r
rawd={}
for x in train:
 phones,pos,bypos=rowdata(x['id'])
 for u,arr in bypos.items():rawd.setdefault(basekey(phones,u),[]).append(len(arr))
nph={k:max(1,min(5,int(round(float(np.median(v))/2.5)))) for k,v in rawd.items()}
def seqfor(lab):
 phones=[p.casefold() for p in pron[lab]['phones']];out=[]
 for u,p in enumerate(phones):
  bk=basekey(phones,u)
  for q in range(nph.get(bk,1)):out.append(ni.get(bk+'#p'+str(q),0))
 return out
def basefor(x):return B.uv_detail(readwav(x['path']),'uv','cep-energy')[0]
def addwin(base,f,past=10,future=10):
 pad=np.pad(base,((past,future),(0,0)),mode='edge');cc=max(0,min(len(base)-1,f))+past
 return pad[cc-past:cc+future+1].reshape(-1)
def posterior(x):
 base=basefor(x);W=np.array([addwin(base,f) for f in range(len(base))],dtype=np.float32);xs=model['scaler'];xp=model['input_pca'];poly=model['poly'];Q=poly.transform(xp.transform(xs.transform(W))).astype(np.float64);Q=np.concatenate([Q,np.ones((len(W),1))],axis=1);return ((Q@model['coef']-model['mean'])/model['std']).astype(np.float32)
# duration stats per phase class
durs={i:[] for i in range(len(names))}
for x in train:
 phones,pos,bypos=rowdata(x['id'])
 for u,arr in bypos.items():
  bk=basekey(phones,u);pc=nph.get(bk,1)
  for q in range(pc):
   aa=int(round(len(arr)*q/pc));bb=int(round(len(arr)*(q+1)/pc));cls=ni.get(bk+'#p'+str(q),0)
   if cls in durs:durs[cls].append(max(1,bb-aa))
dmu=np.ones(len(names),dtype=np.float32)*2;dsd=np.ones(len(names),dtype=np.float32)
for c,v in durs.items():
 if v:dmu[c]=np.mean(v);dsd[c]=np.std(v)+0.65
@njit(cache=True)
def segone(z,seq,dmu,dsd,ldw):
 L=len(z);m=len(seq);dp=np.full((m+1,L+1),1e20);dp[0,0]=0.0;pref=np.zeros((m,L+1))
 for u in range(m):
  s=0.0
  for t in range(L):s+=z[t,seq[u]];pref[u,t+1]=s
 for u in range(1,m+1):
  uu=u-1;cl=seq[uu]
  for t in range(u,L+1):
   best=1e20
   for s in range(u-1,t):
    ln=t-s;em=pref[uu,t]-pref[uu,s];lc=(ln-dmu[cl])*(ln-dmu[cl])/(dsd[cl]*dsd[cl]);val=dp[u-1,s]+em+ldw*lc
    if val<best:best=val
   dp[u,t]=best
 return dp[m,L]/L
@njit(parallel=True,cache=True)
def evalseg(C,Cl,seqids,slens,starts,dmu,dsd,ldw):
 out=np.empty((len(Cl),len(slens)))
 for ii in prange(len(Cl)):
  z=C[ii,:Cl[ii]]
  for j in range(len(slens)):
   seq=seqids[starts[j]:starts[j]+slens[j]];out[ii,j]=segone(z,seq,dmu,dsd,ldw)
 return out
Zs=[posterior(x) for x in val];labs=sorted(pron);seqs=[seqfor(x) for x in labs];starts=np.zeros(len(seqs),dtype=np.int64);flat=[]
for j,s in enumerate(seqs):starts[j]=len(flat);flat.extend(s)
seqids=np.array(flat,dtype=np.int64);slens=np.array([len(x) for x in seqs],dtype=np.int64);true=np.array([x['label'] for x in val]);ix=np.array([labs.index(x) for x in true])
for temp in [0.5,1.0,2.0]:
 maxl=max(len(z) for z in Zs);K=len(names);C=np.zeros((len(Zs),maxl,K),dtype=np.float32);Cl=np.array([len(z) for z in Zs],dtype=np.int64)
 for i,z in enumerate(Zs):
  zz=z/temp;zz=zz-zz.max(1,keepdims=True);p=np.exp(zz);p=p/p.sum(1,keepdims=True);C[i,:len(z)]=-np.log(p+1e-8)
 for ldw in [0.0,0.1,0.5]:
  t=time.time();S=evalseg(C,Cl,seqids,slens,starts,dmu,dsd,ldw);acc=np.mean(np.argmin(S,1)==ix);top5=np.mean([ix[i] in np.argsort(S[i])[:5] for i in range(len(S))]);print('posterior segmental temp',temp,'ldw',ldw,'validation',acc,'top5',top5,'sec',time.time()-t,flush=True)
  if temp==1.0 and ldw==0.1:np.savez('/tmp/msw100-symbolic-adtriphase-posterior-segmental-validation.npz',S=S,labs=np.array(labs),true=true)
