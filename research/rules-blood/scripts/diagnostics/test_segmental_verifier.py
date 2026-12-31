# Explicit segmental local verifier: all start/end boundaries, strict word chain,
# filler outside, duration prior inside. Research diagnostic only.
import sys,json,pickle,numpy as np,os
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
exec(open('/tmp/eval_sparse_beam_grid.py').read().split('lm=dict(')[0])
from test_continuous_unigram_beam import build_lexicon
from build_fleurs_phone_rules import load_entries
from numba import njit

@njit(cache=True)
def ccost(x,mu,ivar,logn,weights,k):
 best=1e30
 for q in range(mu.shape[1]):
  d=x-mu[k,q];sc=weights[k,q]-0.5*np.sum(logn[k,q]+d*d*ivar[k,q])
  if -sc<best:best=-sc
 return best
@njit(cache=True)
def scanseg(Z,seq,typ,mu,ivar,logn,weights,pmu,pivar,plogn,pw,fcs,bpen,dmean,dstd,dpen):
 T=len(Z);m=len(seq);INF=1e20
 fp=np.zeros(T+1)
 for t in range(T):fp[t+1]=fp[t]+fcs[t]
 total=fp[T];best=-1e30;ba=0;bb=0;bdur=0
 E=np.empty((T,m))
 for t in range(T):
  for u in range(m):E[t,u]=(ccost(Z[t],mu,ivar,logn,weights,seq[u]) if typ[u]==0 else ccost(Z[t],pmu,pivar,plogn,pw,seq[u])+bpen)
 for a in range(T):
  P=np.full(m,INF)
  P[0]=E[a,0]
  for t in range(a,T):
   if t>a:
    ne=np.empty(m)
    ne[0]=P[0]+E[t,0]
    for u in range(1,m):
     x=P[u]+E[t,u]
     y=P[u-1]+E[t,u]
     ne[u]=x if x<y else y
    P=ne
   dur=t-a+1
   outside=fp[a]+(total-fp[t+1])
   cost=outside+P[m-1]
   z=(dur-dmean)/dstd
   cost+=dpen*z*z
   score=total-cost
   if score>best:best=score;ba=a;bb=t;bdur=dur
 return np.array([best,float(ba),float(bb),float(bdur)])

def loadall():
 model=pickle.load(open('/tmp/triphone-gaussian-blanksplit22-16-adapttrain.pkl','rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-blanksplit22-mix16.pkl','rb'));var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
 a=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32))
 fm=pickle.load(open('/tmp/fleurs-lowenergy-filler-robust22-kmeans16.pkl','rb'))
 return model,pmf,a,fm

def fill(Z,fm):
 fv=np.maximum(fm['variances'],1e-5);fmu=fm['means'].astype(np.float32);fivar=(1/fv).astype(np.float32);flogn=np.log(fv).astype(np.float32);flogw=fm['log_weights'].astype(np.float32);out=[]
 for x in Z:
  vals=[]
  for q in range(len(fmu)):
   d=x-fmu[q];vals.append(float(flogw[q]-0.5*np.sum(flogn[q]+d*d*fivar[q])))
  out.append(-max(vals))
 return np.array(out,np.float32)

def phonecosts(Z,pmu,pivar,plogn,pw,perframe):
 out=np.empty(len(Z),dtype=np.float32)
 for i,x in enumerate(Z):
  best=1e30
  for k in range(pmu.shape[0]):
   c=ccost(x,pmu,pivar,plogn,pw,k)
   if c<best:best=c
  out[i]=best+perframe
 return out

def durstats(entries,w):
 st=pickle.load(open('/tmp/fleurs-phone-duration-stats-blanksplit22.pkl','rb'))['phones'];ms=[];vs=[];gm=np.mean([v['mean'] for v in st.values()]);gs=np.mean([v['std'] for v in st.values()])
 for ph in [x.casefold() for x in entries[w]]:
  z=st.get(ph);ms.append(z['mean'] if z else gm);vs.append((z['std'] if z else gs)**2)
 return sum(ms),(sum(vs)**.5)+3.0

def main():
 model,pmf,a,fm=loadall();mu,ivar,logn,weights,pmu,pivar,plogn,pw=a;entries=load_entries();neighbors=pickle.load(open(os.environ.get('ANTI','/tmp/antilexicon-neighbors-msw100-v4.pkl'),'rb'))['neighbors']
 rows={json.loads(x)['id']:json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation'}
 refs={'ru-0011-1516':[('этому',123,151),('всем',247,263)],'ru-0006-1587':[('этом',181,197),('было',261,277)],'ru-0003-1615':[('что',294,310)],'ru-0007-1618':[('есть',127,135)]}
 bpen=float(os.environ.get('BPEN','20'));dpen=float(os.environ.get('DPEN','3'))
 for rid,rr in refs.items():
  Z,ta=feat_ta(rows[rid]);ff=fill(Z,fm);print('ROW',rid)
  for word,aa,bb in rr:
   cand=[word]+[z['word'] for z in neighbors.get(word,[]) if z['word'] in entries];cand=list(dict.fromkeys(cand))[:int(os.environ.get("NCAND","96"))]
   lex=build_lexicon(cand,entries,model,pmf,per=2);lo=max(0,aa-15);hi=min(len(Z),bb+16);zz=Z[lo:hi];
   if os.environ.get("BG","sil")=="phone":fcs=phonecosts(zz,pmu,pivar,plogn,pw,float(os.environ.get("PHFR","1.4")))
   else:fcs=ff[lo:hi]
   out=[]
   for ci,w in enumerate(cand):
    ids=np.where(lex['wid']==ci)[0]
    if not len(ids):continue
    dm,ds=durstats(entries,w);res=scanseg(zz,lex['cls'][ids].astype(np.int64),lex['typ'][ids].astype(np.int64),mu,ivar,logn,weights,pmu,pivar,plogn,pw,fcs,bpen,dm,ds,dpen)
    out.append((float(res[0]),w,int(res[1]+lo),int(res[2]+lo),int(res[3])))
   out.sort(reverse=True);rank=next((i+1 for i,z in enumerate(out) if z[1]==word),999);print(word,aa,bb,'rank',rank,'top',[(w,round(s,1),sa,sb,du) for s,w,sa,sb,du in out[:10]])
if __name__=='__main__':main()
