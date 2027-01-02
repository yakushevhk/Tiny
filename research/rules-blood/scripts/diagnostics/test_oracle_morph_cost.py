# Oracle hard-negative diagnostic: compare strict acoustic cost of the true morphological form
# against the closed-lexicon false form over identical teacher-aligned audio intervals.
import sys,json,pickle
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from build_fleurs_phone_rules import piece_groups,load_entries

def ctx6(base):
 pad=np.pad(base,((6,6),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(base))],axis=0).astype(np.float32)
@njit(cache=True)
def classcost(z,mu,ivar,logn,weights,k):
 best=1e100
 for q in range(mu.shape[1]):
  c=0.0
  for d in range(mu.shape[2]):
   x=z[d];diff=x-mu[k,q,d];c+=diff*diff*ivar[k,q,d]+logn[k,q,d]
  total=0.5*c-weights[k,q]
  if total<best:best=total
 return best
@njit(cache=True)
def strict_cost(Z,seq,mu,ivar,logn,weights):
 T=len(Z);m=len(seq);INF=1e90
 if T<m:return INF
 P=np.full((m,T),INF)
 P[0,0]=classcost(Z[0],mu,ivar,logn,weights,seq[0])
 for t in range(1,T):
  P[0,t]=P[0,t-1]+classcost(Z[t],mu,ivar,logn,weights,seq[0])
  lim=min(m,t+1)
  for u in range(1,lim):
   ec=classcost(Z[t],mu,ivar,logn,weights,seq[u])
   a=P[u,t-1];b=P[u-1,t-1]
   P[u,t]=ec+(a if a<b else b)
 return P[m-1,T-1]/T

def main():
 model=pickle.load(open('/tmp/msw100-triphone-gaussian-hybrid16-upstream-vf003-ctx6.pkl','rb'));names=model['names'];ni={k:i for i,k in enumerate(names)};nph=model['nphases']
 entries=load_entries()
 def seqword(word):
  phones=[p.casefold() for p in entries[word]];out=[];missing=[]
  for u,p in enumerate(phones):
   bk=('<w>' if u==0 else phones[u-1])+'|'+p+'|'+('</w>' if u+1==len(phones) else phones[u+1])
   for q in range(nph.get(bk,1)):
    key=bk+'#p'+str(q)
    if key in ni:out.append(ni[key])
    else:missing.append(key)
  return out,missing,phones
 mu=model['mu'];var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1;ivar=1/var;logn=np.log(var);weights=model['weights'].astype(np.float32)
 rows={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces-upstream/beam1/fulltrain/index.jsonl')}
 cases=[('ru-train-1071-8203911089094576870','международные','международного'),('ru-train-1071-7449552606538253237','международные','международного'),('ru-train-1062-7725476748991899716','область','области')]
 for rid,actual,hyp in cases:
  r=rows[rid];x=json.load(open(r['prefix']+'.final.json'));ev=[z for z in x.get('forced_events',[]) if not z.get('blank')];pieces=[z.get('piece','') for z in ev];groups=piece_groups(pieces);words=r['normalized_text'].split();wi=words.index(actual)
  base,ta,tb=B.uv_detail(readwav(r['path']),'uv','cep-energy',trim_rel=0.02,trim_pad=6);Z=ctx6(base);segs=[];prev=0
  for e in ev:segs.append((prev,int(e['frame'])+1));prev=int(e['frame'])+1
  ga,gb=groups[wi];ea=segs[ga][0];eb=segs[gb-1][1];fa=max(0,int(round(ea*4-14-ta)));fb=min(len(Z),max(fa+2,int(round(eb*4-14-ta))));Zi=Z[fa:fb]
  print('\n',rid,actual,'vs',hyp,'frames',fa,fb,'len',len(Zi),'text',r['normalized_text'][:100])
  for w in [actual,hyp]:
   seq,missing,phones=seqword(w);c=strict_cost(Zi,np.array(seq,dtype=np.int64),mu,ivar,logn,weights)
   print(w,'cost/frame',c,'states',len(seq),'missing',len(missing),'phones',phones,'missingex',missing[:2])
if __name__=='__main__':main()
