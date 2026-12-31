# Evaluate licensed Wikipedia n-gram context on the already-computed acoustic oracle rows.
import sys,pickle,collections,math
import numpy as np
sys.path.insert(0,'/tmp')
rows=pickle.load(open('/tmp/lm-full-acoustic-rows.pkl','rb'))
x=pickle.load(open('/tmp/ruwiki-ngrams-10g.pkl','rb'));uni=collections.Counter(x['uni']);bi=collections.Counter(x['bi']);prevc=collections.Counter()
for (a,b),v in bi.items():prevc[a]+=v
N=sum(uni.values());V=len(uni)+1
def lp_cond(w,prev,alpha):return math.log((bi[(prev,w)]+alpha*((uni[w]+1)/(N+V)))/(prevc[prev]+alpha))
def lm(word,prev,nxt,alpha,mode):
 v=0.0
 if mode in ('left','both') and prev!='<s>':v+=lp_cond(word,prev,alpha)
 if mode in ('right','both') and nxt!='</s>':v+=lp_cond(nxt,word,alpha)
 if mode=='unigram':v+=math.log((uni[word]+1)/(N+V))
 return -v
print('n',len(rows),'tokens',N,'vocab',len(uni),flush=True)
for mode in ['unigram','left','right','both']:
 best=[]
 for alpha in [0.3,1,3]:
  for beta in [0,1,2,3,5,10]:
   wins=[];med=[]
   for r in rows:
    scores={w:c+beta*lm(w,r['prev'],r['next'],alpha,mode) for w,c in r['costs'].items()};target=r['word'];bb=min(v for k,v in scores.items() if k!=target);wins.append(scores[target]<=bb);med.append(scores[target]-bb)
   q=(float(np.mean(wins)),float(np.median(med)))
   if beta==0:base=q
   elif q[0]>=0.70:best.append((q[0],q[1],alpha,beta))
 print(mode,'base',base,'best',sorted(best,reverse=True)[:5],flush=True)
