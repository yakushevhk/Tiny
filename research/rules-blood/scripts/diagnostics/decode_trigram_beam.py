# Approximate second-order explicit trigram lattice decoder.
# Research diagnostic: beam-pruned exact lexical finite-state decoding, no neural inference.
import pickle,os,sys,json,collections,math,numpy as np
ii=int(os.environ.get('TRIIDX','1'));TAG=os.environ.get('OUTTAG','ascmorph')
rr=pickle.load(open(f'/tmp/lattice-{TAG}-{ii}.pkl','rb'))
uni=pickle.load(open('/tmp/ruwiki-uni-fixed.pkl','rb'));bi=pickle.load(open('/tmp/ruwiki-bi-fixed.pkl','rb'));tri=pickle.load(open('/tmp/ruwiki-tri-fixed.pkl','rb'))
try:prevc=collections.Counter(pickle.load(open('/tmp/ruwiki-bi-prev-fixed.pkl','rb')))
except Exception:
 prevc=collections.Counter()
 for (a,b),v in bi.items():prevc[a]+=v
N=sum(uni.values());V=len(uni)+1;ALPHA=float(os.environ.get('ALPHA','3'));TRIALPHA=float(os.environ.get('TRIALPHA','10'))
def ucost(w):return -math.log((uni.get(w,0)+1)/(N+V))
def pcost(a,b):return -math.log((bi.get((a,b),0)+ALPHA*((uni.get(b,0)+1)/(N+V)))/(prevc.get(a,0)+ALPHA))
def pbi(b,c):return math.exp(-pcost(b,c))
def tcost(a,b,c):
 den=bi.get((a,b),0)+TRIALPHA
 num=tri.get((a,b,c),0)+TRIALPHA*pbi(b,c)
 return -math.log(num/den)
def ovlen(p,z):return max(0,min(p['finish'],z['finish'])-max(p['start'],z['start'])+1)
def overlap_frac(a,b):return ovlen(a,b)/max(1,min(a['finish']-a['start']+1,b['finish']-b['start']+1))
def dedup(rr,dl):
 rr=sorted(rr,key=lambda z:(z['word'],z['start'],z['finish']))
 out=[]
 for z in rr:
  z=dict(z);z['asc']=z['score']-dl*z['durz']
  for k,q in enumerate(out):
   if q['word']==z['word'] and overlap_frac(q,z)>float(os.environ.get('DEDUPOV','0.75')):
    if z['asc']>q['asc']:out[k]=z
    break
  else:out.append(z)
 return sorted(out,key=lambda z:(z['start'],z['finish'],-z['asc']))
def decode(rr,dl=2,beta=1,wip=0,minscore=0,maxov=12,ovp=1,width=50):
 cc=dedup([z for z in rr if z['score']>=minscore],dl);n=len(cc)
 states=[[] for _ in range(n)]
 for i,z in enumerate(cc):
  node=z['asc']-wip
  states[i].append((node-beta*ucost(z['word']),None,i,-1))
 # expansion in start order; keep best fixed-width set per current node
 for i,z in enumerate(cc):
  cand=list(states[i])
  node=z['asc']-wip
  for j in range(i):
   p=cc[j]
   if p['start']>=z['start']:continue
   ov=ovlen(p,z) if p['finish']>=z['start'] else 0
   if ov>maxov:continue
   if ov>0 and ov/max(1,min(p['finish']-p['start']+1,z['finish']-z['start']+1))>0.55:continue
   for st in states[j]:
    if st[3]<0:lc=pcost(p['word'],z['word'])
    else:lc=tcost(cc[st[3]]['word'],p['word'],z['word'])
    cand.append((st[0]+node-beta*lc-ovp*ov,st,i,j))
  # width-prune, but force diversity among immediate predecessors so one frequent
  # function-word predecessor cannot dominate every retained path.
  cand.sort(key=lambda q:-q[0]);out=[];cnt=collections.Counter()
  per=max(2,width//10)
  for st in cand:
   if cnt[st[3]]>=per:continue
   out.append(st);cnt[st[3]]+=1
   if len(out)>=width:break
  states[i]=out
 best=None
 for ss in states:
  for st in ss:
   if best is None or st[0]>best[0]:best=st
 path=[]
 while best is not None:
  sc,parent,cur,prev=best;path.append(cc[cur]);best=parent
 path.reverse();return path,(best if False else sc),cc,states
if __name__=='__main__':
 dl=float(os.environ.get('DL','2'));beta=float(os.environ.get('BETA','1'));wip=float(os.environ.get('WIP','0'));maxov=int(float(os.environ.get('MAXOV','12')));ovp=float(os.environ.get('OVP','1'));width=int(os.environ.get('WIDTH','50'))
 path,score,cc,states=decode(rr,dl,beta,wip,0,maxov,ovp,width)
 print('TRIROW',ii,'score',score,'n',len(cc),'path',[(z['word'],z['start'],z['finish'],round(z['asc'],1)) for z in path])
 targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
 print('targets',[(z['word'],z['start'],z['finish'],z['good']) for z in path if z['word'] in targets])
 pickle.dump({'path':path,'score':score,'cc':cc},open(f'/tmp/tripath-{TAG}-{ii}.pkl','wb'))
