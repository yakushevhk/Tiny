import sys,pickle,numpy as np,os,collections
sys.path.insert(0,'/tmp')

def load_lm():
 lm=dict(np.load('/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz',allow_pickle=True))
 vocab=list(map(str,lm['vocab']));idx={w:i for i,w in enumerate(vocab)}
 edge={(int(p),int(n)):float(c) for p,n,c in zip(lm['edge_prev'],lm['edge_next'],lm['edge_cost'])}
 return lm,idx,edge

def transition_cost(lm,idx,edge,prev,w):
 wi=idx.get(w,-1)
 if wi<0:return 16.0
 if prev is None:return float(lm['unigram'][wi])
 pi=idx.get(prev,-1)
 if pi<0:return float(lm['unigram'][wi])
 ec=edge.get((pi,wi))
 if ec is not None:return ec
 return float(lm['rowconst'][pi]-np.log(float(lm['alpha']))-np.log(float(lm['up'][wi])))

def decode(reslat,phi=1.0,wip=3.0,beta=0.2,maxlen=100):
 lm,idx,edge=load_lm();T=max(c['b'] for c in reslat['candidates'])+1
 speech=reslat.get('speech')
 if speech is None or len(speech)<T:speech=np.ones(T,dtype=np.float32)
 # deduplicate and drop pathological lengths
 amap={}
 for c in reslat['candidates']:
  if c['b']-c['a']+1>maxlen or not np.isfinite(c['residual']):continue
  key=(c['w'],c['a'],c['b'])
  if key not in amap or c['residual']<amap[key]['residual']:amap[key]=c
 arcs=sorted(amap.values(),key=lambda c:(c['a'],c['b']))
 bystart=collections.defaultdict(list)
 for i,c in enumerate(arcs):bystart[c['a']].append(i)
 words=sorted(set(c['w'] for c in arcs));wi={w:i+1 for i,w in enumerate(words)};V=len(words)+1
 trm=np.full((V,V),16.0,dtype=np.float32)
 for nl,w in enumerate(words,1):
  trm[0,nl]=transition_cost(lm,idx,edge,None,w)
  for l,prev in enumerate(words,1):trm[l,nl]=transition_cost(lm,idx,edge,prev,w)
 INF=1e18;dp=np.full((T+1,V),INF,dtype=np.float64);pp=np.full((T+1,V),-1,dtype=np.int32);pl=np.full((T+1,V),-1,dtype=np.int32);pa=np.full((T+1,V),-1,dtype=np.int32)
 dp[0,0]=0.0
 for pos in range(T+1):
  # filler frame advance; word context is retained across short unexplained spans
  if pos<T:
   vals=dp[pos,:]+phi*(0.05+0.95*float(speech[pos]))
   mask=vals<dp[pos+1,:]
   dp[pos+1,mask]=vals[mask];pp[pos+1,mask]=pos;pl[pos+1,mask]=np.arange(V,dtype=np.int32)[mask];pa[pos+1,mask]=-1
  if pos>=T:continue
  for ai in bystart.get(pos,[]):
   c=arcs[ai];end=c['b']+1;nl=wi[c['w']]
   if end>T:continue
   vals=dp[pos,:]+c['residual']+wip+beta*trm[:,nl]
   l=int(np.argmin(vals));nv=float(vals[l])
   if nv<dp[end,nl]:dp[end,nl]=nv;pp[end,nl]=pos;pl[end,nl]=l;pa[end,nl]=ai
 bestl=int(np.argmin(dp[T]));best=float(dp[T,bestl]);events=[];pos=T;l=bestl;fill=0
 while pos>0 and l>=0:
  ppos=int(pp[pos,l]);plast=int(pl[pos,l]);ai=int(pa[pos,l])
  if ppos<0:break
  if ai>=0:
   c=arcs[ai];events.append((c['w'],c['a'],c['b'],c['residual']))
  else:fill+=pos-ppos
  pos=ppos;l=plast
 events.reverse()
 return {'score':best,'events':events,'filler_frames':fill,'narcs':len(arcs),'T':T}

def main(sel=0,tag='g2pms'):
 x=pickle.load(open(f'/tmp/reslat-{sel}-{tag}.pkl','rb'))
 print('SEL',sel,'candidates',len(x['candidates']))
 for phi in [0.7,0.9,1.1]:
  for beta in [0.0,0.2,0.5]:
   z=decode(x,phi=phi,wip=3.0,beta=beta)
   print('phi',phi,'beta',beta,'score',round(z['score'],1),'fill',z['filler_frames'],'events',[(w,a,b,round(r,1)) for w,a,b,r in z['events']])
if __name__=='__main__':
 for a in sys.argv[1:] or ['0']:main(int(a))
