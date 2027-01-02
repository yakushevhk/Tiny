# LM/context-aware broad antiword competition diagnostic.
# Unlike global LM acceptance bonuses, this compares competing explanations in the
# same local decoded context: scan_score - beta*(left-bigram + right-bigram cost).
import pickle,glob,json,os,collections,numpy as np
TAG=os.environ.get('OUTTAG','broad20test');BTAG=os.environ.get('BEAMTAG','full20idx')
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
lm=np.load('/tmp/ruwiki-sparse-lm-top20000-alpha3.npz',allow_pickle=True)
vocab=[str(x) for x in lm['vocab'].tolist()];vi={w:i for i,w in enumerate(vocab)}
pmf=pickle.load(open('/tmp/fleurs-phone-backoff-blanksplit22-mix16.pkl','rb'));vocab2=vocab+['<ph_'+p+'>' for p in pmf['phones']]
ep=lm['edge_prev'];en=lm['edge_next'];ecost=lm['edge_cost'];la=np.log(float(lm['alpha']))
V=len(vocab);pairmap={(int(ep[i])*V+int(en[i])):float(ecost[i]) for i in range(len(ep))}
def paircost(a,b):
 if a not in vi or b not in vi:return 25.0
 ia,ib=vi[a],vi[b];x=pairmap.get(ia*V+ib)
 if x is not None:return x
 return float(lm['rowconst'][ia]-la-np.log(lm['up'][ib]))
def ov(a,b,c,d):return max(0,min(b,d)-max(a,c)+1)/max(1,min(b-a+1,d-c+1))
rows=[]
for p in sorted(glob.glob(f'/tmp/lattice-{TAG}-[0-9]*.pkl')):
 ii=int(p.rsplit('-',1)[1].split('.')[0]);rr=pickle.load(open(p,'rb'))
 bp=glob.glob(f'/tmp/beam-config-{BTAG}{ii}-*.pkl')
 if not bp:continue
 beam=pickle.load(open(bp[0],'rb'));bev=[]
 for w,a,b in beam['events']:
  ww=vocab2[w]
  if not ww.startswith('<ph_'):bev.append((ww,a,b))
 for z in rr:
  z['ii']=ii
  if z['word'] not in targets:continue
  # If the recall beam emitted this same target nearby, use its immediate
  # sequence neighbors even when scan boundaries overlap them slightly. The
  # target identity itself is not used as context; only neighboring path words.
  seqpos=None
  for k,q in enumerate(bev):
   if q[0]==z['word'] and abs(q[1]-z['start'])<=12:
    seqpos=k;break
  if seqpos is not None:
   left=bev[seqpos-1] if seqpos>0 else None
   right=bev[seqpos+1] if seqpos+1<len(bev) else None
  else:
   nonov=[q for q in bev if ov(z['start'],z['finish'],q[1],q[2])<0.2]
   lefts=[q for q in nonov if q[2]<=z['start']+3]
   rights=[q for q in nonov if q[1]>=z['finish']-3]
   left=max(lefts,key=lambda q:q[2],default=None);right=min(rights,key=lambda q:q[1],default=None)
  z['left']=left[0] if left else '<bos>';z['right']=right[0] if right else '<eos>'
  z['lmcost']=(paircost(z['left'],z['word']) if left else 0.0)+(paircost(z['word'],z['right']) if right else 0.0)
  comp=[]
  for q in rr:
   if q['word'] in targets:continue
   if ov(z['start'],z['finish'],q['start'],q['finish'])>=0.5:
    # context for antiword uses the same nearest non-overlapping decoded words
    nonovq=[x for x in bev if ov(q['start'],q['finish'],x[1],x[2])<0.2]
    lq=[x for x in nonovq if x[2]<=q['start']+3];rq=[x for x in nonovq if x[1]>=q['finish']-3]
    lf=max(lq,key=lambda x:x[2],default=None);rt=min(rq,key=lambda x:x[1],default=None)
    lc=(paircost(lf[0],q['word']) if lf else 0.0)+(paircost(q['word'],rt[0]) if rt else 0.0)
    if seqpos is not None:
     lf=left;rt=right
     lc=(paircost(lf[0],q['word']) if lf else 0.0)+(paircost(q['word'],rt[0]) if rt else 0.0)
    qq=dict(q);qq['lmcost']=lc;qq['left']=lf[0] if lf else '<bos>';qq['right']=rt[0] if rt else '<eos>'
    comp.append(qq)
  z['comp']=comp
  rows.append(z)
print('target candidates',len(rows),'strictgood',sum(z['good'] for z in rows))
for beta in [0,1,2,3]:
 for mar in [-10,0,10,20]:
  acc=[];tp=fp=0
  for z in rows:
   comp=z['comp']
   if comp:
    anti=max(comp,key=lambda q:q['score']-beta*q['lmcost'])
    zm=z['score']-beta*z['lmcost'];am=anti['score']-beta*anti['lmcost'];mg=zm-am
   else:anti=None;mg=999.0
   if z['score']>=0 and mg>=mar:
    acc.append((z,anti,mg));tp+=bool(z['good']);fp+=not z['good']
  print('cfg beta',beta,'mar',mar,'n',len(acc),'tpfp',tp,fp)
print('examples')
for z in sorted(rows,key=lambda q:(q['ii'],q['start']))[:200]:
 comp=z['comp'];anti=max(comp,key=lambda q:q['score']-2*q['lmcost'],default=None)
 if z['good'] or (anti and z['score']>5):
  print(z['ii'],z['word'],'good',z['good'],'scan',round(z['score'],1),'lm',round(z['lmcost'],1),'ctx',z['left'],z['right'],'anti',anti['word'] if anti else None,round(anti['score'],1) if anti else '',round(anti['lmcost'],1) if anti else '', 'actx',(anti['left'],anti['right']) if anti else '')
pickle.dump(rows,open(f'/tmp/lattice-{TAG}-targetlmcomp.pkl','wb'))
