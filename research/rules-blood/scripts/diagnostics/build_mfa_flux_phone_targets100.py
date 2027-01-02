# Explicit spectral-flux-adjusted proportional phone segmentation.
# No hidden states: tests whether deterministic DSP boundaries improve compositional supervision.
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');train=[x for x in rows if x['split']=='train'];art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));segbyid={r['id']:r for r in art['provenance']['used_rows']};pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'];fc=pickle.load(open('/tmp/msw100-flux-frame-cache.pkl','rb'))
def phone_weight(p):
 if p.endswith('ː'):return 1.9
 if p in {'a','e','i','o','u','ɨ','ə','ɐ','ɪ','ʊ','ɛ','æ'}:return 1.55
 if p in {'ʂ','ʐ','ɕ','ç','x','f','s','sʲ','z','zʲ','s̪','z̪'}:return 1.25
 return 1.0
# reconstruct row spans in frame-cache order
spans={};pos=0
for x in train:
 r=segbyid[x['id']];n=sum(fb-fa for k,fa,fb in r['segments']);spans[x['id']]=(pos,pos+n);pos+=n
assert pos==len(fc['yt'])
t0=time.time();targets={};postargets={}
for x in train:
 r=segbyid[x['id']];phones=[p.casefold() for p in pron[x['label']]['phones']];nph=len(phones);st,en=spans[x['id']];nn=en-st;central=fc['X'][st:en].astype(np.float32).reshape(nn,21,15)[:,10,:]
 # cache frames omit any leading frames before first segment; artifact intervals are normally contiguous from first fa
 firstfa=min(z[1] for z in r['segments']);L=nn;weights=np.array([phone_weight(p) for p in phones]);edges=np.rint(np.concatenate([[0],np.cumsum(weights)/weights.sum()*L])).astype(int);edges[0]=0;edges[-1]=L
 for i in range(1,nph):edges[i]=max(edges[i],edges[i-1]+1)
 for i in range(nph-1,0,-1):edges[i]=min(edges[i],edges[i+1]-1)
 if len(central)>2:
  d=central[2:]-central[:-2];fl=np.zeros(len(central));fl[1:-1]=np.sqrt((d*d).sum(1));
  # light smoothing; boundaries move at most two frames toward local spectral change peaks
  fl=np.convolve(fl,np.ones(3)/3,mode='same')
  ne=edges.copy()
  for u in range(1,nph):
   lo=ne[u-1]+1;hi=(ne[u+1]-1 if u+1<len(ne) else L);c=int(ne[u]);wl=max(lo,c-2);wh=min(hi,c+2)
   if wl<=wh:ne[u]=max(range(wl,wh+1),key=lambda z:fl[z])
  if all(ne[i]<ne[i+1] for i in range(nph)):edges=ne
 out={};posout={}
 for u,p in enumerate(phones):
  for q in range(edges[u],edges[u+1]):
   f=firstfa+q;out[f]=p;posout[f]=u
 targets[x['id']]=out;postargets[x['id']]=posout
pickle.dump({'targets':targets,'postargets':postargets,'stats':{'ok':len(targets)}},open('/tmp/msw100-mfa-flux-phone-targets.pkl','wb'))
print('flux rows',len(targets),'sec',time.time()-t0)
