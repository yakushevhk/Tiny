# Teacher/flux-piece-anchored proportional MFA phone segmentation control.
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');train=[x for x in rows if x['split']=='train'];art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));segbyid={r['id']:r for r in art['provenance']['used_rows']};pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))
def phone_weight(p):
 if p.endswith('ː'):return 1.9
 if p in {'a','e','i','o','u','ɨ','ə','ɐ','ɪ','ʊ','ɛ','æ'}:return 1.55
 if p in {'ʂ','ʐ','ɕ','ç','x','f','s','sʲ','z','zʲ','s̪','z̪'}:return 1.25
 return 1.0
t0=time.time();targets={};postargets={};fallback=0
for x in train:
 r=segbyid[x['id']];pieces=r['pieces'];groups=B.phone_groups_for_pieces(x['label'],pieces,pron);allphones=[p.casefold() for p in pron['lexicon'][x['label']]['phones']];out={};posout={};posbase=0;ok=len(groups)==len(pieces)
 if ok:
  for pi,(piece,group,(key,fa,fb)) in enumerate(zip(pieces,groups,r['segments'])):
   phs=group.split();n=len(phs);L=fb-fa
   if n<=0 or L<n:ok=False;break
   weights=np.array([phone_weight(p) for p in phs]);edges=np.rint(np.concatenate([[0],np.cumsum(weights)/weights.sum()*L])).astype(int);edges[0]=0;edges[-1]=L
   for i in range(1,n):edges[i]=max(edges[i],edges[i-1]+1)
   for i in range(n-1,0,-1):edges[i]=min(edges[i],edges[i+1]-1)
   for u,p in enumerate(phs):
    for f in range(fa+edges[u],fa+edges[u+1]):out[f]=p.casefold();posout[f]=posbase+u
   posbase+=n
 if not ok or posbase!=len(allphones):
  # fallback whole-word proportional
  fallback+=1;out={};posout={};fa=min(z[1] for z in r['segments']);fb=max(z[2] for z in r['segments']);phones=allphones;n=len(phones);L=fb-fa;weights=np.array([phone_weight(p) for p in phones]);edges=np.rint(np.concatenate([[0],np.cumsum(weights)/weights.sum()*L])).astype(int);edges[0]=0;edges[-1]=L
  for i in range(1,n):edges[i]=max(edges[i],edges[i-1]+1)
  for i in range(n-1,0,-1):edges[i]=min(edges[i],edges[i+1]-1)
  for u,p in enumerate(phones):
   for f in range(fa+edges[u],fa+edges[u+1]):out[f]=p;posout[f]=u
 targets[x['id']]=out;postargets[x['id']]=posout
pickle.dump({'targets':targets,'postargets':postargets,'stats':{'ok':len(targets),'fallback':fallback}},open('/tmp/msw100-mfa-pieceanchored-phone-targets.pkl','wb'))
print('pieceanchored rows',len(targets),'fallback',fallback,'sec',time.time()-t0)
