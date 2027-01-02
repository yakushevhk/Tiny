import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
import build_msw_teacher_rules as TM
import build_msw_speech_rules as SM
from build_rule_artifacts import readwav,dba
from dtw_numba import dtw_matrix,pack
B.uv_detail=TM.uv_detail_loose_energy
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
byid={x['id']:x for x in rows}
pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))
art=json.load(open('/tmp/rules-msw100-train80-teacher-compositional.json'))
used=art['provenance']['used_rows']
VOW=set('a e ɛ i ɪ o u ʊ ɨ ə ɐ ье йа'.split())
def weight(ph):return 1.5 if ph in VOW else 1.0
def flux(base):
 out=np.zeros(len(base))
 if len(base)>2:
  d=base[2:]-base[:-2];out[1:-1]=np.sqrt((d*d).sum(1))
 return out
def subdivide(base,fa,fb,phones):
 n=len(phones);L=fb-fa
 if n<=1 or L<n*2:return [(fa,fb,phones)]
 weights=np.array([weight(x) for x in phones]);raw=np.cumsum(weights)/weights.sum()*L
 bounds=[]
 for k in range(1,n):
  est=fa+raw[k-1]
  lo=fa+2*k if not bounds else bounds[-1]+2
  hi=fb-2*(n-k)
  cen=int(round(est));wl=max(lo,cen-3);wh=min(hi,cen+3)
  if wl>wh:q=max(lo,min(hi,cen))
  else:
   fl=flux(base);q=max(range(wl,wh+1),key=lambda z:fl[z])
  bounds.append(q)
 out=[];pos=fa
 for k,b in enumerate(bounds+ [fb]):
  if b-pos>=1:out.append((pos,b,[phones[len(out)]]))
  pos=b
 # fallback if pathological
 if len(out)!=n:
  edges=np.linspace(fa,fb,n+1).round().astype(int);out=[]
  for k in range(n):
   if edges[k+1]-edges[k]>=1:out.append((int(edges[k]),int(edges[k+1]),[phones[k]]))
 return out
# Extract fine phone units. Context mode none first.
units={};rowcount=0;multi=0
cache={}
t0=time.time()
for u in used:
 row=byid[u['id']];pcm=readwav(row['path']);base,a,b=TM.uv_detail_loose_energy(pcm)
 pieces=u['pieces'];groups=B.phone_groups_for_pieces(row['text'],pieces,pron)
 wordphones=pron['lexicon'][row['text']]['phones']
 # reconstruct fine sequence across pieces; groups partition word phones in order
 finekeys=[]
 rowsegs=[]
 phonepos=0
 for pi,(piece,seg) in enumerate(zip(pieces,u['segments'])):
  key,fa,fb=seg;group=groups[pi].split()
  for s,e,phs in subdivide(base,fa,fb,group):
   for ph in phs:
    # individual phone; context-independent first
    feat=base[s:e]
    if len(feat)>=2:
     units.setdefault(ph.casefold(),[]).append({'frames':feat,'row':row['id']})
     finekeys.append(ph.casefold())
     rowsegs.append((s,e,ph))
  phonepos+=len(group)
 if len(finekeys)==len(wordphones):rowcount+=1
 else:multi+=1
print('extracted rows',rowcount,'bad',multi,'units',len(units),'seconds',time.time()-t0)
# prototypes: DBA variable len
protos={}
for k,xs in sorted(units.items()):
 seq=[z['frames'] for z in xs];protos[k]=dba(seq,iters=3) if len(seq)>1 else seq[0]
 print('unit',k,len(seq),'len',len(protos[k])) if len(protos)<8 else None
# compose all labels individual phones
templates=[]
for lab,x in sorted(pron['lexicon'].items()):
 frames=np.concatenate([protos[p.casefold()] for p in x['phones']],axis=0)
 templates.append({'label':lab,'frames':frames})
# eval validation
ids=[i for i,x in enumerate(rows) if x['split']=='validation']
feats=[]
for i in ids:feats.append(B.with_delta(TM.uv_detail_loose_energy(readwav(rows[i]['path']))[0],'cep-energy'))
X,L=pack(feats);T,TL=pack([x['frames'] for x in templates],maxlen=180);D=dtw_matrix(X,L,T,TL)
labs=[x['label'] for x in templates];pred=np.argmin(D,axis=1)
correct=sum(rows[i]['label']==labs[j] for i,j in zip(ids,pred))
print('validation finephone-ci',correct,correct/len(ids),'seconds',time.time()-t0)
# compare per worst labels
for lab in ['как','это','эту','который','уже','без','что','эта','этот','был','была','было']:
 zz=[k for k,i in enumerate(ids) if rows[i]['label']==lab]
 print(lab,sum(rows[ids[k]]['label']==labs[pred[k]] for k in zz),'of',len(zz),[labs[pred[k]] for k in zz])
# save D
np.savez('/tmp/msw100-finephone-ci-validation.npz',D=D,labs=np.array(labs),true=np.array([rows[i]['label'] for i in ids]),ids=np.array([rows[i]['id'] for i in ids]))
