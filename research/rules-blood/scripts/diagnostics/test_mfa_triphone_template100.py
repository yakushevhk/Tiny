# Explicit compositional triphone-phase acoustic templates (no frame classifier).
# Central cep-energy frames are recovered from the fixed context cache; each class prototype is a deterministic resampled mean.
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav,resample_feature
from dtw_numba import dtw_matrix,pack
fc=pickle.load(open('/tmp/msw100-flux-frame-cache.pkl','rb'));tp=pickle.load(open('/tmp/msw100-mfa-uniform-phone-targets.pkl','rb'));rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');train=[x for x in rows if x['split']=='train'];byid={x['id']:x for x in train};art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));segbyid={r['id']:r for r in art['provenance']['used_rows']};pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'];phases=3
order=[]
for x in rows:
 if x['split']!='train' or x['id'] not in segbyid:continue
 for key,fa,fb in segbyid[x['id']]['segments']:
  for f in range(fa,fb):order.append((x['id'],f))
assert len(order)==len(fc['yt'])
def rowdata(rid):
 x=byid[rid];phones=[p.casefold() for p in pron[x['label']]['phones']];pos=tp['postargets'][rid];bypos={}
 for f,u in pos.items():bypos.setdefault(u,[]).append(f)
 return phones,pos,{u:sorted(v) for u,v in bypos.items()}
def basekey(phones,u):
 p=phones[u];l='<w>' if u==0 else phones[u-1];r='</w>' if u+1==len(phones) else phones[u+1];return l+'|'+p+'|'+r
def triphase_key(phones,u,q):return basekey(phones,u)+'#p'+str(q)
def ci_key(phones,u,q):return phones[u]+'#p'+str(q)
# collect central-frame sequences for exact class instances in frame-cache order
seqs={};ciseqs={};cur={}
# faster row-major grouping: iterate rows, then construct index spans by matching order count
pos=0
for x in train:
 rid=x['id'];phones,posmap,bypos=rowdata(rid);inv={f:u for f,u in posmap.items()};lo=min(inv);hi=max(inv)+1;n=hi-lo
 central=fc['X'][pos:pos+n,:].astype(np.float32).reshape(n,21,15)[:,10,:];pos+=n
 for u,arr in sorted(bypos.items()):
  arr=sorted(arr);relmax=max(1,len(arr))
  # contiguous phase runs
  lastq=None;st=0
  items=[]
  for z,f in enumerate(arr):
   q=min(phases-1,int(((f-arr[0])/relmax)*phases))
   if q!=lastq:
    if lastq is not None:items.append((lastq,arr[st:z]))
    lastq=q;st=z
  items.append((lastq,arr[st:]))
  for q,fs in items:
   ii=[f-lo for f in fs];feat=central[ii]
   if len(feat)>=1:
    seqs.setdefault(triphase_key(phones,u,q),[]).append(feat)
    ciseqs.setdefault(ci_key(phones,u,q),[]).append(feat)
print('endpos',pos,'expected',len(order),'tri classes',len(seqs),flush=True)
def proto(entries,cientries=None):
 out={}
 for k,xs in entries.items():
  ln=max(1,int(round(np.median([len(x) for x in xs]))));cap=xs[:5000]
  rs=[resample_feature(x,ln) if len(x)!=ln else x for x in cap]
  out[k]=np.mean(rs,axis=0).astype(np.float32)
 return out
protos=proto(seqs);ciprotos=proto(ciseqs);print('protos built',len(protos),'ci',len(ciprotos),flush=True)
# fallback exact triphase -> ci phase -> silence-ish zero is never used
def getp(k,phones,u,q):
 if k in protos:return protos[k]
 ck=ci_key(phones,u,q)
 if ck in ciprotos:return ciprotos[ck]
 return np.zeros((1,15),dtype=np.float32)
templates=[];labs=[]
for lab in sorted(pron):
 phones=[p.casefold() for p in pron[lab]['phones']];parts=[]
 for u,p in enumerate(phones):
  for q in range(phases):parts.append(getp(triphase_key(phones,u,q),phones,u,q))
 templates.append({'label':lab,'frames':np.concatenate(parts,axis=0)});labs.append(lab)
def basefor(x):return B.uv_detail(readwav(x['path']),'uv','cep-energy')[0]
val=[x for x in rows if x['split']=='validation'];feats=[basefor(x) for x in val];X,L=pack(feats);T,TL=pack([x['frames'] for x in templates],maxlen=180);t0=time.time();D=dtw_matrix(X,L,T,TL);pred=np.argmin(D,1);true=np.array([x['label'] for x in val]);labix=np.array([labs.index(x) for x in true]);acc=np.mean(pred==labix);top5=np.mean([labix[i] in np.argsort(D[i])[:5] for i in range(len(D))]);print('explicit triphone-template validation',acc,'top5',top5,'sec',time.time()-t0,flush=True);np.savez('/tmp/msw100-explicit-triphone-template-validation.npz',S=D,labs=np.array(labs),true=true)
pickle.dump({'format':'explicit-triphone-phase-templates-v1','templates':templates,'unit_prototypes':{k:v.tolist() for k,v in protos.items()},'ci_unit_prototypes':{k:v.tolist() for k,v in ciprotos.items()}},open('/tmp/msw100-explicit-triphone-templates.pkl','wb'))
