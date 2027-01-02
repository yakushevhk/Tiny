# Acoustically refined forced alignment inside teacher token intervals.
# Unlike the earlier uniform phone slicing control, each BPE piece interval is partitioned
# by explicit finite-state Gaussian Viterbi alignment constrained to the canonical phones.
import sys,json,pickle,time
from pathlib import Path
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from build_fleurs_phone_rules import load_entries,piece_groups,allocate

def basekey(phones,u):
 p=phones[u];l="<w>" if u==0 else phones[u-1];r="</w>" if u+1==len(phones) else phones[u+1];return l+"|"+p+"|"+r
from numba import njit

TRACE=Path('/tmp/tiny-fleurs-teacher-traces-upstream/beam1/fulltrain')
OUT='/tmp/fleurs-upstream-acoustic-aligned-triphone-frames-r2.pkl'
MODEL='/tmp/triphone-gaussian-acoustic-aligned16-r1.pkl'
ENTRIES={}
G={}

def ctx6(base):
 pad=np.pad(base,((6,6),(0,0)),mode='edge');return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(base))],axis=0).astype(np.float32)

@njit(cache=True)
def classcost(z,mu,ivar,logn,weights,k):
 best=1e100
 for q in range(mu.shape[1]):
  c=0.0
  for d in range(z.shape[0]):
   x=z[d]-mu[k,q,d];c+=x*x*ivar[k,q,d]+logn[k,q,d]
  total=0.5*c-weights[k,q]
  if total<best:best=total
 return best
@njit(cache=True)
def mixedcost(z,seqtypes,k,mu,ivar,logn,weights,pmu,pivar,plogn,pw,typ):
 if typ==0:return classcost(z,mu,ivar,logn,weights,k)
 return classcost(z,pmu,pivar,plogn,pw,k)
@njit(cache=True)
def align_states(Z,seq,typ,mu,ivar,logn,weights,pmu,pivar,plogn,pw):
 # Exact ordered segmental Viterbi. Every selected state consumes at least one frame;
 # sequence construction compresses phases when the piece is too short.
 T=len(Z);m=len(seq);INF=1e90
 P=np.full((m,T),INF);bp=np.zeros((m,T),dtype=np.int8)
 if typ[0]==0:P[0,0]=classcost(Z[0],mu,ivar,logn,weights,seq[0])
 else:P[0,0]=classcost(Z[0],pmu,pivar,plogn,pw,seq[0])
 for t in range(1,T):
  if typ[0]==0:ec=classcost(Z[t],mu,ivar,logn,weights,seq[0])
  else:ec=classcost(Z[t],pmu,pivar,plogn,pw,seq[0])
  P[0,t]=P[0,t-1]+ec
  lim=m
  if t+1<m:lim=t+1
  for u in range(1,lim):
   if typ[u]==0:ec=classcost(Z[t],mu,ivar,logn,weights,seq[u])
   else:ec=classcost(Z[t],pmu,pivar,plogn,pw,seq[u])
   a=P[u,t-1];b=P[u-1,t-1]
   if a<=b:P[u,t]=a+ec;bp[u,t]=0
   else:P[u,t]=b+ec;bp[u,t]=1
 labels=np.full(T,-1,dtype=np.int32)
 if P[m-1,T-1]>=INF/2:return labels
 t=T-1;u=m-1
 while t>=0 and u>=0:
  labels[t]=u
  b=bp[u,t]
  if u==0:
   t-=1
   if t>=0:u=0
   continue
  if b==0:t-=1
  else:u-=1;t-=1
 # Frames before the first explicit transition belong to state zero.
 for t in range(T):
  if labels[t]<0:labels[t]=0
  else:break
 return labels

def choose(n,k):
 if k>=n:return list(range(n))
 return sorted(set(int(round(x)) for x in np.linspace(0,n-1,k)))

def setup():
 model=pickle.load(open(MODEL,'rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-filler-mix16-adapttrain.pkl','rb'))
 var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
 G['mu']=model['mu'].astype(np.float32);G['ivar']=(1/var).astype(np.float32);G['logn']=np.log(var).astype(np.float32);G['weights']=model['weights'].astype(np.float32)
 pvar=np.maximum(pmf['var'].astype(np.float32),1e-5);G['pmu']=pmf['mu'].astype(np.float32);G['pivar']=(1/pvar).astype(np.float32);G['plogn']=np.log(pvar).astype(np.float32);G['pw']=pmf['weights'].astype(np.float32)
 G['nph']=model['nphases'];G['ni']={k:i for i,k in enumerate(model['names'])};G['pnames']=pmf['names'];G['pni']={k:i for i,k in enumerate(pmf['names'])}

def piece_sequence(phones,arr,positions,T):
 # Returns scoring classes/types plus exact output class names for selected states.
 nph=G['nph'];ni=G['ni'];pnames=G['pnames'];pni=G['pni']
 full=[]
 for pj,ph in enumerate(arr):
  gu=positions[pj];bk=basekey(phones,gu);pc=nph.get(bk,3);full.append((bk,pc))
 # Budget roughly half the observed frames to states. Otherwise nearly every state
 # occupies the one-frame minimum and the alignment degenerates back toward uniform slicing.
 maxpc=max(x[1] for x in full);budget=max(len(full),T//2);per=1
 for cand in range(maxpc,0,-1):
  if sum(len(choose(pc,cand)) for pc in [x[1] for x in full])<=budget:
   per=cand;break
 seq=[];typ=[];outnames=[]
 for bk,pc in full:
  qs=choose(pc,per);keys=[bk+'#p'+str(q) for q in qs]
  if all(k in ni for k in keys):
   for k in keys:seq.append(ni[k]);typ.append(0);outnames.append(k)
  else:
   center=bk.split('|')[1];pkeys=sorted([k for k in pnames if k.startswith(center+'#p')],key=lambda x:int(x.rsplit('#p',1)[1]));qs2=choose(len(pkeys),len(keys));sel=[pkeys[q] for q in qs2 if q<len(pkeys)]
   # Score with the same number of phone-backoff states and retain exact output labels one-to-one.
   keys=keys[:len(sel)]
   for z,k in enumerate(sel):seq.append(pni[k]);typ.append(1);outnames.append(keys[z])
 return seq,typ,outnames

def extract_row(r):
 entries=ENTRIES
 try:
  x=json.load(open(r['prefix']+'.final.json'));ev=[z for z in x.get('forced_events',[]) if not z.get('blank')];pieces=[z.get('piece','') for z in ev];groups=piece_groups(pieces);orth=[''.join(p.replace('▁','') for p in pieces[a:b]).casefold() for a,b in groups];words=r['normalized_text'].split()
  if len(words)!=len(orth) or any(a!=b for a,b in zip(words,orth)):return ({},{'id':r['id'],'error':'word-mismatch'})
  base,trim_a,trim_b=B.uv_detail(readwav(r['path']),'uv','cep-energy',trim_rel=0.02,trim_pad=6);Z=ctx6(base)
  piece_segments=[];prev=0
  for e in ev:end=int(e['frame'])+1;piece_segments.append((prev,end));prev=end
  out={};used_frames=used_pieces=0;skipped=0
  for wi,(ga,gb) in enumerate(groups):
   word=words[wi]
   if word not in entries:continue
   phones=[p.casefold() for p in entries[word]];groupspec=allocate(phones,pieces[ga:gb])
   if len(groupspec)!=gb-ga:continue
   piece_phone_positions={};pos=0;ok=True
   for grp in groupspec:
    arr=grp.split();piece_phone_positions[len(piece_phone_positions)]=list(range(pos,pos+len(arr)));pos+=len(arr)
   if pos!=len(phones):continue
   for pi,grp in enumerate(groupspec):
    arr=grp.split()
    if not arr:continue
    ea,eb=piece_segments[ga+pi];fa=max(0,int(round(ea*4-14-trim_a)));fb=min(len(Z),max(fa+2,int(round(eb*4-14-trim_a))))
    Zi=Z[fa:fb]
    if len(Zi)<3:skipped+=1;continue
    seq,typ,outnames=piece_sequence(phones,arr,piece_phone_positions[pi],len(Zi))
    if not seq or len(seq)>len(Zi):skipped+=1;continue
    labels=align_states(Zi,np.array(seq,dtype=np.int64),np.array(typ,dtype=np.int64),G['mu'],G['ivar'],G['logn'],G['weights'],G['pmu'],G['pivar'],G['plogn'],G['pw'])
    if labels[0]<0:skipped+=1;continue
    for u,name in enumerate(outnames):
     ix=np.nonzero(labels==u)[0]
     if len(ix):
      aa=int(ix[0]);bb=int(ix[-1])+1;out.setdefault(name,[]).append(Zi[aa:bb].copy());used_frames+=bb-aa
    used_pieces+=1
  out={k:np.concatenate(v,axis=0).astype(np.float32) for k,v in out.items()}
  return out,{'id':r['id'],'speaker_id':r['speaker_id'],'used_pieces':used_pieces,'used_frames':used_frames,'skipped_pieces':skipped}
 except Exception as e:return ({},{'id':r.get('id','?'),'error':repr(e)})

def main():
 t=time.time();setup();rows=[json.loads(x) for x in open(TRACE/'index.jsonl')];reserved=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-upstream-rejection-speakers.json'))['reserve_speakers']);rows=[r for r in rows if r.get('speaker_id') not in reserved];entries=load_entries();print('rows',len(rows),'acoustic alignment model',MODEL,flush=True)
 global ENTRIES;ENTRIES=entries
 with Pool(8) as p:results=p.map(extract_row,rows,chunksize=2)
 classframes={};diag=[]
 for cf,d in results:
  diag.append(d)
  for k,v in cf.items():classframes.setdefault(k,[]).append(v)
 packed={k:np.concatenate(v,axis=0).astype(np.float32) for k,v in classframes.items() if sum(len(x) for x in v)>=3}
 obj={'format':'tiny-fleurs-acoustic-aligned-triphone-frames-v1','classframes':packed,'diagnostics':diag,'provenance':{'trace':str(TRACE),'rows':len(rows),'method':'explicit Gaussian Viterbi alignment inside teacher BPE intervals; round2 initialized from round1 acoustically aligned model; reserve speakers excluded','license':'CC-BY-4.0','teacher':'offline instrumented TinyASR forced alignment only; no runtime dependency','initial_model':MODEL}}
 pickle.dump(obj,open(OUT,'wb'))
 print(json.dumps({'out':OUT,'sec':time.time()-t,'classes':len(packed),'frames':sum(len(v) for v in packed.values()),'rows_ok':sum('error' not in d for d in diag),'rows_error':sum('error' in d for d in diag),'bytes':Path(OUT).stat().st_size},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
