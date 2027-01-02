# Extract explicit phone occupancy durations from round-2 acoustically refined
# forced alignments. Unlike TDT token spans, these durations are backtraced from
# finite-state Gaussian Viterbi paths inside teacher BPE intervals.
import sys,json,pickle,time
from pathlib import Path
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from build_fleurs_phone_rules import load_entries,piece_groups,allocate
# Reuse the exact round-2 feature/model/alignment implementation.
src=open('/tmp/extract_fleurs_acoustic_aligned_frames_r2.py').read()
prefix=src.split('def piece_sequence')[0].replace('@njit(cache=True)','@njit(cache=False)')
exec(prefix)
TRACE=Path('/tmp/tiny-fleurs-teacher-traces-upstream/beam1/fulltrain')
ENTRIES={}

def piece_sequence_dur(phones,arr,positions,T):
 nph=G['nph'];ni=G['ni'];pnames=G['pnames'];pni=G['pni']
 full=[]
 for pj,ph in enumerate(arr):
  gu=positions[pj];bk=basekey(phones,gu);pc=nph.get(bk,3);full.append((bk,pc,gu))
 maxpc=max(x[1] for x in full);budget=max(len(full),T//2);per=1
 for cand in range(maxpc,0,-1):
  if sum(len(choose(pc,cand)) for pc in [x[1] for x in full])<=budget:per=cand;break
 seq=[];typ=[];phonepos=[]
 for bk,pc,gu in full:
  qs=choose(pc,per);keys=[bk+'#p'+str(q) for q in qs]
  if all(k in ni for k in keys):
   for k in keys:seq.append(ni[k]);typ.append(0);phonepos.append(gu)
  else:
   center=bk.split('|')[1];pkeys=sorted([k for k in pnames if k.startswith(center+'#p')],key=lambda x:int(x.rsplit('#p',1)[1]));qs2=choose(len(pkeys),len(keys));sel=[pkeys[q] for q in qs2 if q<len(pkeys)]
   for z,k in enumerate(sel):seq.append(pni[k]);typ.append(1);phonepos.append(gu)
 return seq,typ,phonepos

def extract_row(r):
 entries=ENTRIES
 try:
  x=json.load(open(r['prefix']+'.final.json'));ev=[z for z in x.get('forced_events',[]) if not z.get('blank')];pieces=[z.get('piece','') for z in ev];groups=piece_groups(pieces);orth=[''.join(p.replace('▁','') for p in pieces[a:b]).casefold() for a,b in groups];words=r['normalized_text'].split()
  if len(words)!=len(orth) or any(a!=b for a,b in zip(words,orth)):return ({},{'id':r['id'],'error':'word-mismatch'})
  base,trim_a,trim_b=B.uv_detail(readwav(r['path']),'uv','cep-energy',trim_rel=0.02,trim_pad=6);Z=ctx6(base)
  piece_segments=[];prev=0
  for e in ev:end=int(e['frame'])+1;piece_segments.append((prev,end));prev=end
  durs={};used=skipped=0
  for wi,(ga,gb) in enumerate(groups):
   word=words[wi]
   if word not in entries:continue
   phones=[p.casefold() for p in entries[word]];groupspec=allocate(phones,pieces[ga:gb])
   if len(groupspec)!=gb-ga:continue
   positions=[];pos=0
   for grp in groupspec:
    arr=grp.split();positions.append(list(range(pos,pos+len(arr))));pos+=len(arr)
   if pos!=len(phones):continue
   for pi,grp in enumerate(groupspec):
    arr=grp.split()
    if not arr:continue
    ea,eb=piece_segments[ga+pi];fa=max(0,int(round(ea*4-14-trim_a)));fb=min(len(Z),max(fa+2,int(round(eb*4-14-trim_a))))
    Zi=Z[fa:fb]
    if len(Zi)<3:skipped+=1;continue
    seq,typ,phonepos=piece_sequence_dur(phones,arr,positions[pi],len(Zi))
    if not seq or len(seq)>len(Zi):skipped+=1;continue
    labels=align_states(Zi,np.array(seq,dtype=np.int64),np.array(typ,dtype=np.int64),G['mu'],G['ivar'],G['logn'],G['weights'],G['pmu'],G['pivar'],G['plogn'],G['pw'])
    if labels[0]<0:skipped+=1;continue
    dd={}
    for uu in labels:
     if uu>=0:gu=phonepos[int(uu)];dd[gu]=dd.get(gu,0)+1
    for gu,du in dd.items():
     ph=phones[gu]
     if du>0:durs.setdefault(ph,[]).append(int(du))
    used+=1
  return durs,{'id':r['id'],'speaker_id':r['speaker_id'],'used_pieces':used,'skipped_pieces':skipped}
 except Exception as e:return ({},{'id':r.get('id','?'),'error':repr(e)})

def main():
 t=time.time();setup();rows=[json.loads(x) for x in open(TRACE/'index.jsonl')];reserved=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-upstream-rejection-speakers.json'))['reserve_speakers']);rows=[r for r in rows if r.get('speaker_id') not in reserved]
 global ENTRIES;ENTRIES=load_entries();print('rows',len(rows),flush=True)
 with Pool(8) as p:results=p.map(extract_row,rows,chunksize=2)
 vals={};diag=[]
 for dd,d in results:
  diag.append(d)
  for ph,zz in dd.items():vals.setdefault(ph,[]).extend(zz)
 stats={}
 for ph,zz in sorted(vals.items()):
  a=np.array(zz,dtype=np.float32);stats[ph]={'count':len(zz),'mean':float(a.mean()),'std':float(a.std()),'q10':float(np.quantile(a,.1)),'q50':float(np.quantile(a,.5)),'q90':float(np.quantile(a,.9)),'min':int(a.min()),'max':int(a.max()),'values':[int(x) for x in zz[:1000]]}
 obj={'format':'tiny-fleurs-acoustic-aligned-phone-durations-r2-v1','phones':stats,'diagnostics':diag,'license':'CC-BY-4.0','provenance':'round2 explicit Gaussian Viterbi durations inside offline teacher BPE intervals; no neural inference in runtime'}
 pickle.dump(obj,open('/tmp/fleurs-phone-durations-acoustic-aligned-r2.pkl','wb'))
 print(json.dumps({'phones':len(stats),'rows_ok':sum('error' not in d for d in diag),'rows_error':sum('error' in d for d in diag),'sec':time.time()-t},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
