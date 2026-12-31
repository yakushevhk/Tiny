# Teacher-guided continuous Russian triphone-phase frame extraction.
# Offline research supervision only. Segmentation is forced-transition alignment plus
# uniform phone/phase allocation, explicitly noisy and never used as a runtime fallback.
import sys,json,pickle,re,time
from pathlib import Path
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from build_fleurs_phone_rules import load_entries,piece_groups,allocate
TRACE=Path('/tmp/tiny-fleurs-teacher-traces-upstream/beam1/fulltrain')
OUT='/tmp/fleurs-upstream-expanded-triphone-frames-ctx6-adapttrain.pkl'
model=pickle.load(open('/tmp/msw100-triphone-gaussian-correcttrim-ctx6-mix8.pkl','rb'))
nph=model['nphases'];valid_names=set(model['names'])
# Unseen continuous triphones use the modal phase count of their center phone in the base inventory.
import collections
_pd=collections.defaultdict(list)
for _k in valid_names:
 _b=_k.rsplit('#p',1)[0];_parts=_b.split('|')
 if len(_parts)==3:_pd[_parts[1]].append(nph.get(_b,3))
phone_default_nph={p:int(round(sorted(v)[len(v)//2])) for p,v in _pd.items()}
def basekey(phones,u):
 p=phones[u];l='<w>' if u==0 else phones[u-1];r='</w>' if u+1==len(phones) else phones[u+1];return l+'|'+p+'|'+r
def ctx6(base):
 pad=np.pad(base,((6,6),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(base))],axis=0).astype(np.float32)
ENTRIES={}
def extract_row(r):
 entries=ENTRIES
 try:
  fp=Path(r['prefix']+'.final.json')
  if not fp.exists():return ({},{'id':r['id'],'error':'no-final'})
  x=json.load(open(fp));ev=[z for z in x.get('forced_events',[]) if not z.get('blank')];pieces=[z.get('piece','') for z in ev];groups=piece_groups(pieces);orth=[''.join(p.replace('▁','') for p in pieces[a:b]).casefold() for a,b in groups];words=r['normalized_text'].split()
  if len(words)!=len(orth) or any(a!=b for a,b in zip(words,orth)):return ({},{'id':r['id'],'error':'word-mismatch'})
  pcm=readwav(r['path']);base,trim_a,trim_b=B.uv_detail(pcm,'uv','cep-energy',trim_rel=0.02,trim_pad=6);Z=ctx6(base)
  # Forced transition end positions are coarse but monotone; map 25Hz encoder positions
  # to 100Hz DSP frames using the same experimentally validated -14 frame offset.
  piece_segments=[];prev=0
  for e in ev:
   end=int(e['frame'])+1;piece_segments.append((prev,end));prev=end
  out={};used_words=0;used_phones=0;used_frames=0;missing_words=[]
  for wi,(ga,gb) in enumerate(groups):
   word=words[wi]
   if word not in entries:missing_words.append(word);continue
   phones=[p.casefold() for p in entries[word]]
   groupspec=allocate(phones,pieces[ga:gb])
   if len(groupspec)!=gb-ga:continue
   # Flatten per-piece phone groups while retaining piece ownership for interval allocation.
   global_phone_positions=[];piece_phone_positions={}
   pos=0
   for pi,grp in enumerate(groupspec):
    arr=grp.split()
    inds=list(range(pos,pos+len(arr)));piece_phone_positions[pi]=inds;global_phone_positions.extend(arr);pos+=len(arr)
   if pos!=len(phones):
    # Allocation is supposed to preserve all phones exactly; skip inconsistent rows rather than inventing labels.
    continue
   used_words+=1
   for pi,grp in enumerate(groupspec):
    arr=grp.split()
    if not arr:continue
    ea,eb=piece_segments[ga+pi]
    fa=int(round(ea*4-14-trim_a));fb=int(round(eb*4-14-trim_a));fa=max(0,min(len(Z)-1,fa));fb=max(fa+1,min(len(Z),fb))
    # Uniformly divide the piece interval among its allocated phones, then each phone into adaptive phases.
    bounds=np.linspace(fa,fb,len(arr)+1)
    for pj,ph in enumerate(arr):
     gu=piece_phone_positions[pi][pj];bk=basekey(phones,gu);pc=nph.get(bk,phone_default_nph.get(ph,3))
     pa=int(round(bounds[pj]));pb=int(round(bounds[pj+1]));pb=max(pa+1,pb)
     qb=np.linspace(pa,pb,pc+1)
     for q in range(pc):
      qa=int(round(qb[q]));qbb=int(round(qb[q+1]));qbb=max(qa+1,qbb)
      name=bk+'#p'+str(q)
      qbb=min(qbb,len(Z))
      if qbb>qa:
       out.setdefault(name,[]).append(Z[qa:qbb].copy());used_frames+=qbb-qa
     used_phones+=1
  out={k:np.concatenate(v,axis=0).astype(np.float32) for k,v in out.items()}
  return out,{'id':r['id'],'speaker_id':r['speaker_id'],'words':len(words),'used_words':used_words,'used_phones':used_phones,'used_frames':used_frames,'missing_words':missing_words[:10]}
 except Exception as e:
  return ({},{'id':r.get('id','?'),'error':repr(e)})
if __name__=='__main__':
 t=time.time();rows=[json.loads(x) for x in open(TRACE/'index.jsonl')];reserved=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-upstream-rejection-speakers.json'))['reserve_speakers']);rows=[r for r in rows if r.get('speaker_id') not in reserved];entries=load_entries();print('rows',len(rows),'entries',len(entries),'excluding reserve speakers',len(reserved),flush=True)
 ENTRIES=entries
 with Pool(8) as p:results=p.map(extract_row,rows,chunksize=3)
 classframes={};diag=[]
 for cf,d in results:
  diag.append(d)
  for k,v in cf.items():classframes.setdefault(k,[]).append(v)
 # Store as compact float32 arrays.
 packed={k:np.concatenate(v,axis=0).astype(np.float32) for k,v in classframes.items() if sum(len(x) for x in v)>=3}
 obj={'format':'tiny-fleurs-upstream-expanded-triphone-frames-ctx6-v1','classframes':packed,'diagnostics':diag,'provenance':{'trace':str(TRACE),'rows':len(rows),'excluded_rejection_speakers':'sorted speaker index mod5=0','method':'forced transition intervals, -14 encoder-to-DSP frame offset, uniform phone and adaptive phase allocation','license':'CC-BY-4.0','teacher':'offline instrumented TinyASR forced alignment only; no runtime dependency','base_nphases_from':'/tmp/msw100-triphone-gaussian-correcttrim-ctx6-mix8.pkl','expanded_inventory':'unseen triphones use center-phone modal phase counts'}}
 pickle.dump(obj,open(OUT,'wb'))
 print(json.dumps({'out':OUT,'adapttrain_only':True,'sec':time.time()-t,'classes':len(packed),'frames':sum(len(v) for v in packed.values()),'rows_ok':sum('error' not in d for d in diag),'rows_error':sum('error' in d for d in diag),'median_row_frames':float(np.median([d.get('used_frames',0) for d in diag])),'bytes':Path(OUT).stat().st_size},ensure_ascii=False),flush=True)
