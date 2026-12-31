# Extract teacher/acoustic phone-duration statistics from continuous upstream FLEURS.
# Uses the same robust trim, hidden/spectral refinement, and high-energy blank splitting
# as blanksplit22, but stores only explicit duration counts/means rather than frame tensors.
import sys,json,pickle,time
from pathlib import Path
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import extract_fleurs_blanksplit22_frames as X
from build_fleurs_phone_rules import load_entries,piece_groups,allocate
from build_rule_artifacts import readwav

def extract_duration_row(r):
 entries=X.ENTRIES
 try:
  x=json.load(open(r['prefix']+'.final.json'));ev=[z for z in x.get('forced_events',[]) if not z.get('blank')];pieces=[z.get('piece','') for z in ev];groups=piece_groups(pieces);orth=[''.join(p.replace('▁','') for p in pieces[a:b]).casefold() for a,b in groups];words=r['normalized_text'].split()
  if len(words)!=len(orth) or any(a!=b for a,b in zip(words,orth)):return ({},{'id':r['id'],'error':'word-mismatch'})
  base,trim_a,trim_b=X.uv_detail_robust(readwav(r['path']));Zlen=len(base)
  d=base[2:]-base[:-2];sf=np.sqrt((d*d).sum(axis=1));sf=np.pad(sf,(1,1),mode='edge')
  hp=Path(r['prefix']+'-encoder_output.f32bin')
  if hp.exists():
   H=np.fromfile(hp,dtype='<f4').reshape(int(x['encoder_frames']),512);hf=np.sqrt(((H[1:]-H[:-1])**2).sum(axis=1));hf=np.pad(hf,(1,1),mode='edge')
  else:hf=np.zeros(int(x['encoder_frames'])+2,dtype=np.float32)
  all_events=x.get('forced_events',[]);piece_segments=[];prev=0
  for z in all_events:
   end=int(z['frame'])+1
   if not z.get('blank'):piece_segments.append((prev,end))
   prev=end
  adj_piece_segments=X.split_blank_gaps(piece_segments,base,trim_a)
  out={};used=0
  for wi,(ga,gb) in enumerate(groups):
   word=words[wi]
   if word not in entries:continue
   phones=[p.casefold() for p in entries[word]];groupspec=allocate(phones,pieces[ga:gb])
   if len(groupspec)!=gb-ga:continue
   piece_phone_positions={};pos=0
   for grp in groupspec:
    arr=grp.split();piece_phone_positions[len(piece_phone_positions)]=list(range(pos,pos+len(arr)));pos+=len(arr)
   if pos!=len(phones):continue
   for pi,grp in enumerate(groupspec):
    arr=grp.split()
    if not arr:continue
    ea,eb=adj_piece_segments[ga+pi];fa=max(0,int(round(ea*4-22-trim_a)));fb=min(Zlen,max(fa+2,int(round(eb*4-22-trim_a))))
    if fb-fa<2:continue
    bounds=X.refine_uniform_bounds(fa,fb,len(arr),ea,eb,hf,sf,trim_a)
    for pj,ph in enumerate(arr):
     pa=int(round(bounds[pj]));pb=int(round(bounds[pj+1]));pb=max(pa+1,pb)
     if pb>pa:out.setdefault(ph,[]).append(pb-pa);used+=1
  return out,{'id':r['id'],'used':used}
 except Exception as e:return ({},{'id':r.get('id','?'),'error':repr(e)})

def main():
 t=time.time();rows=[json.loads(x) for x in open(X.TRACE/'index.jsonl')];reserved=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-upstream-rejection-speakers.json'))['reserve_speakers']);rows=[r for r in rows if r.get('speaker_id') not in reserved];X.ENTRIES=load_entries()
 with Pool(8) as p:results=p.map(extract_duration_row,rows,chunksize=5)
 stats={};diag=[]
 for vals,d in results:
  diag.append(d)
  for ph,arr in vals.items():stats.setdefault(ph,[]).extend(arr)
 packed={}
 for ph,arr in stats.items():
  z=np.array(arr,dtype=np.float32);packed[ph]={'count':len(z),'mean':float(z.mean()),'std':float(z.std()),'q10':float(np.quantile(z,.1)),'q50':float(np.quantile(z,.5)),'q90':float(np.quantile(z,.9)),'values':arr[:10000]}
 out='/tmp/fleurs-phone-duration-stats-blanksplit22.pkl';pickle.dump({'format':'tiny-explicit-phone-duration-stats-v1','phones':packed,'diagnostics':diag,'license':'CC-BY-4.0 FLEURS upstream train','provenance':'offline teacher forced alignment plus hidden/spectral refinement and high-energy blank splitting; no runtime neural dependency'},open(out,'wb'))
 print(json.dumps({'out':out,'phones':len(packed),'rows_ok':sum('error' not in d for d in diag),'rows_error':sum('error' in d for d in diag),'sec':time.time()-t}),flush=True)
if __name__=='__main__':main()
