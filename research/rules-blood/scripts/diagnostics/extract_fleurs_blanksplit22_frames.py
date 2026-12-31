# Hidden/spectral-flux teacher-guided segmentation for continuous triphone frame extraction.
# Offline teacher encoder activations are used only to choose training boundaries; the artifact
# contains waveform/DSP frames and explicit provenance, with no neural runtime dependency.
import sys,json,pickle,time
from pathlib import Path
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from build_fleurs_phone_rules import load_entries,piece_groups,allocate
from msc_features import frames_from_pcm,cmvn,CEP

def basekey(phones,u):
 p=phones[u];l='<w>' if u==0 else phones[u-1];r='</w>' if u+1==len(phones) else phones[u+1];return l+'|'+p+'|'+r
TRACE=Path('/tmp/tiny-fleurs-teacher-traces-upstream-activations/beam1/fulltrain')
OUT='/tmp/fleurs-upstream-blanksplit22-triphone-frames-ctx6-adapttrain.pkl'
ENTRIES={}


def speech_segment_robust(feat,rel=0.02,pad=6,min_frames=4,q=0.98):
 if len(feat)==0:return feat,0,0
 e=feat[:,CEP]
 # Percentile reference avoids catastrophic truncation when one impulse dominates max energy.
 ref=float(np.quantile(e,q));thr=ref+np.log(rel)
 ids=np.where(e>=thr)[0]
 if len(ids)==0:return feat,0,len(feat)
 a=max(0,int(ids[0])-pad);b=min(len(feat),int(ids[-1])+pad+1)
 if b-a<min_frames:
  c=(a+b)//2;a=max(0,c-min_frames//2);b=min(len(feat),a+min_frames)
 return feat[a:b],a,b

def uv_detail_robust(x):
 raw=frames_from_pcm(x);tr,a,b=speech_segment_robust(raw,rel=0.02,pad=6,q=0.98)
 z=cmvn(tr)[:,:CEP];sd=z.std(axis=0)+1e-6;base=z/sd
 w=np.array([1.0]*5+[0.55]*8);cep=base[:,:13]*w
 e=tr[:,CEP].astype(float);zc=tr[:,CEP+1].astype(float)
 e=(e-e.mean())/(e.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 base=np.concatenate([cep,(0.5*e)[:,None],(0.5*zc)[:,None]],axis=1)
 return base,a,b

def ctx6(base):
 pad=np.pad(base,((6,6),(0,0)),mode='edge');return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(base))],axis=0).astype(np.float32)

def refine_uniform_bounds(fa,fb,nseg,efa,efb,hf,sf,trim_a):
 # First move coarse uniform encoder-frame boundaries toward local teacher-hidden flux maxima,
 # then refine within +-3 DSP frames using deterministic spectral flux. Boundaries remain ordered.
 if nseg<=1 or fb-fa<nseg:return np.linspace(fa,fb,nseg+1)
 uni=np.linspace(fa,fb,nseg+1);out=[float(fa)];prev=fa
 for j in range(1,nseg):
  # corresponding ideal encoder position, linearly interpolated in the teacher token interval
  rel=(uni[j]-fa)/max(1e-6,fb-fa);ue=efa+rel*max(1,efb-efa)
  lo=max(int(np.floor(efa))+1,int(np.floor(ue))-2);hi=min(int(np.ceil(efb))-1,int(np.ceil(ue))+2)
  if hi>=lo and len(hf)>hi:
   be=int(lo+np.argmax(hf[lo:hi+1]))
  else:be=int(round(ue))
  est=int(round(be*4-22-trim_a))
  # Keep close to uniform if hidden evidence is wildly inconsistent with the observed DSP interval.
  est=max(int(uni[j])-8,min(int(uni[j])+8,est))
  w=max(2,int((fb-fa)/nseg*0.35));lo2=max(prev+1,int(round(uni[j]))-w,est-3);hi2=min(fb-(nseg-j),int(round(uni[j]))+w,est+3)
  if hi2>=lo2 and len(sf)>hi2:b=int(lo2+np.argmax(sf[lo2:hi2+1]))
  else:b=int(round(uni[j]))
  b=max(prev+1,min(fb-(nseg-j),b));out.append(float(b));prev=b
 out.append(float(fb));return np.array(out)

def refine_phase_bounds(pa,pb,pc,sf):
 if pc<=1 or pb-pa<pc+1:return np.linspace(pa,pb,pc+1)
 uni=np.linspace(pa,pb,pc+1);out=[float(pa)];prev=pa
 for q in range(1,pc):
  est=int(round(uni[q]));w=max(1,int((pb-pa)/pc*0.35));lo=max(prev+1,est-w);hi=min(pb-(pc-q),est+w)
  if hi>=lo and len(sf)>hi:b=int(lo+np.argmax(sf[lo:hi+1]))
  else:b=est
  b=max(prev+1,min(pb-(pc-q),b));out.append(float(b));prev=b
 out.append(float(pb));return np.array(out)

def split_blank_gaps(piece_segments,base,trim_a):
 # Blank events are not uniformly silence. Low-energy gaps remain explicit background;
 # high-energy gaps usually contain coarticulatory transition/closure acoustics, so split
 # them deterministically between adjacent lexical pieces instead of discarding them.
 if not piece_segments:return piece_segments
 adj=[[float(a),float(b)] for a,b in piece_segments]
 for i in range(len(piece_segments)-1):
  ga=float(piece_segments[i][1]);gb=float(piece_segments[i+1][0])
  if gb<=ga:continue
  da=max(0,int(round(ga*4-22-trim_a)));db=min(len(base),int(round(gb*4-22-trim_a)))
  if db<=da:continue
  mean_energy=float(np.mean(base[da:db,13]))
  if mean_energy>=-0.6:
   mid=(ga+gb)*0.5
   adj[i][1]=max(adj[i][1],mid)
   adj[i+1][0]=min(adj[i+1][0],mid)
 return adj

def extract_row(r):
 entries=ENTRIES
 try:
  hp=Path(r['prefix']+'-encoder_output.f32bin')
  x=json.load(open(r['prefix']+'.final.json'));ev=[z for z in x.get('forced_events',[]) if not z.get('blank')];pieces=[z.get('piece','') for z in ev];groups=piece_groups(pieces);orth=[''.join(p.replace('▁','') for p in pieces[a:b]).casefold() for a,b in groups];words=r['normalized_text'].split()
  if len(words)!=len(orth) or any(a!=b for a,b in zip(words,orth)):return ({},{'id':r['id'],'error':'word-mismatch'})
  base,trim_a,trim_b=uv_detail_robust(readwav(r['path']));Z=ctx6(base)
  d=base[2:]-base[:-2];sf=np.sqrt((d*d).sum(axis=1));sf=np.pad(sf,(1,1),mode='edge')
  if hp.exists():
   H=np.fromfile(hp,dtype='<f4').reshape(int(x['encoder_frames']),512);hf=np.sqrt(((H[1:]-H[:-1])**2).sum(axis=1));hf=np.pad(hf,(1,1),mode='edge')
  else:hf=np.zeros(int(x['encoder_frames'])+2,dtype=np.float32)
  # Blank-aware piece segmentation: blank emissions consume timeline frames and must not
  # be prepended to the next lexical piece. `ev` retains non-blank pieces for grouping,
  # while this loop advances the timeline through every forced event.
  all_events=x.get('forced_events',[]);piece_segments=[];prev=0
  for z in all_events:
   end=int(z['frame'])+1
   if not z.get('blank'):piece_segments.append((prev,end))
   prev=end
  out={};used_frames=used_pieces=0;missing_words=[]
  for wi,(ga,gb) in enumerate(groups):
   word=words[wi]
   if word not in entries:missing_words.append(word);continue
   phones=[p.casefold() for p in entries[word]];groupspec=allocate(phones,pieces[ga:gb])
   if len(groupspec)!=gb-ga:continue
   piece_phone_positions={};pos=0
   for grp in groupspec:
    arr=grp.split();piece_phone_positions[len(piece_phone_positions)]=list(range(pos,pos+len(arr)));pos+=len(arr)
   if pos!=len(phones):continue
   adj_piece_segments=split_blank_gaps(piece_segments,base,trim_a)
   for pi,grp in enumerate(groupspec):
    arr=grp.split()
    if not arr:continue
    ea,eb=adj_piece_segments[ga+pi];fa=max(0,int(round(ea*4-22-trim_a)));fb=min(len(Z),max(fa+2,int(round(eb*4-22-trim_a))))
    if fb-fa<2:continue
    bounds=refine_uniform_bounds(fa,fb,len(arr),ea,eb,hf,sf,trim_a)
    for pj,ph in enumerate(arr):
     gu=piece_phone_positions[pi][pj];bk=basekey(phones,gu);pc=r['nph'].get(bk,r['phone_default_nph'].get(ph,3)) if 'nph' in r else 3
     pa=int(round(bounds[pj]));pb=int(round(bounds[pj+1]));pb=max(pa+1,pb)
     qb=refine_phase_bounds(pa,pb,pc,sf)
     for q in range(pc):
      qa=int(round(qb[q]));qbb=int(round(qb[q+1]));qbb=max(qa+1,qbb);name=bk+'#p'+str(q);qbb=min(qbb,len(Z))
      if qbb>qa:out.setdefault(name,[]).append(Z[qa:qbb].copy());used_frames+=qbb-qa
    used_pieces+=1
  out={k:np.concatenate(v,axis=0).astype(np.float32) for k,v in out.items()}
  return out,{'id':r['id'],'speaker_id':r['speaker_id'],'used_pieces':used_pieces,'used_frames':used_frames,'missing_words':missing_words[:5]}
 except Exception as e:return ({},{'id':r.get('id','?'),'error':repr(e)})

def main():
 t=time.time();rows=[json.loads(x) for x in open(TRACE/'index.jsonl')];reserved=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-upstream-rejection-speakers.json'))['reserve_speakers']);rows=[r for r in rows if r.get('speaker_id') not in reserved];entries=load_entries();print('rows',len(rows),'entries',len(entries),flush=True)
 # phase metadata from original expanded extraction run
 base_model=pickle.load(open('/tmp/msw100-triphone-gaussian-correcttrim-ctx6-mix8.pkl','rb'));nph=base_model['nphases'];import collections
 pd=collections.defaultdict(list)
 for k in base_model['names']:
  b=k.rsplit('#p',1)[0];parts=b.split('|')
  if len(parts)==3:pd[parts[1]].append(nph.get(b,3))
 phone_default={p:int(round(sorted(v)[len(v)//2])) for p,v in pd.items()}
 for r in rows:r['nph']=nph;r['phone_default_nph']=phone_default
 global ENTRIES;ENTRIES=entries
 with Pool(10) as p:results=p.map(extract_row,rows,chunksize=3)
 classframes={};diag=[]
 for cf,d in results:
  diag.append(d)
  for k,v in cf.items():classframes.setdefault(k,[]).append(v)
 packed={k:np.concatenate(v,axis=0).astype(np.float32) for k,v in classframes.items() if sum(len(x) for x in v)>=3}
 obj={'format':'tiny-fleurs-upstream-hiddenflux-triphone-frames-ctx6-v1','classframes':packed,'diagnostics':diag,'provenance':{'trace':str(TRACE),'rows':len(rows),'method':'teacher hidden-flux coarse phone boundaries plus deterministic spectral-flux refinement; corrected -22 encoder-to-DSP offset plus robust q98 energy trim and blank-aware piece segmentation with energy-gated splitting of high-energy blank gaps; no blank-prefix contamination or uniform-only slicing','license':'CC-BY-4.0','teacher':'offline instrumented TinyASR encoder/logits only; no runtime dependency'}}
 pickle.dump(obj,open(OUT,'wb'))
 print(json.dumps({'out':OUT,'sec':time.time()-t,'classes':len(packed),'frames':sum(len(v) for v in packed.values()),'rows_ok':sum('error' not in d for d in diag),'rows_error':sum('error' in d for d in diag),'bytes':Path(OUT).stat().st_size},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
