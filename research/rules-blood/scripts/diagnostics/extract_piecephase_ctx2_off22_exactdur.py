# Teacher-aligned tokenizer-piece/phase frame extraction for continuous FLEURS.
# Piece intervals use absolute TDT forced-event frame+duration positions, preserving blank consumption.
# Offline research extraction only; output is waveform/DSP features plus explicit provenance.
import sys,json,pickle,time,os
from pathlib import Path
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
TRACE=Path('/tmp/tiny-fleurs-teacher-traces-upstream-activations/beam1/fulltrain')
OUT=os.environ.get('OUT','/tmp/fleurs-piecephase-frames-ctx2-off22-exactdur-notrim.pkl')


# Robust q98 trim: max-energy trimming can truncate low-energy final speech in continuous FLEURS.
def speech_segment_robust(feat,rel=float(os.environ.get("TRIMREL","1e-9")),pad=6,min_frames=4,q=0.98):
 if len(feat)==0:return feat,0,0
 e=feat[:,13];ref=float(np.quantile(e,q));ids=np.where(e>=ref+np.log(rel))[0]
 if len(ids)==0:return feat,0,len(feat)
 a=max(0,int(ids[0])-pad);b=min(len(feat),int(ids[-1])+pad+1)
 if b-a<min_frames:
  c=(a+b)//2;a=max(0,c-min_frames//2);b=min(len(feat),a+min_frames)
 return feat[a:b],a,b

def uv_detail_robust(x):
 from msc_features import frames_from_pcm,cmvn,frames_mel_from_pcm
 raw=frames_from_pcm(x);tr,a,b=speech_segment_robust(raw)
 trmel=frames_mel_from_pcm(x)[a:b] if os.environ.get('MELFEAT','0')!='0' else None
 if os.environ.get('SPEECHNORM','0')!='0':
  # Speech-anchored normalization: cepstral/energy statistics are estimated on
  # high-energy frames only, so silence-heavy rows do not shift the reference.
  # Energy is clipped at -3 z units: separation is preserved without letting
  # noise-floor variance dominate the quadratic feature expansion.
  e0=tr[:,13].astype(float);thr=np.quantile(e0,float(os.environ.get('SNORMQ','0.6')));amask=e0>=thr
  if amask.sum()<8:amask=np.ones(len(tr),dtype=bool)
 if os.environ.get('MELFEAT','0')!='0':
  # log-mel filterbank frontend: 26 band energies speech-anchored normalized.
  mel0=trmel[:,:26].astype(float);mu=mel0[amask].mean(0);sd=mel0[amask].std(0)+1e-6
  mel=(mel0-mu)/sd
  zc=trmel[:,27].astype(float)
  e=(e0-e0[amask].mean())/(e0[amask].std()+1e-6);e=np.maximum(e,float(os.environ.get('SNORMFLOOR','-3')))
  zc=(zc-zc[amask].mean())/(zc[amask].std()+1e-6);zc=np.maximum(zc,-3.0)
  return np.concatenate([mel,(0.5*e)[:,None],(0.5*zc)[:,None]],axis=1),a,b
  cep0=tr[:,:13].astype(float);mu=cep0[amask].mean(0);sd=cep0[amask].std(0)+1e-6
  base=(cep0-mu)/sd
  w=np.array([1.0]*5+[0.55]*8);cep=base*w
  zc=tr[:,14].astype(float)
  e=(e0-e0[amask].mean())/(e0[amask].std()+1e-6);e=np.maximum(e,float(os.environ.get('SNORMFLOOR','-3')))
  zc=(zc-zc[amask].mean())/(zc[amask].std()+1e-6);zc=np.maximum(zc,-3.0)
  return np.concatenate([cep,(0.5*e)[:,None],(0.5*zc)[:,None]],axis=1),a,b
 z=cmvn(tr)[:,:13];sd=z.std(axis=0)+1e-6;base=z/sd
 w=np.array([1.0]*5+[0.55]*8);cep=base[:,:13]*w
 e=tr[:,13].astype(float);zc=tr[:,14].astype(float)
 e=(e-e.mean())/(e.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 return np.concatenate([cep,(0.5*e)[:,None],(0.5*zc)[:,None]],axis=1),a,b

def ctx6(base):
 cw=int(os.environ.get('CTXW','2'))
 pad=np.pad(base,((cw,cw),(0,0)),mode='edge');return np.stack([np.concatenate([pad[i+j] for j in range(2*cw+1)]) for i in range(len(base))],axis=0).astype(np.float32)

def refine_phase_bounds(pa,pb,pc,sf):
 if pc<=1 or pb-pa<pc+1:return np.linspace(pa,pb,pc+1)
 uni=np.linspace(pa,pb,pc+1);out=[float(pa)];prev=pa
 for q in range(1,pc):
  est=int(round(uni[q]));w=max(1,int((pb-pa)/pc*0.35));lo=max(prev+1,est-w);hi=min(pb-(pc-q),est+w)
  if hi>=lo and len(sf)>hi:b=int(lo+np.argmax(sf[lo:hi+1]))
  else:b=est
  b=max(prev+1,min(pb-(pc-q),b));out.append(float(b));prev=b
 out.append(float(pb));return np.array(out)

def extract_row(r):
 try:
  x=json.load(open(r['prefix']+'.final.json'));allev=x.get('forced_events',[])
  ev=[z for z in allev if not z.get('blank')]
  if not ev:return ({},{'id':r['id'],'error':'no-nonblank'})
  pieces=[str(z.get('piece','')).casefold() for z in ev]
  base,trim_a,trim_b=uv_detail_robust(readwav(r['path']));Z=ctx6(base)
  d=base[2:]-base[:-2];sf=np.sqrt((d*d).sum(axis=1));sf=np.pad(sf,(1,1),mode='edge')
  starts=set(i for i,p in enumerate(pieces) if p.startswith('▁'));ends=set(i-1 for i in sorted(starts)[1:]+[len(pieces)])
  segs=[[int(e['frame']),int(e['frame'])+int(e.get('duration',1))] for e in ev]
  if os.environ.get('GAPSPLIT','0')!='0':
   # Teacher blanks are heterogeneous. Low-energy blanks are background, but
   # high-energy blanks usually carry transition/closure acoustics; split those
   # deterministically between adjacent pieces so a piece-chain can cover running speech.
   for i in range(len(segs)-1):
    ga,gb=segs[i][1],segs[i+1][0]
    if gb<=ga:continue
    da=max(0,int(round(ga*4-22-trim_a)));db=min(len(base),int(round(gb*4-22-trim_a)))
    if db<=da:continue
    if float(np.mean(base[da:db,13]))>=float(os.environ.get('GAPENERGY','-0.6')):
     if os.environ.get('GAPMODE','mid')=='next' and not pieces[i+1].startswith('▁'):
      # Internal blank before a non-word-initial piece is closure/frication of that
      # piece onset: assign it fully to the following piece rather than splitting.
      segs[i+1][0]=min(segs[i+1][0],ga)
     else:
      mid=(ga+gb)*0.5;segs[i][1]=max(segs[i][1],mid);segs[i+1][0]=min(segs[i+1][0],mid)
  out={};used_frames=0;used_pieces=0;short=0
  for u,e in enumerate(ev):
   ea,eb=segs[u]
   fa=max(0,int(round(ea*4-22-trim_a)));fb=min(len(Z),max(fa+2,int(round(eb*4-22-trim_a))))
   if fb-fa<2:short+=1;continue
   c=pieces[u];left='<w>' if u in starts else pieces[u-1];right='</w>' if u in ends else pieces[u+1]
   pc=int(os.environ.get('PIECEPHASES','3'))
   qb=refine_phase_bounds(fa,fb,pc,sf)
   for q in range(pc):
    qa=int(round(qb[q]));qbb=min(len(Z),max(qa+1,int(round(qb[q+1]))))
    if qbb<=qa:continue
    key=left+'|'+c+'|'+right+'#p'+str(q);out.setdefault(key,[]).append(Z[qa:qbb].copy());used_frames+=qbb-qa
   used_pieces+=1
  return ({k:np.concatenate(v,axis=0).astype(np.float32) for k,v in out.items()},{'id':r['id'],'speaker_id':r['speaker_id'],'used_pieces':used_pieces,'used_frames':used_frames,'short':short})
 except Exception as e:return ({},{'id':r.get('id','?'),'error':repr(e)})

def main():
 t=time.time();rows=[json.loads(x) for x in open(TRACE/'index.jsonl')];reserved=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-upstream-rejection-speakers.json'))['reserve_speakers']);rows=[r for r in rows if r.get('speaker_id') not in reserved]
 print('rows',len(rows),flush=True)
 with Pool(8) as pool:res=pool.map(extract_row,rows,chunksize=8)
 merged={};diags=[];errs=0
 for dd,di in res:
  diags.append(di)
  if 'error' in di:errs+=1
  for k,X in dd.items():
   if k in merged:merged[k].append(X)
   else:merged[k]=[X]
 out={k:np.concatenate(v,axis=0).astype(np.float32) for k,v in merged.items()}
 obj={'format':'piecephase-ctx2-v1','classframes':out,'diagnostics':diags,'provenance':{'trace':str(TRACE),'rows':len(rows),'method':'absolute TDT nonblank frame+duration tokenizer-piece intervals; blanks consume timeline; deterministic spectral-flux piece-phase refinement; corrected -22 encoder-to-DSP offset; runtime-matched effectively untrimmed continuous frontend (TRIMREL default 1e-9); canonical casefolded pieces','license':'CC-BY-4.0','teacher':'offline instrumented TinyASR forced events only; no runtime dependency','piecephases':int(os.environ.get('PIECEPHASES','3'))}}
 pickle.dump(obj,open(OUT,'wb'))
 print(json.dumps({'out':OUT,'sec':time.time()-t,'classes':len(out),'frames':sum(len(x) for x in out.values()),'rows_ok':len(rows)-errs,'rows_error':errs,'bytes':os.path.getsize(OUT)},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
