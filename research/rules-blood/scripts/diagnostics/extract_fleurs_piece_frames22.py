# Teacher-aligned BPE-piece frame extraction for continuous speech.
# Unlike phone allocation, no orthographic uniform slicing inside pieces is needed: each teacher
# nonblank TDT event is treated as an acoustic subword unit and only phase-split within its own interval.
import sys,json,pickle,time
from pathlib import Path
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
TRACE=Path('/tmp/tiny-fleurs-teacher-traces-upstream-activations/beam1/fulltrain')
OUT='/tmp/fleurs-upstream-piece22-frames-ctx6-adapttrain.pkl'

def ctx6(base):
 pad=np.pad(base,((6,6),(0,0)),mode='edge');return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(base))],axis=0).astype(np.float32)
def work(r):
 try:
  base,trim_a,trim_b=B.uv_detail(readwav(r['path']),'uv','cep-energy',trim_rel=0.02,trim_pad=6);Z=ctx6(base)
  x=json.load(open(r['prefix']+'.final.json'));ev=[z for z in x.get('forced_events',[]) if not z.get('blank')]
  out={};prev=0;used=0
  for e in ev:
   end=int(e['frame'])+1;piece=e.get('piece','').casefold()
   fa=max(0,int(round(prev*4-22-trim_a)));fb=min(len(Z),max(fa+2,int(round(end*4-22-trim_a))));prev=end
   if fb-fa<2 or not piece:continue
   nph=3 if fb-fa>=9 else 2
   bounds=np.linspace(fa,fb,nph+1)
   for q in range(nph):
    aa=int(round(bounds[q]));bb=int(round(bounds[q+1]))
    if bb>aa:
     key=piece+'#p'+str(q);zz=Z[aa:bb]
     if zz.ndim==2 and zz.shape[1]==195:out.setdefault(key,[]).append(zz);used+=bb-aa
  return {k:np.concatenate(v,axis=0) for k,v in out.items()},{'id':r['id'],'frames':used}
 except Exception as e:return {},{'id':r['id'],'error':repr(e)}
def main():
 t=time.time();rows=[json.loads(x) for x in open(TRACE/'index.jsonl')];print('rows',len(rows),flush=True)
 classframes={};diag=[]
 with Pool(12) as p:
  for out,d in p.imap_unordered(work,rows,chunksize=4):
   diag.append(d)
   for k,v in out.items():classframes.setdefault(k,[]).append(v)
 packed={k:np.concatenate(v,axis=0).astype(np.float32) for k,v in classframes.items() if sum(len(x) for x in v)>=3}
 obj={'format':'tiny-fleurs-upstream-piece22-frames-ctx6-v1','classframes':packed,'diagnostics':diag,'provenance':{'trace':str(TRACE),'rows':len(rows),'method':'teacher forced BPE piece intervals, corrected -22 encoder-to-DSP offset, 2-3 explicit phase slices only inside each acoustic piece interval','license':'CC-BY-4.0','teacher':'offline instrumented TinyASR forced alignment only; no runtime dependency'}}
 pickle.dump(obj,open(OUT,'wb'))
 print(json.dumps({'out':OUT,'sec':time.time()-t,'classes':len(packed),'frames':sum(len(v) for v in packed.values()),'rows_ok':sum('error' not in d for d in diag),'rows_error':sum('error' in d for d in diag),'bytes':Path(OUT).stat().st_size},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
