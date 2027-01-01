# Teacher-aligned compositional piece-template extraction.
# For each piece instance (teacher-exact TDT frame+duration boundaries), resample the
# normalized base-feature trajectory to the piece-class mean duration and accumulate
# per-class mean trajectory templates. Unlike posterior training, this preserves the
# holistic spectro-temporal shape that makes template matching discriminative.
# Offline research extraction over licensed CC-BY-4.0 train data only.
import sys,json,pickle,time,os
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
sys.path.insert(0,'/tmp')
from build_rule_artifacts import readwav
import importlib.util
spec=importlib.util.spec_from_file_location('ex','/tmp/extract_piecephase_ctx2_off22_exactdur.py')
# reuse the exact uv_detail_robust/speech_segment_robust logic by import side-effect-free copy
ex=importlib.util.module_from_spec(spec)
import types
# avoid running module main; the extraction script is import-safe (functions only at top level)
spec.loader.exec_module(ex)
uv=ex.uv_detail_robust

def resample(F,L):
 # linear interpolation of frame sequence F (t,dim) to length L
 if len(F)==L:return F.astype(np.float32)
 t=len(F);x=np.linspace(0,t-1,L);xi=np.arange(t)
 out=np.empty((L,F.shape[1]),dtype=np.float32)
 for d in range(F.shape[1]):out[:,d]=np.interp(x,xi,F[:,d])
 return out

def extract_row(r):
 try:
  x=json.load(open(r['prefix']+'.final.json'));allev=x.get('forced_events',[])
  ev=[z for z in allev if not z.get('blank')]
  if not ev:return ({},{'id':r['id'],'error':'no-nonblank'})
  pieces=[str(z.get('piece','')).casefold() for z in ev]
  base,trim_a,trim_b=uv(readwav(r['path']))
  segs=[[int(e['frame']),int(e['frame'])+int(e.get('duration',1))] for e in ev]
  out={}
  for u,e in enumerate(ev):
   ea,eb=segs[u]
   fa=max(0,int(round(ea*4-22-trim_a)));fb=min(len(base),max(fa+2,int(round(eb*4-22-trim_a))))
   if fb-fa<2:continue
   c=pieces[u]
   out.setdefault(c,[]).append(base[fa:fb].copy())
  return (out,{'id':r['id'],'ok':1})
 except Exception as exx:
  return ({},{'id':r.get('id','?'),'error':str(exx)[:120]})

def main():
 t0=time.time()
 rows=[]
 for line in open('/tmp/tiny-fleurs-teacher-traces-upstream-activations/beam1/fulltrain/index.jsonl'):
  r=json.loads(line);rows.append(r)
 print('rows',len(rows),flush=True)
 with Pool(7) as pool:
  res=pool.map(extract_row,rows,chunksize=8)
 # accumulate mean template per piece: first pass collect durations to get mean len
 dur={}
 for out,dg in res:
  for c,segs in out.items():
   for s in segs:dur.setdefault(c,[]).append(len(s))
 meanlen={c:int(round(float(np.mean(v)))) for c,v in dur.items() if len(v)>=int(os.environ.get('MINN','20'))}
 print('classes enough-data',len(meanlen),flush=True)
 # second pass: resample and accumulate
 acc={}
 for out,dg in res:
  for c,segs in out.items():
   if c not in meanlen:continue
   L=max(3,meanlen[c])
   for s in segs:
    rs=resample(s,L)
    a=acc.setdefault(c,[np.zeros((L,rs.shape[1]),dtype=np.float64),0])
    a[0]+=rs;a[1]+=1
 templates={}
 for c,(sm,n) in acc.items():
  templates[c]={'template':(sm/max(1,n)).astype(np.float32),'n':n,'len':meanlen[c]}
 obj={'templates':templates,'provenance':'teacher-aligned piece mean-trajectory templates, speechnorm cepstra base features, CC-BY-4.0 train rows','feature_dim':15}
 out=os.environ.get('OUT','/tmp/piece-trajectory-templates.pkl')
 pickle.dump(obj,open(out,'wb'))
 print('done',out,'classes',len(templates),'sec',round(time.time()-t0,1),flush=True)
if __name__=='__main__':main()
