# Piece duration statistics after deterministic high-energy blank-gap splitting.
import json,pickle,collections,numpy as np,os,sys
from multiprocessing import Pool
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from build_rule_artifacts import readwav
from msc_features import frames_from_pcm,CEP

def energy_interval(path,da,db):
 try:
  raw=frames_from_pcm(readwav(path));e=raw[:,CEP]
  # match normalized energy scale approximately: mean-center/std normalize whole-row energy
  ee=0.5*(e-e.mean())/(e.std()+1e-6)
  return float(np.mean(ee[max(0,da):min(len(ee),db)])) if db>da else -99.0
 except Exception:return -99.0

def one(r):
 try:
  x=json.load(open(r['prefix']+'.final.json'));ev=[z for z in x.get('forced_events',[]) if not z.get('blank')]
  if not ev:return []
  # Leading trim is effectively zero in the runtime-matched frontend; use raw DSP energy scale.
  raw=frames_from_pcm(readwav(r['path']));e=raw[:,CEP];ee=0.5*(e-e.mean())/(e.std()+1e-6)
  segs=[[int(z['frame']),int(z['frame'])+int(z.get('duration',1))] for z in ev]
  for i in range(len(segs)-1):
   ga,gb=segs[i][1],segs[i+1][0]
   if gb<=ga:continue
   da=max(0,int(round(ga*4-22)));db=min(len(ee),int(round(gb*4-22)))
   if db<=da:continue
   if float(np.mean(ee[da:db]))>=float(os.environ.get('GAPENERGY','-0.6')):
    if os.environ.get('GAPMODE','mid')=='next' and not str(ev[i+1].get('piece','')).startswith('▁'):
     segs[i+1][0]=min(segs[i+1][0],ga)
    else:
     mid=(ga+gb)*0.5;segs[i][1]=max(segs[i][1],mid);segs[i+1][0]=min(segs[i+1][0],mid)
  return [(str(z.get('piece','')).casefold(),max(1,int(round((segs[i][1]-segs[i][0])*4)))) for i,z in enumerate(ev)]
 except Exception:return []

def main():
 rows=[json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces-upstream-activations/beam1/fulltrain/index.jsonl')]
 with Pool(6) as p:parts=p.map(one,rows,chunksize=8)
 D=collections.defaultdict(list)
 for part in parts:
  for pz,d in part:D[pz].append(d)
 out={}
 for pz,v in D.items():
  a=np.array(v,dtype=np.float32);out[pz]={'n':len(v),'mean':float(a.mean()),'std':float(a.std()),'q10':float(np.quantile(a,.1)),'q50':float(np.quantile(a,.5)),'q90':float(np.quantile(a,.9)),'values':v[:1000]}
 pickle.dump({'phones':out,'format':'piece-duration-gapsplit-teacher-tdt-v1'},open(os.environ.get('OUT','/tmp/fleurs-piece-duration-stats-exactdur-notrim-gapsplit.pkl'),'wb'))
 print({'pieces':len(out),'rows':len(rows)})
if __name__=='__main__':main()
