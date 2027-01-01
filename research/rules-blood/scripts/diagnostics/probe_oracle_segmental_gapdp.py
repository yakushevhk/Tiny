# Oracle-vocabulary segmental decoding upper bound: target100 + transcript words only.
# This is not a runtime claim; it tests whether explicit acoustic arcs + sparse LM can
# choose correct competition when the true antiwords are present.
import sys,pickle,glob,json,os,numpy as np,time
sys.path.insert(0,'/tmp')
os.environ.setdefault('BOUNDBACK','1')
from row_duration_scan_lib import build_row,word_scan_inputs
from scan_duration_constrained_lib import scan_all_duration,scan_all_duration_topk
from segmental_dp_lib import segmental_dp,build_lm_arrays,arcs_from_scans,segmental_dp_k,arcs_from_topk,segmental_dp_k_gap
refs=pickle.load(open('/tmp/fleurs-cont-validation-fullrefs.pkl','rb'))['rows']
manifest=[json.loads(z) for z in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(z)['split']=='validation']
cmd=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
lm=np.load('/tmp/ruwiki-sparse-lm-fixed-top50000-alpha3.npz')
wstats=pickle.load(open('/tmp/fleurs-word-durations-continuous.pkl','rb'))['words']
phstats=pickle.load(open('/tmp/fleurs-phone-duration-stats-blanksplit22.pkl','rb'))['phones']
def selpos_for_validation(vi):
 rid=manifest[vi]['id']
 for sp in range(88):
  fs=glob.glob(f"/tmp/beam-config-fix01lowidx{sp}-*.pkl") or glob.glob(f"/tmp/beam-config-asc01lowidx{sp}-*.pkl")
  if fs and pickle.load(open(fs[0],'rb'))['row']==rid:return sp
 raise KeyError(rid)
def drange(w,phones=None):
 st=wstats.get(w)
 if st:return (max(4,int(st['q10']-8)),int(st['q90']+14))
 if phones:
  est=sum(phstats.get(p,{'mean':8})['mean'] for p in phones)
  return (max(4,int(est*0.55)),max(12,int(est*1.65)+8))
 return (8,80)
rowsel=[int(x) for x in os.environ.get('ROWS','30').split(',')]
outall={}
for vi in rowsel:
 sp=selpos_for_validation(vi);targetscan=pickle.load(open(f'/tmp/durscan100-{sp}.pkl','rb'))
 transcript=sorted({w for w,a,b in refs[vi] if w not in cmd})
 scanwords=transcript
 if os.environ.get("SCANALL","0")=="1":scanwords=sorted(set(scanmap if False else transcript)|cmd)
 row=build_row(sp,scanwords);cache=f"/tmp/oracle-scanmap-{sp}-{os.environ.get('SCANALL','0')}-{os.environ.get('TOPK','5')}.pkl";scanmap={} if os.environ.get("SCANALL","0")=="1" else dict(targetscan['words'])
 if os.path.exists(cache):scanmap.update(pickle.load(open(cache,'rb')))
 errors={}
 for w in scanwords:
  if w in scanmap:continue
  try:
   cc,seq,pp,ff,dm=word_scan_inputs(row,w);dmin,dmax=drange(w,row['entries'].get(w))
   scores,ends=scan_all_duration_topk(cc,seq,pp,ff,dm,dmin,dmax,int(os.environ.get("TOPK","5")))
   scanmap[w]={'topscores':scores,'topends':ends,'dmin':dmin,'dmax':dmax}
  except Exception as e:errors[w]=str(e)
 if os.environ.get("SCANALL","0")=="1":pickle.dump({w:scanmap[w] for w in scanmap if w in cmd or w in transcript},open(cache,'wb'))
 words=sorted(scanmap)
 T=targetscan['T'];arcscore,arcstart=arcs_from_topk(words,scanmap,T)
 trans,uni=build_lm_arrays(words,lm)
 res={}
 twips=[float(x) for x in os.environ.get("TWIPS","0").split(",")]
 for twip in twips:
  asc2=arcscore
  if twip:
   asc2=arcscore.copy()
   for wi,w in enumerate(words):
    if w in cmd:asc2[:,wi,:]-=twip
  for lms in [float(x) for x in os.environ.get("LMSS","0.0,0.5,1.0,2.0").split(",")]:
   for wip in [float(x) for x in os.environ.get("WIPS","0.0,2.0,5.0").split(",")]:
    if os.environ.get("GAPDP","0")=="1":bv,path,eb,bu=segmental_dp_k_gap(asc2,arcstart,trans,uni,wip,lms,float(os.environ.get("MAXGAP","15")),float(os.environ.get("GAPCOST","0.5")))
    else:bv,path,eb,bu=segmental_dp_k(asc2,arcstart,trans,uni,wip,lms)
    dec=[(words[w],s,e) for w,s,e,v in path]
    res[f'tw{twip}-lms{lms}-wip{wip}']={'score':float(bv),'path':dec,'targets':[z for z in dec if z[0] in cmd]}
 outall[vi]={'sp':sp,'T':T,'errors':errors,'results':res,'refs':[(w,a,b) for w,a,b in refs[vi] if w in cmd]}
 print('ROW',vi,'done',flush=True)
pickle.dump(outall,open('/tmp/oracle-segmental-dp.pkl','wb'))
for vi,x in outall.items():
 print('\nROW',vi,'refs',x['refs'],'errors',x['errors'])
 for k,z in x['results'].items():print(k,z['targets'],'pathlen',len(z['path']),'words',' '.join(w for w,s,e in z['path'][:35]))
