# Validation-only teacher-guided canonical piecewise alignment of whole-word templates.
# Teacher forced piece boundaries determine canonical piece positions; averaging is explicit acoustic statistics.
import sys,json,numpy as np,time,collections
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
import build_teacher_rules as B
from build_rule_artifacts import readwav,dba
OUT='/home/ubuntu/repos/Tiny/research/rules-blood';B.uv_detail=TM.uv_detail_loose_energy
rows=SM.load_rows(OUT+'/data/msw-ru-100-train80-manifest.jsonl');train=[x for x in rows if x['split']=='train'];validx=[i for i,x in enumerate(rows) if x['split']=='validation']
def resample(f,n):
 if len(f)==n:return f.copy()
 if len(f)==1:return np.repeat(f,n,axis=0)
 pos=np.linspace(0,len(f)-1,n);lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,len(f)-1);t=(pos-lo)[:,None]
 return f[lo]*(1-t)+f[hi]*t
t0=time.time();units,lex,used,missing=B.extract_segments(train,'/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80',offset=-22,method='activation-center-flux',delta_mode='segment',unit_context='tri',normalize_mode='uv',feature_mode='cep-energy',unit_space='pieces',pron=None)
print('extracted used',len(used),'missing',len(missing),'sec',time.time()-t0,flush=True)
# load trimmed UV bases for train rows
byid={x['id']:x for x in rows};bases={}
for u in used:bases[u['id']]=B.uv_detail(readwav(byid[u['id']]['path']),'uv','cep-energy')[0]
labels=sorted(set(x['label'] for x in rows));templates=[];complete=0
for lab in labels:
 rr=[u for u in used if u['label']==lab and len(u['segments'])==len(u['pieces'])]
 if not rr:print('no complete',lab);continue
 complete+=len(rr)
 # canonical median length per piece position
 npos=len(rr[0]['pieces']);lens=[]
 for p in range(npos):lens.append(max(1,int(np.median([max(1,z['segments'][p][2]-z['segments'][p][1]) for z in rr]))))
 aligned=[]
 for z in rr:
  parts=[]
  for p,(key,a,b) in enumerate(z['segments']):parts.append(resample(bases[z['id']][a:b],lens[p]))
  aligned.append(np.concatenate(parts,0))
 cen=np.mean(aligned,axis=0);templates.append({'label':lab,'frames':cen})
print('canonical templates',len(templates),'complete rows',complete,'sec',time.time()-t0,flush=True)
feats=[None]*len(rows)
for i in validx:feats[i]=B.uv_detail(readwav(rows[i]['path']),'uv','cep-energy')[0]
ev,labs,S=SM.evaluate(rows,feats,templates,'validation');acc=np.mean([x['correct'] for x in ev]);top5=np.mean([x['true'] in [labs[j] for j in np.argsort(S[k])[:5]] for k,x in enumerate(ev)])
print('canonical acc',acc,'top5',top5,'sec',time.time()-t0,flush=True)
# DBA comparison on same UV features
ct=[]
for lab in labels:
 ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab];seqs=[]
 for i in ids:seqs.append(B.uv_detail(readwav(rows[i]['path']),'uv','cep-energy')[0])
 ct.append({'label':lab,'frames':dba(seqs,iters=4)})
ev2,labs2,S2=SM.evaluate(rows,feats,ct,'validation');print('dba uv acc',np.mean([x['correct'] for x in ev2]),'top5',np.mean([x['true'] in [labs2[j] for j in np.argsort(S2[k])[:5]] for k,x in enumerate(ev2)]),'sec',time.time()-t0,flush=True)
np.savez('/tmp/msw100-canonical-piece-validation.npz',S=S,Sdba=S2,labs=np.array(labs),true=np.array([x['true'] for x in ev]))
