# Validation-only comparison: exact teacher-aligned BPE piece units versus proportionally mapped phone groups.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
import build_teacher_rules as B
from build_rule_artifacts import readwav
OUT='/home/ubuntu/repos/Tiny/research/rules-blood';B.uv_detail=TM.uv_detail_loose_energy
rows=SM.load_rows(OUT+'/data/msw-ru-100-train80-manifest.jsonl');train=[x for x in rows if x['split']=='train'];validx=[i for i,x in enumerate(rows) if x['split']=='validation']
t0=time.time();print('start',flush=True)
zt=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);Sold=zt['S'];true=[str(x) for x in zt['true']]
feats=[None]*len(rows)
for i in validx:feats[i]=B.uv_detail(readwav(rows[i]['path']),'uv','cep-energy')[0]
for unit_context in ['none','position','tri']:
 units,lex,used,missing=B.extract_segments(train,'/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80',offset=-22,method='activation-center-flux',delta_mode='segment',unit_context=unit_context,normalize_mode='uv',feature_mode='cep-energy',unit_space='pieces',pron=None)
 print('extracted',unit_context,'units',len(units),'used',len(used),'missing',len(missing),'sec',time.time()-t0,flush=True)
 protos=B.build_prototypes(units,1,None);templates,missing_units=B.compose_lexicon(lex,protos,1,unit_context)
 ev,labs,S=SM.evaluate(rows,feats,templates,'validation');acc=sum(x['correct'] for x in ev)/len(ev);top5=sum(x['true'] in [labs[j] for j in np.argsort(S[k])[:5]] for k,x in enumerate(ev))/len(ev)
 print('pieces',unit_context,'acc',acc,'top5',top5,'missing_units',len(missing_units),'sec',time.time()-t0,flush=True)
 np.savez(f'/tmp/msw100-pieces-{unit_context}-validation.npz',S=S,labs=np.array(labs),true=np.array([x['true'] for x in ev]))
