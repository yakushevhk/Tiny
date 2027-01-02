# Validation-only evaluation/fusion of alltrain exact teacher-aligned piece-compositional rules.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
import build_teacher_rules as B
from build_rule_artifacts import readwav
B.uv_detail=TM.uv_detail_loose_energy
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=[rows[i]['label'] for i in validx]
art=json.load(open('/tmp/rules-msw100-alltrain-pieces-compositional.json'));templates=[{'label':x['label'],'frames':np.array(x['frames'],float)} for x in art['lexicon']]
t0=time.time();feats=[None]*len(rows)
for i in validx:feats[i]=B.uv_detail(readwav(rows[i]['path']),'uv','cep-energy')[0]
ev,labs,S=SM.evaluate(rows,feats,templates,'validation');acc=np.mean([x['correct'] for x in ev]);top5=np.mean([x['true'] in [labs[j] for j in np.argsort(S[k])[:5]] for k,x in enumerate(ev)])
print('pieces raw',acc,'top5',top5,'sec',time.time()-t0,flush=True)
np.savez('/tmp/msw100-alltrain-pieces-validation-scores.npz',S=S,labs=np.array(labs),true=np.array(true))
zs=np.load('/tmp/msw100-alltrain-k1-validation.npz',allow_pickle=True);Ss=zs['S'];slabs=[str(x) for x in zs['labs']]
assert slabs==list(labs)
def zrow(A):return (A-A.mean(1,keepdims=True))/(A.std(1,keepdims=True)+1e-9)
res=[]
for w in np.linspace(0,1,41):
 Z=(1-w)*zrow(Ss)+w*zrow(S);pred=np.argmin(Z,1);a=np.mean([true[i]==labs[j] for i,j in enumerate(pred)]);res.append((float(a),float(w)))
print('fusion sweep best',sorted(res,reverse=True)[:10],flush=True)
print('fusion table',res,flush=True)
