# Validation-only three-way fusion: causal whole-word DTW + teacher phone-composite + teacher piece-composite.
import sys,json,numpy as np
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
import build_teacher_rules as B
from build_rule_artifacts import readwav
B.uv_detail=TM.uv_detail_loose_energy
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=[rows[i]['label'] for i in validx]
feats=[None]*len(rows)
for i in validx:feats[i]=B.uv_detail(readwav(rows[i]['path']),'uv','cep-energy')[0]
def evalart(path):
 art=json.load(open(path));templates=[{'label':x['label'],'frames':np.array(x['frames'],float)} for x in art['lexicon']];ev,labs,S=SM.evaluate(rows,feats,templates,'validation');return labs,S,np.mean([x['correct'] for x in ev])
labs1,Sp,a1=evalart('/tmp/rules-msw100-alltrain-teacher-compositional.json');labs2,Ss2,a2=evalart('/tmp/rules-msw100-alltrain-pieces-compositional.json');print('phone',a1,'pieces',a2)
zs=np.load('/tmp/msw100-alltrain-k1-validation.npz',allow_pickle=True);Sw=zs['S'];labs=[str(x) for x in zs['labs']];assert list(labs1)==labs and list(labs2)==labs
def zr(A):return (A-A.mean(1,keepdims=True))/(A.std(1,keepdims=True)+1e-9)
Zw,Zp,Zc=zr(Sw),zr(Sp),zr(Ss2);best=[]
for ww in np.linspace(.4,1,11):
 for wp in np.linspace(0,.5,11):
  wc=1-ww-wp
  if wc<0:continue
  Z=ww*Zw+wp*Zp+wc*Zc;pred=np.argmin(Z,1);acc=np.mean([true[i]==labs[j] for i,j in enumerate(pred)]);best.append((float(acc),float(ww),float(wp),float(wc)))
print('best',sorted(best,reverse=True)[:15])
np.savez('/tmp/msw100-alltrain-phone-piece-validation-scores.npz',Sp=Sp,Sc=Ss2,labs=np.array(labs),true=np.array(true))
