# Clipped proportional pronunciation segmentation control.
# The activation-derived piece endpoints can exceed the 100 Hz trimmed feature sequence;
# this control clamps them to the actual runtime frontend span before allocating phones.
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');train=[x for x in rows if x['split']=='train'];art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));segbyid={r['id']:r for r in art['provenance']['used_rows']};pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon']
def phone_weight(p):
 if p.endswith('ː'):return 1.9
 if p in {'a','e','i','o','u','ɨ','ə','ɐ','ɪ','ʊ','ɛ'}:return 1.55
 if p in {'ʂ','ʐ','ɕ','ç','x','f','s','sʲ','z','zʲ','s̪','z̪'}:return 1.25
 return 1.0
t0=time.time();targets={};postargets={};clipped=0;lost=0
for x in train:
 r=segbyid[x['id']];base=B.uv_detail(readwav(x['path']),'uv','cep-energy')[0];fa=max(0,min(z[1] for z in r['segments']));fb=min(len(base),max(z[2] for z in r['segments']));clipped+=max(0,max(z[2] for z in r['segments'])-fb);lost+=max(0,-min(z[1] for z in r['segments']))
 phones=[p.casefold() for p in pron[x['label']]['phones']];n=len(phones);L=max(1,fb-fa);weights=np.array([phone_weight(p) for p in phones]);edges=np.rint(np.concatenate([[0],np.cumsum(weights)/weights.sum()*L])).astype(int);edges[0]=0;edges[-1]=L
 for i in range(1,n):edges[i]=max(edges[i],edges[i-1]+1)
 for i in range(n-1,0,-1):edges[i]=min(edges[i],edges[i+1]-1)
 out={};posout={}
 for u,p in enumerate(phones):
  for f in range(fa+edges[u],min(fb,fa+edges[u+1])):out[f]=p;posout[f]=u
 targets[x['id']]=out;postargets[x['id']]=posout
pickle.dump({'targets':targets,'postargets':postargets,'stats':{'ok':len(targets),'clipped_end_frames':clipped,'clipped_start_frames':lost}},open('/tmp/msw100-mfa-uniform-phone-targets-clipped.pkl','wb'))
print('uniform clipped rows',len(targets),'clipped_end_frames',clipped,'clipped_start_frames',lost,'sec',time.time()-t0)
