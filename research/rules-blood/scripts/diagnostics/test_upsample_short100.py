# Validation-only test whether interpolating very short/fast utterances improves DTW alignment resolution.
import sys,pickle,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import importlib.util
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');feats=pickle.load(open('/tmp/msw100-alltrain-speech-feats.pkl','rb'))
art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-hybrid-variance.json'));templates=art['templates'];labs=[x['label'] for x in templates];true=np.array([x['label'] for x in rows]);labix=np.array([labs.index(x) for x in true]);vaidx=np.array([i for i,x in enumerate(rows) if x['split']=='validation'])
def resamp(f,n):
 if len(f)>=n:return f
 pos=np.linspace(0,len(f)-1,n);lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,len(f)-1);t=(pos-lo)[:,None];return f[lo]*(1-t)+f[hi]*t
T,TL=HB.packfixed([np.array(x['frames'],dtype=np.float64) for x in templates],120);V,_=HB.packfixed([np.array(x['variance'],dtype=np.float64) for x in templates],120);t0=time.time()
for minlen in [0,10,15,20,25,30,40]:
 ff=[resamp(feats[i],minlen) if minlen else feats[i] for i in vaidx];X,L=HB.packfixed(ff,120);S=HB.eval_weighted(X,L,T,TL,V,.3,8);pred=np.argmin(S,1);acc=np.mean(pred==labix[vaidx]);fast=np.array([len(feats[i])<12 for i in vaidx]);print('minlen',minlen,'acc',acc,'fastacc',np.mean(pred[fast]==labix[vaidx][fast]),'nfast',fast.sum(),'sec',time.time()-t0,flush=True)
