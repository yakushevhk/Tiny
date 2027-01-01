# VTLN-style frequency-warp probe: does per-instance mel-filterbank frequency warping
# improve cross-speaker minimal-pair discrimination? Proper non-cheating protocol:
# one warp factor per instance chosen by the globally best match across all candidates.
import sys,json,numpy as np,pickle,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
sys.path.insert(0,'/tmp')
import msc_features as M
from build_rule_artifacts import readwav
from eval_isolated_template import dtw_cost
PAIRS=[('был','было'),('который','которые'),('эта','это'),('наша','нашей')]
PAIRS_FLAT=sorted(set(w for p in PAIRS for w in p))
def melhz(f):return 2595.0*np.log10(1.0+f/700.0)
def hzmel(m):return 700.0*(10.0**(m/2595.0)-1.0)
def fb_warped(alpha):
 freqs=np.arange(M.FFT_LEN//2+1)*M.SR/M.FFT_LEN
 lo,hi=20.0,8000.0
 ms=np.linspace(melhz(lo),melhz(hi),M.BANDS+2)
 cfs=hzmel(ms)/alpha  # warp: alpha<1 shifts analysis up in frequency content capture
 fb=np.zeros((M.BANDS,M.FFT_LEN//2+1))
 for b in range(M.BANDS):
  l,c,r=cfs[b],cfs[b+1],cfs[b+2]
  for i,f in enumerate(freqs):
   if l<f<=c:fb[b,i]=(f-l)/(c-l)
   elif c<f<r:fb[b,i]=(r-f)/(r-c)
 return fb
def feat_warp(x,fb):
 x=np.asarray(x,dtype=np.float64)
 if len(x)<M.FRAME_LEN:return np.zeros((0,M.BANDS))
 y=np.empty_like(x);y[0]=x[0];y[1:]=x[1:]-M.PREEMPH*x[:-1]
 nfr=1+(len(x)-M.FRAME_LEN)//M.HOP
 idx=np.arange(nfr)[:,None]*M.HOP+np.arange(M.FRAME_LEN)[None,:]
 fy=y[idx]
 spec=np.abs(np.fft.rfft(fy*M.HAM[None,:],M.FFT_LEN,axis=1))**2
 le=np.log(np.maximum(spec@fb.T,1e-12))
 # speech-anchored normalize
 ms=np.mean((x[idx])*2,axis=1) if False else np.mean(x[idx]**2,axis=1)
 ee=np.log(ms+1e-15);thr=np.quantile(ee,0.6);am=ee>=thr
 mu=le[am].mean(0);sd=le[am].std(0)+1e-6
 base=(le-mu)/sd
 # trim speech
 ref=float(np.quantile(ee,0.98));ids=np.where(ee>=ref+np.log(1e-9))[0]
 if len(ids)==0:return base.astype(np.float32)
 a=max(0,int(ids[0])-6);b=min(len(base),int(ids[-1])+7)
 return base[a:b].astype(np.float32)
def main():
 rows=[json.loads(l) for l in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')]
 rows=[r for r in rows if r['label'] in PAIRS_FLAT]
 warps=[0.88,0.94,1.0,1.06,1.12]
 fbs={a:fb_warped(a) for a in warps}
 cache='/tmp/vtln-cache.pkl'
 if os.path.exists(cache):
  data=pickle.load(open(cache,'rb'))
 else:
  data={}
  for r in rows:
   x=readwav(r['path'])
   data[r['id']]=(r['label'],r['split'],{a:feat_warp(x,fb).astype(np.float16) for a,fb in fbs.items()})
  pickle.dump(data,open(cache,'wb'))
 print('rows',len(data),flush=True)
 # protocol A: fixed warp 1.0 baseline; protocol B: per-instance oracle-free warp selection by global best match cost
 for proto in ('fixed','warpselect'):
  tott=0;totc=0;per=[]
  for wa,wb in PAIRS:
   trs=[(lbl,F[1.0 if proto=='fixed' else None]) for rid,(lbl,sp,F) in data.items() if sp=='train' and lbl in (wa,wb)] if proto=='fixed' else None
   if proto=='fixed':
    pass
   tes=[(rid,lbl,F) for rid,(lbl,sp,F) in data.items() if sp=='validation' and lbl in (wa,wb)]
   correct=0;total=0
   for rid,true,F in tes:
    best=None;bl=None;bw=None
    if proto=='fixed':
     for rid2,(lbl,sp,T) in data.items():
      if sp!='train' or lbl not in (wa,wb):continue
      v=dtw_cost(T[1.0].astype(np.float32),F[1.0].astype(np.float32),8.0)
      if best is None or v<best:best=v;bl=lbl;bw=1.0
    else:
     # one warp per instance: choose warp whose best match cost is minimal, then label
     for a in warps:
      fa=F[a].astype(np.float32)
      for rid2,(lbl,sp,T) in data.items():
       if sp!='train' or lbl not in (wa,wb):continue
       v=dtw_cost(T[a].astype(np.float32),fa,8.0)
       if best is None or v<best:best=v;bl=lbl;bw=a
    total+=1;correct+=int(bl==true)
   tott+=total;totc+=correct;per.append(round(correct/max(1,total),2) if total else None)
  print(proto,'total',round(totc/max(1,tott),3),per)
if __name__=='__main__':main()
