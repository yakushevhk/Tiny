# Speech-only whole-word DTW neighbor-competition oracle on true continuous intervals.
# This is a baseline/control for whether temporal whole-word shape separates morphological neighbors
# where teacher-derived compositional Gaussians currently fail.
import sys,json,pickle
import numpy as np
from numba import njit
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from test_neighbor_oracle_competition import intervals
@njit(cache=True)
def dtwcost(A,Bm,w):
 n=len(A);m=len(Bm);INF=1e30
 band=max(10,abs(n-m)+4,int(max(n,m)*w))
 D=np.full((n+1,m+1),INF);D[0,0]=0.0
 for i in range(1,n+1):
  lo=max(1,int(round(i*m/n))-band);hi=min(m,int(round(i*m/n))+band)
  for j in range(lo,hi+1):
   x=A[i-1];y=Bm[j-1];c=0.0
   for d in range(len(x)):
    z=x[d]-y[d];c+=z*z
   a=D[i-1,j];b=D[i,j-1];cc=D[i-1,j-1]
   best=a
   if b<best:best=b
   if cc<best:best=cc
   D[i,j]=c+best
 return D[n,m]/(n+m)

def base13(path):
 base,ta,tb=B.uv_detail(readwav(path),'uv','cep-energy',trim_rel=0.02,trim_pad=6)
 w=np.array([1.0]*5+[0.55]*8);return (base[:,:13]*w).astype(np.float32),ta,tb

def main():
 art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-speech-dtw.json'))
 temps={}
 for t in art['templates']:temps.setdefault(t['label'],[]).append(np.array(t['frames'],dtype=np.float32))
 neigh=pickle.load(open('/tmp/antilexicon-neighbors-msw100.pkl','rb'))['neighbors']
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 res=[]
 def cost(w,Z):
  if w not in temps:return 1e30
  return min(dtwcost(Z,t,0.25) for t in temps[w])
 for r in rows:
  Z,ta,tb=base13(r['path'])
  for w,ea,eb in intervals(r,traces[r['id']]):
   if w not in neigh or w not in temps:continue
   fa=max(0,int(round(ea*4-14-ta))-10-4);fb=min(len(Z),max(fa+2,int(round(eb*4-14-ta))-10+4));Zi=Z[fa:fb]
   if len(Zi)<4:continue
   tc=cost(w,Zi);comps=[]
   for x in neigh[w][:12]:
    cc=cost(x['word'],Zi)
    if cc<1e20:comps.append((cc,x['word']))
   if comps:
    bc,bw=min(comps);res.append((tc-bc,tc,bc,w,bw,len(Zi)))
 margins=np.array([x[0] for x in res])
 print({'n':len(res),'targetwin':float(np.mean(margins<=0)),'median_margin':float(np.median(margins)),'examples':sorted(res,key=lambda x:x[0],reverse=True)[:10]})
if __name__=='__main__':main()
