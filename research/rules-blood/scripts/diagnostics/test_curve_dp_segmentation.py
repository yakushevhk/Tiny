# Compare raw TDT event spans with token/blank-curve constrained DP segmentation.
import sys,json,numpy as np,time
from numba import njit
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_fleurs_phone_rules import piece_groups
@njit(cache=True)
def curve_dp(tok,blk):
 n=tok.shape[0];T=tok.shape[1];S=2*n+1;neg=-1e100
 pref=np.zeros((S,T+1))
 for s in range(S):
  u=s//2
  for t in range(T):
   v=blk[u,t] if s%2==0 else tok[u,t]
   if not np.isfinite(v):v=-20.0
   pref[s,t+1]=pref[s,t]+v
 dp=np.full((S+1,T+1),neg);bps=np.full((S+1,T+1),-1,np.int8);bpi=np.zeros((S+1,T+1),np.int32)
 dp[0,0]=0.0
 for s in range(S):
  minlen=0 if s%2==0 else 1
  for i in range(T+1):
   if dp[s,i]<=neg/2:continue
   for j in range(i+minlen,T+1):
    val=dp[s,i]+pref[s,j]-pref[s,i]
    if val>dp[s+1,j]:dp[s+1,j]=val;bps[s+1,j]=s;bpi[s+1,j]=i
 if dp[S,T]<=neg/2:return np.zeros((0,3),np.int32),-neg
 # backtrack
 count=0;s=S;i=T
 while s>0:
  ps0=bps[s,i]
  if ps0%2==1:count+=1
  ps=bps[s,i];i=bpi[s,i];s=ps
 outi=np.zeros((count,3),np.int32);s=S;i=T;pos=count-1
 while s>0:
  ps=bps[s,i];pi=bpi[s,i]
  if ps%2==1:
   outi[pos,0]=ps//2;outi[pos,1]=pi;outi[pos,2]=i;pos-=1
  i=pi;s=ps
 return outi,dp[S,T]

def segment_file(fp):
 x=json.load(open(fp));tok,blk,T=B.curves(x);arr,score=curve_dp(tok.astype(np.float32),blk.astype(np.float32))
 return x,arr,score

def main():
 rows=[]
 for line in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl'):
  r=json.loads(line);rows.append(r)
 rawdur=[];cdur=[];examples=[];t0=time.time()
 for r in rows:
  x,arr,score=segment_file(r['prefix']+'.final.json')
  if len(arr)==0:continue
  ev=[z for z in x.get('forced_events',[]) if not z.get('blank')];pieces=[z['piece'] for z in ev];groups=piece_groups(pieces);words=r['normalized_text'].split();bounds={int(z[0]):(int(z[1]),int(z[2])) for z in arr}
  prev=0;rawsegs=[]
  for e in ev:rawsegs.append((prev,int(e['frame'])+1));prev=int(e['frame'])+1
  for wi,(ga,gb) in enumerate(groups):
   if wi>=len(words) or gb-1 not in bounds:continue
   ca=bounds[ga][0];cb=bounds[gb-1][1];ra=rawsegs[ga][0];rb=rawsegs[gb-1][1]
   rd=(rb-ra)*4;cd=(cb-ca)*4;rawdur.append(rd);cdur.append(cd)
   if rd<=20 or cd<=20:examples.append((r['id'],words[wi],rd,cd,ra,rb,ca,cb))
 print('rows',len(rows),'words',len(rawdur),'sec',time.time()-t0)
 print('raw dur mean/med/q10/q90',np.mean(rawdur),np.median(rawdur),np.quantile(rawdur,.1),np.quantile(rawdur,.9))
 print('curve dur mean/med/q10/q90',np.mean(cdur),np.median(cdur),np.quantile(cdur,.1),np.quantile(cdur,.9))
 print('short examples',examples[:30])
if __name__=='__main__':main()
