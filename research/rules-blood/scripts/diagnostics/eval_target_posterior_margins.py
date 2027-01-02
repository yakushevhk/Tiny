# Target posterior-margin diagnostic on compact scan lattices.
import sys,os,pickle,glob,re,numpy as np
sys.path.insert(0,'/tmp')
os.environ.setdefault('OUTTAG','compositionalc')
import eval_scanpath_fast as sp
import eval_lattice_posterior_verify as ep
meta=pickle.load(open('/tmp/beammeta-asc01lowidx.pkl','rb'))
def overlap(a,b,c,d):return max(0,min(b,d)-max(a,c)+1)/max(1,min(b-a+1,d-c+1))
for ii in [int(x) for x in os.environ.get('ROWS','0,1,2,3,4,5').split(',')]:
 p=f'/tmp/lattice-compositionalc-{ii}.pkl'
 if not os.path.exists(p):continue
 ep.rows[ii]=pickle.load(open(p,'rb'));arr=sp.build(ii,'mean',1)
 if arr is None:continue
 cc,start,end,asc,uni,pairfull=arr;beta=float(os.environ.get('BETA','0.5'));wip=float(os.environ.get('WIP','2'));maxov=12;ovp=1
 node=asc-wip-beta*uni
 alpha,parent,om=ep.lattice_dp(start,end,node.astype(np.float32),pairfull,maxov,ovp,beta,-1)
 withs=alpha+om;best=float(np.max(alpha))
 print('MROW',ii,'n',len(cc),flush=True)
 refs=meta.get(ii,{}).get('refs',[])
 for w,a,b in refs:
  arr2=[(float(withs[k]-best),cc[k]['start'],cc[k]['finish'],float(cc[k]['asc'])) for k,z in enumerate(cc) if z['word']==w and overlap(z['start'],z['finish'],a,b)>=.25]
  print(' MREF',w,(a,b),sorted(arr2,reverse=True)[:3],flush=True)
 # strongest false target margins by word identity (not overlapping correct refs well)
 seen={}
 for k,z in enumerate(cc):
  if z['word'] not in ep.targets:continue
  good=any(z['word']==rw and overlap(z['start'],z['finish'],ra,rb)>=.3 for rw,ra,rb in refs)
  if good:continue
  key=z['word'];val=float(withs[k]-best)
  if key not in seen or val>seen[key][0]:seen[key]=(val,z['start'],z['finish'],float(z['asc']))
 print(' MFALSE',sorted(seen.values(),reverse=True)[:12],flush=True)
