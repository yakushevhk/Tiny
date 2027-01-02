# localized scan of short function word v at pseudo-phone-supported positions row1
import os,numpy as np,pickle
os.environ['SELIDX']='1';os.environ['BEAMTAG']='asc01lowidx';os.environ['FULLVOCAB']='1';os.environ['VASCALE']='0.05';os.environ.setdefault('FORCEBACKOFF','one')
src=open('/tmp/eval_lattice_duration_verifier_broad.py').read().split('for ii in indices:')[0]
exec(src)
st=prepare_candidates(pk,'ru-0006-1587',['в'])
ctxcost=context_cost_matrix(st['Z'],ctxcomp)
w='в';ids_by={w:np.where(st['lex']['wid']==0)[0].astype(np.int64)}
for t in [233,250,276,284]:
 scans=[];nph=len(entries[w]);ids=ids_by[w];phonepos=(st['lex']['depth'][ids]//2).astype(np.int64)
 for dur in sorted(set([max(10,4*nph),max(12,5*nph),max(14,6*nph)])):
  for off in (-8,-5,0,5,8):
   bb=int(round(t+off));aa=bb-dur;lo=max(0,aa-15);hi=min(len(st['Z']),bb+16)
   zz=st['Z'][lo:hi];flow=prep_filler(pk['prepfill'](zz))*ascale
   inc=context_loop_fast_cost(ctxcost[lo:hi],ctxcomp,phonepen=pp,enter=0.0,costscale=ascale,restartpen=restart,midstartpen=mid)[1].astype(np.float32)
   ff=np.minimum(flow,inc).astype(np.float32);cc=st['cost'][lo:hi]
   ac,rs,re,odur,pcost,pfill=scanword_lookup_trace_dur_cost(cc,ids,phonepos,ff,nph)
   scans.append((float(ac),int(rs+lo),int(re+lo),dur,off,list(map(int,odur)),list(map(lambda x:round(float(x),1),pcost))))
 print(t,sorted(scans,reverse=True)[:6])
