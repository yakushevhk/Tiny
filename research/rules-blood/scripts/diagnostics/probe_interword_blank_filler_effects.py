# Controlled row1 probe: low-energy filler vs low+explicit teacher blank/transition filler.
import os,sys,pickle,numpy as np
os.environ['SELIDX']='1';os.environ['BEAMTAG']='asc01lowidx';os.environ['FULLVOCAB']='1';os.environ['VASCALE']='0.05';os.environ.setdefault('FORCEBACKOFF','one')
src=open('/tmp/eval_lattice_duration_verifier_broad.py').read().split('for ii in indices:')[0]
exec(src)

def mixprep(fm,Z):
 mu=fm['means'].astype(np.float32);var=np.maximum(fm['variances'],1e-5).astype(np.float32);iv=1/var;logn=np.log(var).astype(np.float32);lw=fm['log_weights'].astype(np.float32)
 d=Z[:,None,:]-mu[None,:,:]
 ll=lw[None,:]-0.5*(logn[None,:]+d*d*iv[None,:]).sum(axis=2)
 return (-ll.max(axis=1)).astype(np.float32)
lowm=pickle.load(open('/tmp/fleurs-lowenergy-filler-robust22-kmeans16.pkl','rb'))
blm=pickle.load(open('/tmp/fleurs-interword-blank-transition-filler-kmeans16.pkl','rb'))
rid='ru-0006-1587'
words=['в','этом','этому','сезоне','более','у','же','было','сообщено','сообщил','заболевания','заболеваниях']
words=[w for w in words if w in entries]
st=prepare_candidates(pk,rid,words);ctxcost=context_cost_matrix(st['Z'],ctxcomp)
lex=st['lex'];Z=st['Z']
positions={'заболевания':222,'заболеваниях':233,'в':240,'этом':261,'этому':260,'сезоне':329,'более':329,'у':283,'же':309,'было':346,'сообщено':397,'сообщил':397}
lowcache=mixprep(lowm,Z);blankcache=mixprep(blm,Z);comb=np.minimum(lowcache,blankcache)
def scanword(w,t,fcache):
 ci=st['cand'].index(w);ids=np.where(lex['wid']==ci)[0].astype(np.int64)
 if not len(ids):return None
 phonepos=(lex['depth'][ids]//2).astype(np.int64);nph=len(entries[w]);scans=[]
 for dur in sorted(set([max(10,4*nph),max(12,5*nph),max(14,6*nph)])):
  for off in (-5,0,5):
   bb=int(round(t+off));aa=bb-dur;lo=max(0,aa-15);hi=min(len(Z),bb+16)
   if hi-lo<8:continue
   inc=context_loop_fast_cost(ctxcost[lo:hi],ctxcomp,phonepen=pp,enter=0.0,costscale=ascale,restartpen=restart,midstartpen=mid)[1].astype(np.float32)
   ff=np.minimum(fcache[lo:hi]*ascale,inc).astype(np.float32);cc=st['cost'][lo:hi]
   ac,rs,re,odur,pcost,pfill=scanword_lookup_trace_dur_cost(cc,ids,phonepos,ff,nph)
   scans.append((float(ac),int(rs+lo),int(re+lo)))
 return max(scans) if scans else None
print('word low blankcomb delta interval')
for w in words:
 a0=scanword(w,positions[w],lowcache);a1=scanword(w,positions[w],comb)
 print(w,a0,a1,round((a1[0]-a0[0]) if a0 and a1 else 999,2))
