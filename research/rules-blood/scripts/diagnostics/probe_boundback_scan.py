# Controlled exact-boundary vs boundary-marginalized scan probe.
# Compares the same continuous rows/words/filler/duration model; only the lexical
# edge-context representation changes.
import os,sys,pickle,glob,numpy as np
os.environ.setdefault('TRIMREL','1e-9')
os.environ.setdefault('VASCALE','0.05')
os.environ.setdefault('FORCEBACKOFF','exact')
os.environ.setdefault('ONEMODE','right')
os.environ.setdefault('FULLVOCAB','1')
os.environ.setdefault('SCANLM','/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz')
src=open('/tmp/eval_lattice_fullspan.py').read().split('allout=[]')[0]
g={'__name__':'probeinit'}
exec(src,g)
from scanword_duration_explicit_lib import scanword_lookup_duration_explicit,robust_duration_cost_matrix
try:
 from explicit_russian_g2p import variants as g2p
except Exception:g2p=None

def scan_row(ii,words,boundback):
 os.environ['BOUNDBACK']='1' if boundback else '0'
 fs=glob.glob(f"/tmp/beam-config-fix01lowidx{ii}-*.pkl")
 x=pickle.load(open(fs[0],'rb'));rid=x['row']
 ent=dict(g['entries'])
 for w in words:
  if w not in ent and w in g['allentries']:ent[w]=g['allentries'][w]
  if w not in ent and g2p:
   vv=g2p(w)
   if vv:ent[w]=vv[-1]
 st=g['prepare_candidates']({**g['pk'],'entries':ent},rid,words)
 Z=st['Z'];zz=Z;ascale=g['ascale']
 flow=g['prep_filler'](g['pk']['prepfill'](zz))*ascale
 ctxcost=g['context_cost_matrix'](Z,g['ctxcomp'])
 inc=g['context_loop_fast_cost'](ctxcost,g['ctxcomp'],phonepen=float(os.environ.get('VPP','20')),enter=0.0,costscale=ascale,restartpen=0.0,midstartpen=float(os.environ.get('VMID','1000000')))[1].astype(np.float32)
 iw=g['interword_filler_cost'](zz)*ascale
 ff=np.minimum(np.minimum(flow,inc),iw).astype(np.float32)
 out={}
 for w in words:
  if w not in st['cand']:out[w]=None;continue
  ids=np.where(st['lex']['wid']==st['cand'].index(w))[0].astype(np.int64)
  wcost=np.ascontiguousarray(st['cost'][:,ids]).copy();wseq=np.arange(len(ids),dtype=np.int64)
  phonepos=(st['lex']['depth'][ids]//2).astype(np.int64)
  dm=robust_duration_cost_matrix(ent[w],g['durstats'],24,0.5)
  ac,rs,re,odur,pcost,pfill=scanword_lookup_duration_explicit(wcost,wseq,phonepos,ff,dm)
  out[w]=(float(ac),int(rs),int(re),list(map(int,odur)))
 return out,x

if __name__=='__main__':
 for ii,words in [(1,['заболевания','заболеваниям','в','этом','сезоне','было','сообщено','сообщены','сообщила','его']),(3,['этому','месту','со','всем','совсем','к','достоинством','его'])]:
  print('ROW',ii)
  for bb in (0,1):
   out,x=scan_row(ii,words,bb)
   print('boundback',bb)
   for w in words:print(w,out.get(w))
  print('refs',x['refs'])
