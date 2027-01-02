# Row-level cached preparation for duration-constrained target scanning.
import sys,pickle,glob,os,numpy as np,json
sys.path.insert(0,'/tmp')
os.environ.setdefault('FEATCTX','2')
os.environ.setdefault('SCANMODEL','/tmp/triphone-cw22-combined16-ctx2-off14-sref.pkl')
os.environ.setdefault('SCANPMF','/tmp/fleurs-phone-backoff-cw22-ctx2-off14-sref-mix16.pkl')
import probe_boundback_scan as pb
try:
 from explicit_russian_g2p import variants as g2p_variants
except Exception:g2p_variants=None
from scanword_duration_explicit_lib import robust_duration_cost_matrix

def _ctxslice_arr(x,cwin,cw,base=15):
 keep=[]
 for b in range(cwin-cw,cwin+cw+1):keep.extend(range(b*base,(b+1)*base))
 return x[...,keep]

def sliced_mix_cost(Z,path):
 q=pickle.load(open(path,'rb'));base=15;cw=(Z.shape[1]//base)//2;src=(q['means'].shape[-1]//base)//2
 means=q['means'].astype(np.float32);variances=q['variances'].astype(np.float32)
 if means.shape[-1]!=Z.shape[1]:
  base2=means.shape[-1]//(2*src+1) if (2*src+1)>0 else base
  if base2*(2*cw+1)!=Z.shape[1] or means.shape[-1]%(2*src+1)!=0:return np.zeros(len(Z),dtype=np.float32)
  means=_ctxslice_arr(means,src,cw,base2);variances=_ctxslice_arr(variances,src,cw,base2)
  if means.shape[-1]!=Z.shape[1]:return np.zeros(len(Z),dtype=np.float32)
 elif src!=cw:means=_ctxslice_arr(means,src,cw,base);variances=_ctxslice_arr(variances,src,cw,base)
 vv=np.maximum(variances,1e-5);d=Z[:,None,:].astype(np.float32)-means[None,:,:]
 ll=q['log_weights'].astype(np.float32)[None,:]-0.5*(np.log(vv).sum(axis=1)[None,:]+np.sum(d*d*(1/vv)[None,:,:],axis=2))
 return (-np.max(ll,axis=1)).astype(np.float32)

def build_row(ii,words):
 fs=glob.glob(f"/tmp/beam-config-fix01lowidx{ii}-*.pkl") or glob.glob(f"/tmp/beam-config-asc01lowidx{ii}-*.pkl");x=pickle.load(open(fs[0],'rb'));rid=x['row']
 ent=dict(pb.g['entries'])
 for w in words:
  if w not in ent and w in pb.g['allentries']:ent[w]=pb.g['allentries'][w]
  if w not in ent and g2p_variants:
   vv=g2p_variants(w)
   if vv:ent[w]=vv[-1]
 st=pb.g['prepare_candidates']({**pb.g['pk'],'entries':ent},rid,sorted(set(words)))
 Z=st['Z']
 if os.environ.get('PIECEFEAT','0')!='0':
  import piece_frontend
  Z,_,_=piece_frontend.build_Z(f"/tmp/tiny-fleurs-validation/{rid}.wav")
 ascale=pb.g['ascale'];flow=sliced_mix_cost(Z,'/tmp/fleurs-lowenergy-filler-robust22-kmeans16.pkl')*ascale
 cmc=pickle.load(open('/tmp/triphone-cw22-one16-ctx2-off14-sref.pkl','rb'))
 import numpy as _np
 pbx=_np.load('/tmp/ruwiki-mfa-phone-bigram.npz');pindx={str(p):i for i,p in enumerate(pbx['phones'])}
 ctxcomp2=pb.g['compile_context_loop'](cmc,(pindx,pbx['costs'].astype(np.float32)),per=2)
 ctxcost=pb.g['context_cost_matrix'](Z,ctxcomp2)
 inc=pb.g['context_loop_fast_cost'](ctxcost,pb.g['ctxcomp'],phonepen=20.0,enter=0.0,costscale=ascale,restartpen=0.0,midstartpen=1000000.0)[1].astype(np.float32)
 iw=pb.g['interword_filler_cost'](Z)*ascale
 ff=np.minimum(np.minimum(flow,inc),iw).astype(np.float32)
 return {'st':st,'Z':Z,'ff':ff,'entries':ent,'T':len(ff)}

def word_scan_inputs(row,w):
 st=row['st'];cand=st['cand'];lex=st['lex']
 ids=np.where(lex['wid']==cand.index(w))[0].astype(np.int64)
 cost=np.ascontiguousarray(st['cost'][:,ids]).copy()
 seq=np.arange(len(ids),dtype=np.int64)
 pp=(lex['depth'][ids]//2).astype(np.int64)
 dm=robust_duration_cost_matrix(row['entries'][w],pb.g['durstats'],24,0.5)
 return cost,seq,pp,row['ff'],dm
