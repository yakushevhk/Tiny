import sys,pickle,numpy as np,time,os
sys.path.insert(0,'/tmp')
import row_duration_scan_lib
from test_residual_scoring import resid
from test_posterior_scan_row0 import posterior_scores

def build(sel,tag='xms2',per=3,topn=20,maxarcs=None):
 if maxarcs is None:maxarcs=int(os.environ.get('MAXARCS','500'))
 import glob
 fs=glob.glob(f'/tmp/canonpost-{sel}-k*-prior2.0-wip5-pdur1.0-hy0-hd0-rb1{tag}-ct.pkl')
 artpath=fs[0]
 art=pickle.load(open(artpath,'rb'))
 pm=pickle.load(open('/tmp/cont-phonephase-posterior-pca32-cw0.pkl','rb'))
 row=row_duration_scan_lib.build_row(sel,['что']);P=posterior_scores(row['Z'],pm)
 refs=pickle.load(open('/tmp/fleurs-cont-validation-fullrefs.pkl','rb'))['rows'][sel]
 cands=[];vocab=art['vocab'];mn=art['marginnow'];st=art['startnow']
 for wi,w in enumerate(vocab):
  ends=np.where(np.isfinite(mn[:,wi]))[0]
  if not len(ends):continue
  order=ends[np.argsort(mn[ends,wi])[::-1]]
  # prefer high-margin arcs but retain boundary diversity; one candidate per end already
  chosen=[]
  m2=art.get('margin2now');s2=art.get('start2now')
  variants=[]
  for e in order:
   variants.append((float(mn[e,wi]),int(st[e,wi]),int(e)))
   if m2 is not None and s2 is not None and np.isfinite(m2[e,wi]) and int(s2[e,wi])>=0:
    variants.append((float(m2[e,wi]),int(s2[e,wi]),int(e)))
  variants.sort(reverse=True)
  for ma,ss,e in variants:
   if ma<=0 and len(chosen)>=5:continue
   if ss<0:continue
   # suppress only exact boundary duplicates; alternative starts at the same end
   # are the controlled variable exported by the multi-start decoder.
   if any(ss==sa and int(e)==ee for sa,ee,ma0 in chosen):continue
   chosen.append((ss,int(e),float(ma)))
   if len(chosen)>=topn:break
  for a,b,ma in chosen:cands.append({'w':w,'a':a,'b':b,'margin':ma})
 # global cap preserving margin rank
 cands=sorted(cands,key=lambda x:x['margin'],reverse=True)[:maxarcs]
 t0=time.time();out=[]
 for i,c in enumerate(cands):
  try:
   r,raw,lc,oc=resid(row,pm,P,c['w'],c['a'],c['b'],per=per)
   c=dict(c);c['residual']=float(r);c['raw']=float(raw);c['loopcost']=float(lc);c['respf']=float(r/max(1,c['b']-c['a']+1));out.append(c)
  except Exception as e:
   pass
 print('built',sel,len(out),'of',len(cands),'sec',time.time()-t0)
 Z=row['Z'];e=Z[:,30].astype(np.float32);rr=np.zeros_like(e)
 for tt in range(len(e)):
  aa=max(0,tt-5);bb=min(len(e),tt+6);rr[tt]=e[aa:bb].max()-e[aa:bb].min()
 speech=np.clip((rr-0.2)/0.4,0,1).astype(np.float32)
 obj={'sel':sel,'candidates':out,'events':art['events'],'refs':refs,'vocab':vocab,'config':art.get('config'),'speech':speech}
 op=f'/tmp/reslat-{sel}-{tag}.pkl';pickle.dump(obj,open(op,'wb'));print('saved',op)
 # concise oracle report
 for w,ra,rb in refs:
  if w not in vocab:continue
  corr=[]
  for c in out:
   if c['w']==w and abs(c['a']-ra)<=25 and abs(c['b']-rb)<=25:corr.append(c)
  if corr:
   best=min(corr,key=lambda c:c['residual'])
   comp=[c for c in out if c['w']!=w and not(c['b']<best['a']-1 or c['a']>best['b']+1)]
   bc=min(comp,key=lambda c:c['residual']) if comp else None
   print('REF',w,'correct',best['a'],best['b'],round(best['residual'],1),'comp', (bc['w'],bc['a'],bc['b'],round(bc['residual'],1)) if bc else None)
 print('LOWRES')
 for c in sorted(out,key=lambda c:c['residual'])[:20]:print(c['w'],c['a'],c['b'],round(c['residual'],1),'m',round(c['margin'],1))
 return obj
if __name__=='__main__':
 rows=[int(z) for z in (sys.argv[1:] or os.environ.get('SEL','0').split(','))]
 for x in rows:build(x,tag=os.environ.get('TAG','xms2'))
