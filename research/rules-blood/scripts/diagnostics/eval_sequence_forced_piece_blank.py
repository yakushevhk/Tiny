# Forced piece-sequence comparison with explicit internal blank units.
# Tests whether modeling teacher-observed intra-word blanks as their own acoustic
# unit (rather than absorbing them into pieces) rescues correct-chain competition.
import sys,pickle,numpy as np,os,importlib.util
sys.path.insert(0,'/tmp')
import row_duration_scan_lib
import test_canonical_posterior_trie as tt
from scanword_duration_explicit_lib import robust_duration_cost_matrix
from forced_duration_align_lib import forced_duration_cost
spec=importlib.util.spec_from_file_location('tok','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/validate_tokenizer_roundtrip.py');tm=importlib.util.module_from_spec(spec);spec.loader.exec_module(tm)
inv,allpieces=tm.load();allowed=tm.russian_allowed(allpieces,inv['settings'])
BLANK='<filler_high>'
def forms(w,blankmode):
 out=[]
 for surface in (w,w[:1].upper()+w[1:]):
  ids=tm.encode_word(allpieces,allowed,surface)
  if ids:
   pp=[allpieces[i].casefold() for i in ids]
   variants=[pp]
   if blankmode in ('always','optional') and len(pp)>1:
    npos=len(pp)-1
    if blankmode=='always':masks=[(1<<npos)-1]
    else:masks=list(range(1<<min(npos,4)))
    variants=[]
    for mask in masks:
     qq=[]
     for i,p in enumerate(pp):
      if i and (mask>>(i-1))&1:qq.append(BLANK)
      qq.append(p)
     variants.append(qq)
   for v in variants:
    if v not in out:out.append(v)
 return out

def evalseq(row,pm,phstats,words,a,b,per=3,qhi='q80',blankmode='none'):
 best=None
 maxv=max(len(forms(w,blankmode)) for w in words)
 for vi in range(maxv):
  pp=[];ok=True
  for w in words:
   ff=forms(w,blankmode)
   if not ff:ok=False;break
   pp+=ff[min(vi,len(ff)-1)]
  if not ok:continue
  Z=row['Z'][a:b+1].copy();name='+'.join(words);lex=tt.build_canonical_trie([name],{name:pp},per=per)
  emi,emap,free,P,ww=tt.posterior_trie_inputs(Z,lex,pm,0.0,True)
  phcost=np.zeros((lex['nstates'],49),dtype=np.float32)
  for si,p in enumerate(lex['center']):phcost[si]=robust_duration_cost_matrix([p],phstats,48,0.5,'q10',qhi)[0]
  v=forced_duration_cost(emi,emap,lex,phcost,float(os.environ.get('PDURSC','1.0')))
  if best is None or v<best:best=v
 return best

def main():
 try:
  row=row_duration_scan_lib.build_row(7,['что'])
 except Exception:
  import piece_frontend
  Z,_,_=piece_frontend.build_Z('/tmp/tiny-fleurs-validation/ru-0020-1622.wav');row={'Z':Z}
 pm=pickle.load(open(os.environ.get('POST','/tmp/cont-piecephaseblank-posterior-pca64-cw05-snorm-nogap-fh1.pkl'),'rb'))
 phstats=pickle.load(open(os.environ.get('DURSTATS','/tmp/fleurs-piece-duration-stats-exactdur-notrim-gapsplit.pkl'),'rb'))['phones']
 # blank unit duration stats measured from teacher internal blanks
 phstats[BLANK]={'mean':13.7,'std':4.0,'q10':8.0,'q50':16.0,'q90':16.0,'n':301}
 names=list(pm['names'])
 print('model has filler_high:','<filler_high>' in names)
 competitors=[['сша','джордж','буш'],['азербайджан','буш'],['государства'],['государства','государства'],['международного'],['приветствовал'],['заявление'],['это'],['развития'],['буш']]
 blankmode=os.environ.get('BLANKMODE','optional')
 print('blankmode',blankmode)
 for a,b in [(298,446),(462,542),(590,670),(574,590)]:
  print('interval',a,b)
  vals=[]
  for ws in competitors:
   v=evalseq(row,pm,phstats,ws,a,b,3,os.environ.get('DQHI','q80'),blankmode)
   if v is not None:vals.append((v,'+'.join(ws)))
  for v,n in sorted(vals)[:8]:print(n,round(v,1),'perframe',round(v/(b-a+1),2))
if __name__=='__main__':main()
