import sys,pickle,numpy as np,os,importlib.util
sys.path.insert(0,'/tmp')
import row_duration_scan_lib
import test_canonical_posterior_trie as tt
from scanword_duration_explicit_lib import robust_duration_cost_matrix
from forced_duration_align_lib import forced_duration_cost
spec=importlib.util.spec_from_file_location('tok','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/validate_tokenizer_roundtrip.py');tm=importlib.util.module_from_spec(spec);spec.loader.exec_module(tm)
inv,allpieces=tm.load();allowed=tm.russian_allowed(allpieces,inv['settings'])
def forms(w):
 out=[]
 for surface in (w,w[:1].upper()+w[1:]):
  ids=tm.encode_word(allpieces,allowed,surface)
  if ids:
   pp=[allpieces[i].casefold() for i in ids]
   if pp not in out:out.append(pp)
 return out

def evalseq(row,pm,phstats,words,a,b,per=3,qhi='q80'):
 best=None
 # Independent variant choice is a forced-alignment oracle diagnostic; the beam itself
 # later implements variants inside the finite-state trie rather than choosing post hoc.
 maxv=max(len(forms(w)) for w in words)
 for vi in range(maxv):
  pp=[];ok=True
  for w in words:
   ff=forms(w)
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
 pm=pickle.load(open(os.environ.get('POST','/tmp/cont-piecephaseblank-posterior-pca64-cw0-off22exactdur-logtemp.pkl'),'rb'))
 phstats=pickle.load(open(os.environ.get('DURSTATS','/tmp/fleurs-piece-duration-stats-exactdur.pkl'),'rb'))['phones']
 competitors=[['сша','джордж','буш'],['государства'],['государства','государства'],['международного'],['азербайджан','буш'],['аш','она','азербайджан','буш'],['буш'],['приветствовал'],['развития'],['области'],['является'],['поэтому'],['это'],['заявление']]
 for a,b in [(298,446),(330,446),(346,446),(418,446),(462,542),(590,670),(574,590)]:
  print('interval',a,b)
  vals=[]
  for ws in competitors:
   v=evalseq(row,pm,phstats,ws,a,b,3,os.environ.get('DQHI','q80'))
   if v is not None:vals.append((v,'+'.join(ws)))
  for v,n in sorted(vals):print(n,round(v,1),'perframe',round(v/(b-a+1),2))
if __name__=='__main__':main()
