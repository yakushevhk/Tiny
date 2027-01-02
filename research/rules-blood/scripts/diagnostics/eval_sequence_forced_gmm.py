import sys,pickle,numpy as np,os
sys.path.insert(0,'/tmp')
import row_duration_scan_lib
import test_canonical_posterior_trie as tt
from eval_gmm_row7 import gmm_scores
import eval_sequence_forced_piece as base

def main():
 try:
  row=row_duration_scan_lib.build_row(7,['что'])
 except Exception:
  import piece_frontend
  Z,_,_=piece_frontend.build_Z('/tmp/tiny-fleurs-validation/ru-0020-1622.wav');row={'Z':Z}
 gm=pickle.load(open(os.environ.get('GM','/tmp/piece-gmm-pca64.pkl'),'rb'))
 tt.posterior_scores=lambda Z,model:gmm_scores(Z,gm)
 phstats=pickle.load(open(os.environ.get('DURSTATS','/tmp/fleurs-piece-duration-stats-exactdur.pkl'),'rb'))['phones']
 competitors=[['сша','джордж','буш'],['государства'],['государства','государства'],['международного'],['азербайджан','буш'],['аш','она','азербайджан','буш'],['буш'],['приветствовал'],['развития'],['области'],['является'],['поэтому'],['это'],['заявление']]
 for a,b in [(298,446),(330,446),(346,446),(418,446),(462,542),(590,670),(574,590)]:
  print('interval',a,b)
  vals=[]
  for ws in competitors:
   v=base.evalseq(row,gm,phstats,ws,a,b,3,os.environ.get('DQHI','q80'))
   if v is not None:vals.append((v,'+'.join(ws)))
  for v,n in sorted(vals):print(n,round(v,1),'perframe',round(v/(b-a+1),2))
if __name__=='__main__':main()
