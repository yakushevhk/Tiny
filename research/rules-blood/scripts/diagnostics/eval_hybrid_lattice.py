# Hybrid lattice evaluation: one-sided left-context background segmentation plus
# exact-triphone target/morphology candidates. Research prototype; no neural runtime.
import os,sys,pickle,numpy as np
sys.path.insert(0,'/tmp')
os.environ['OUTTAG']='hybridtmp'
import eval_scanpath_fast as sp
import eval_lattice_posterior_verify as ep

def load_hybrid(ii,exacttag='compositionalc',lefttag='compositionall'):
 ex=pickle.load(open(f'/tmp/lattice-{exacttag}-{ii}.pkl','rb'))
 le=pickle.load(open(f'/tmp/lattice-{lefttag}-{ii}.pkl','rb'))
 # Exact scans are sharper for command targets and close morphological antiwords;
 # left-context scans are better boundary/background segmentation. Keep exact only
 # for target inventory in this first controlled hybrid.
 out=[]
 for z in le:
  if z['word'] not in ep.targets:out.append(dict(z))
 for z in ex:
  if z['word'] in ep.targets:out.append(dict(z))
 return out

def rows(ii):
 import eval_lattice_posterior_verify as ep0
 ep0.rows[ii]=load_hybrid(ii)
 return ep0.rows[ii]

if __name__=='__main__':
 for ii in [int(x) for x in os.environ.get('ROWS','1,3').split(',')]:
  ep.rows[ii]=load_hybrid(ii)
  arr=sp.build(ii,'mean',1)
  print('HYROW',ii,'n',len(arr[0]) if arr else 0)
  for beta,wip in [(0.5,2),(1,0),(1,2)]:
   path,best=sp.decode(arr,beta,wip,12,1)
   acc=[z for z in path if z['word'] in ep.targets]
   print('HYCFG',ii,beta,wip,round(best,1),'targets',[(z['word'],z['start'],z['finish'],round(z['asc'],1)) for z in acc])
   print('HYPATH',ii,beta,wip,[(z['word'],z['start'],z['finish'],round(z['asc'],1)) for z in path if z['asc']>5][:40])
