# Prototype post-decoder verification: local explicit neighbor competition.
# Research evaluation only; no neural inference.
import sys,json,pickle,numpy as np,glob,os
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import test_local_target_competition as LC
from test_continuous_unigram_beam import build_lexicon
from anti_lexicon_lib import strict_cost_mixed
from build_fleurs_phone_rules import load_entries
exec(open('/tmp/eval_sparse_beam_grid.py').read().split('lm=dict(')[0])

def load_state():
 model=pickle.load(open('/tmp/triphone-gaussian-blanksplit22-16-adapttrain.pkl','rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-blanksplit22-mix16.pkl','rb'));var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
 arrays=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32))
 fm=pickle.load(open('/tmp/fleurs-lowenergy-filler-robust22-kmeans16.pkl','rb'))
 return model,pmf,arrays,fm

def prep_scan(Z,fm):
 fv=np.maximum(fm['variances'],1e-5);fmu=fm['means'].astype(np.float32);fivar=(1/fv).astype(np.float32);flogn=np.log(fv).astype(np.float32);flogw=fm['log_weights'].astype(np.float32);out=[]
 for x in Z:
  vals=[]
  for q in range(len(fmu)):
   d=x-fmu[q];vals.append(float(flogw[q]-0.5*np.sum(flogn[q]+d*d*fivar[q])))
  out.append(-max(vals))
 return np.array(out,dtype=np.float32)
def overlap(a,b,c,d):return max(0,min(b,d)-max(a,c)+1)

def main():
 model,pmf,a,fm=load_state();mu,ivar,logn,weights,pmu,pivar,plogn,pw=a;entries=load_entries();neighbors=pickle.load(open(os.environ.get('ANTI','/tmp/antilexicon-neighbors-msw100-v4.pkl'),'rb'))['neighbors'];targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
 rows={json.loads(x)['id']:json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation'}
 accepted=[];rejected=[];corrected=[]
 for bp in sorted(glob.glob(os.environ.get('BEAMGLOB','/tmp/beam-config-silas01p*-*.pkl'))):
  x=pickle.load(open(bp,'rb'));r=rows[x['row']];Z,ta=feat_ta(r);fcs=prep_scan(Z,fm)
  print('ROW',x['row'],'refs',x['refs'])
  for word,(wi0,aa,bb),margin in zip(x['words'],x['events'],x['margins']):
   if word not in targets:continue
   cand=[word]+[z['word'] for z in neighbors.get(word,[]) if z['word'] in entries]+sorted(targets);cand=list(dict.fromkeys(cand))[:int(os.environ.get('NCAND','96'))]
   lex=build_lexicon(cand,entries,model,pmf,per=2);lo=max(0,aa-15);hi=min(len(Z),bb+16);zz=Z[lo:hi];ff=fcs[lo:hi];sc=[]
   for ci,w in enumerate(cand):
    ids=np.where(lex['wid']==ci)[0]
    if len(ids):sc.append((float(LC.scanword(zz,lex['cls'][ids].astype(np.int64),lex['typ'][ids].astype(np.int64),mu,ivar,logn,weights,pmu,pivar,plogn,pw,ff,float(os.environ.get('BPEN','20')))),w))
   sc.sort(reverse=True);bestw=sc[0][1];rank=next((i+1 for i,(ss,w) in enumerate(sc) if w==word),999)
   ids=np.where(lex['wid']==0)[0];strict=float(strict_cost_mixed(Z[aa:bb+1],lex['cls'][ids].astype(np.int64),lex['typ'][ids].astype(np.int64),mu,ivar,logn,weights,pmu,pivar,plogn,pw))
   decision='reject';outw=None
   if rank==1 and strict<float(os.environ.get('STRICTMAX','0')):decision='accept';outw=word
   elif bestw in targets and strict<float(os.environ.get('STRICTMAX','0')):decision='correct';outw=bestw
   hit=False
   if outw:
    hit=any(rw==outw and overlap(aa,bb,ra,rb)>=int(os.environ.get('MINOV','5')) for rw,ra,rb in x['refs'])
   print(word,aa,bb,'strict',round(strict,1),'rank',rank,'best',bestw,'decision',decision,outw,'hit',hit)
   if decision=='reject':rejected.append((x['row'],word,hit))
   elif decision=='correct':corrected.append((x['row'],word,outw,hit))
   else:accepted.append((x['row'],word,hit))
 print('SUMMARY accepted',accepted,'corrected',corrected,'rejected',rejected)
 print('COUNTS acceptedTrue',sum(z[2] for z in accepted),'acceptedFalse',sum(not z[2] for z in accepted),'correctTrue',sum(z[3] for z in corrected),'correctFalse',sum(not z[3] for z in corrected),'rejected',len(rejected))
if __name__=='__main__':main()
