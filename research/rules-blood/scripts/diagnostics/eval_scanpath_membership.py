# Best-path membership evaluation for fullspan scan lattices.
# The path objective is additive filler-normalized acoustic gain minus explicit
# unigram/bigram cost. Unassigned frames remain filler baseline (zero gain).
import os,sys,pickle,json,re,glob,numpy as np
sys.path.insert(0,'/tmp')
os.environ.setdefault('OUTTAG','fullspandur')
import eval_lattice_posterior_verify as ep
targets=ep.targets;meta=ep.meta;negtrue=ep.negtrue

def ovref(z,ra,rb):return max(0,min(z['finish'],rb)-max(z['start'],ra)+1)/max(1,min(z['finish']-z['start']+1,rb-ra+1))
def evalone(beta,wip,aw=1.0,ovp=5,maxov=8,mode='mean'):
 tp=fp=rh=0;pr=set();nr=set();det={}
 for ii,rr in ep.rows.items():
  cc=ep.dedup(rr,mode)
  # Optional global acoustic calibration relative to discrete LM cost.
  if aw!=1.0:
   cc=[dict(z,asc=z['asc']*aw) for z in cc]
  best,path,ws=ep.lattice_scores(cc,beta,wip,maxov,ovp)
  acc=[z for z in path if z['word'] in targets]
  det[ii]=(acc,path,best)
  refs=meta.get(ii,{}).get('refs',[]);hit=set()
  for k,(rw,ra,rb) in enumerate(refs):
   if any(z['word']==rw and ovref(z,ra,rb)>=.3 for z in acc):hit.add(k)
  fp0=0
  for z in acc:
   good=any(z['word']==rw and ovref(z,ra,rb)>=.3 for rw,ra,rb in refs)
   if ii>=78 and not refs and z['word'] in negtrue.get(ii,set()):good=True
   fp0+=not good
  tp+=len(hit);fp+=fp0;rh+=len(hit)
  if refs and hit:pr.add(ii)
  if ii>=78 and not refs and any(z['word'] not in negtrue.get(ii,set()) for z in acc):nr.add(ii)
 return tp,fp,rh,len(pr),len(nr),det
if __name__=='__main__':
 print('rows',sorted(ep.rows),'n',len(ep.rows))
 for mode in os.environ.get('MODES','mean').split(','):
  for aw in [float(x) for x in os.environ.get('AWS','1').split(',')]:
   for beta in [float(x) for x in os.environ.get('BETAS','0.5,1,2').split(',')]:
    for wip in [float(x) for x in os.environ.get('WIPS','0,2,5').split(',')]:
     out=evalone(beta,wip,aw,float(os.environ.get('OVP','5')),float(os.environ.get('MAXOV','8')),mode)
     print('PATH',mode,'aw',aw,'beta',beta,'wip',wip,'tp fp refhit posrows negfa',out[:5],flush=True)
 if os.environ.get('INSPECT','0')=='1':
  out=evalone(float(os.environ.get('BETA','1')),float(os.environ.get('WIPV','2')),float(os.environ.get('AW','1')),float(os.environ.get('OVP','5')),float(os.environ.get('MAXOV','8')),os.environ.get('MODE','mean'))
  print('INSPECT',out[:5])
  for ii,(acc,path,best) in sorted(out[5].items()):
   print('ROW',ii,'acc',[(z['word'],z['start'],z['finish'],round(float(z['asc']),1)) for z in acc])
   print('FULL',ii,[(z['word'],z['start'],z['finish'],round(float(z['asc']),1)) for z in path])
