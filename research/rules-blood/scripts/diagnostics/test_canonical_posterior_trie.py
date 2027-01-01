import sys,os,time,pickle,numpy as np
sys.path.insert(0,'/tmp');os.environ.setdefault('BOUNDBACK','1')
import row_duration_scan_lib
import probe_boundback_scan as pb
from trie_beam_fast_lib import decode_trie_multistart_contrast_phoneocc_fc,decode_trie_fc,decode_trie_phoneocc_fc
from scanword_duration_explicit_lib import duration_cost_matrix,robust_duration_cost_matrix
from test_posterior_scan_row0 import posterior_scores

def build_canonical_trie(vocab,entries,per=2):
 nodes={():0};phone=[''];parent=[-1];depthd=[0];terminal=[[]];children=[[]];wi={w:i for i,w in enumerate(vocab)}
 for w in vocab:
  if w not in entries:continue
  pp=[str(p).casefold() for p in entries[w]]
  if not pp:continue
  path=[]
  for u,p in enumerate(pp):
   path.append(p);tup=tuple(path)
   if tup not in nodes:
    nodes[tup]=len(nodes);phone.append(p);parent.append(nodes[tuple(path[:-1])]);depthd.append(u+1);terminal.append([]);children.append([])
    if path[:-1]:children[nodes[tuple(path[:-1])]].append(nodes[tup])
  terminal[nodes[tuple(pp)]].append(wi[w])
 cls=[];typ=[];node=[];phase=[];pred=[];startflag=[];termwid=[];termstate=[];center=[]
 laststate={}
 for nid in range(1,len(nodes)):
  p=phone[nid];dep=depthd[nid]
  loc=[]
  for q in range(per):
   st=len(cls);loc.append(st);cls.append(st);typ.append(0);node.append(nid);phase.append(q);center.append(p)
   if q==0:
    pred.append(-2 if dep==1 else laststate[parent[nid]])
    startflag.append(1 if dep==1 else 0)
   else:
    pred.append(st-1);startflag.append(0)
  laststate[nid]=loc[-1]
 for nid,ws in enumerate(terminal):
  if nid in laststate:
   for wid in ws:termwid.append(wid);termstate.append(laststate[nid])
 arr=lambda x,d=np.int32:np.array(x,dtype=d)
 return {'cls':arr(cls),'typ':arr(typ),'node':arr(node),'phase':arr(phase),'pred':arr(pred),'startflag':arr(startflag),'termwid':arr(termwid),'termstate':arr(termstate),'depth':arr([depthd[n] for n in node]),'nstates':len(cls),'nnodes':len(nodes),'center':center,'entries':len(vocab)}

def posterior_trie_inputs(Z,lex,model,prior=1.5,phaseaware=False):
 P=posterior_scores(Z,model);names=list(model['names']);pi={p:i for i,p in enumerate(names)}
 if phaseaware and any('#p' in n for n in names):
  # first state uses p0; final endpoint uses the maximum available canonical phase for that phone.
  by={}
  for n in names:
   if '#p' in n:
    c,q=n.rsplit('#p',1);by.setdefault(c,[]).append((int(q),n))
  inds=[];missing=[]
  for st,p in enumerate(lex['center']):
   av=by.get(p,[])
   if av:
    q=0 if lex['phase'][st]==0 else max(x[0] for x in av)
    hit=min(av,key=lambda z:abs(z[0]-q))[1];inds.append(pi[hit])
   else:inds.append(-1);missing.append(p)
 else:
  inds=[pi.get(p,-1) for p in lex['center']]
 u=sorted(set(x for x in inds if x>=0));rem={x:i for i,x in enumerate(u)}
 base=(-P[:,u]).astype(np.float32).T.copy()
 if os.environ.get('EGATE','0')!='0':
  e=Z[:,30].astype(np.float32);rr=np.zeros_like(e)
  for t in range(len(e)):
   aa=max(0,t-5);bb=min(len(e),t+6);rr[t]=e[aa:bb].max()-e[aa:bb].min()
  ww=np.clip((rr-0.2)/0.4,0,1).astype(np.float32)
 else:ww=np.ones(len(Z),dtype=np.float32)
 emi=base-float(prior)*ww[None,:]
 emap=np.array([rem.get(x,0) for x in inds],dtype=np.int64)
 free=(-P.max(axis=1)).astype(np.float32)
 return emi,emap,free,P

def main():
 lm=dict(np.load(os.environ.get('TRIELM','/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz')));vocab=list(map(str,lm['vocab']));entries={w:pb.g['entries'][w] for w in vocab if w in pb.g['entries']}
 lex=build_canonical_trie(vocab,entries,per=int(os.environ.get('PER','2')))
 print('lex states',lex['nstates'],'nodes',lex['nnodes'],'terminals',len(lex['termwid']))
 wstats=pickle.load(open('/tmp/fleurs-word-durations-continuous.pkl','rb'))['words'];phstats=pickle.load(open('/tmp/fleurs-phone-duration-stats-blanksplit22.pkl','rb'))['phones']
 dm=[];ds=[];dmin=[];dmax=[]
 for w in vocab:
  x=wstats.get(w)
  if x and x.get('n',0)>=3:mu=float(x['mean']);sd=max(8.0,float(x.get('std',0.0)),mu*0.25);lo=max(4,float(x.get('q10',x['mean']))-12);hi=float(x.get('q90',x['mean']))+24
  else:
   ph=entries.get(w,[]);pest=sum(phstats.get(str(p).casefold(),{'mean':8.0})['mean'] for p in ph);mu=max(10.0,10.69659492-2.08842865*len(ph)+0.98702155*pest);sd=max(12.0,mu*0.3);lo=max(4,mu*.5);hi=mu*1.6+20
  dm.append(mu);ds.append(sd);dmin.append(lo);dmax.append(hi)
 dm=np.array(dm,dtype=np.float32);ds=np.array(ds,dtype=np.float32);dmin=np.array(dmin,dtype=np.float32);dmax=np.array(dmax,dtype=np.float32)
 if os.environ.get('HARDDUR','1')=='0':dmin[:]=0;dmax[:]=10000
 sp=int(os.environ.get('SEL','0'));row=row_duration_scan_lib.build_row(sp,['что']);Z=row['Z']
 pm=pickle.load(open(os.environ.get('POST','/tmp/cont-phone-posterior-pca32.pkl'),'rb'))
 phase=os.environ.get('PHASEPOST','0')!='0'
 emi,emap,free,P=posterior_trie_inputs(Z,lex,pm,float(os.environ.get('PRIOR','1.5')),phase)
 if os.environ.get('HYBRIDFILL','0')!='0':fc=np.minimum(free,row['ff']).astype(np.float32)
 else:fc=free
 maxr=48;phcost=np.zeros((lex['nstates'],maxr+1),dtype=np.float32)
 for si,p in enumerate(lex['center']):
  if os.environ.get('ROBUSTPH','1')!='0':cc=robust_duration_cost_matrix([p],pb.g['durstats'],maxr,float(os.environ.get('PHCOEF','0.5')))[0]
  else:
   cc=duration_cost_matrix([p],pb.g['durstats'],maxr,0.5)[0];cc=cc-cc[1:].min()
  phcost[si]=cc
 t0=time.time();events=[];final=None
 if os.environ.get('DECODER','contrast') in ('single','singleocc'):
  dec=decode_trie_phoneocc_fc if os.environ.get('DECODER','contrast')=='singleocc' else decode_trie_fc
  kw={}
  if dec is decode_trie_phoneocc_fc:kw=dict(phcost=phcost,pdurscale=float(os.environ.get('PDUR','0.5')),statecap=int(os.environ.get('SCAP','48')))
  fh,endnow,margin,start,bp,fwill,startsrc,events,final=dec(emi,fc,lex,lm,wip=float(os.environ.get('WIP','5')),fp=float(os.environ.get('FP','0')),enter=float(os.environ.get('ENTER','0')),exitp=float(os.environ.get('EXITP','0')),lmscale=float(os.environ.get('LMS','0')),emap=emap,occpen=float(os.environ.get('OCC','0')),durmean=dm,durstd=ds,durpen=float(os.environ.get('DPEN','0')),durmin=dmin,durmax=dmax,**kw)
  # Original single-start decoder returns local acoustic cost (lower is better).
  # Convert it to the same filler-contrastive margin convention as the multistart
  # diagnostic so downstream arc extraction can consume both artifact types.
  pref=np.r_[0.0,np.cumsum(fc).astype(np.float32)]
  localcost=margin.copy();margin=np.full_like(localcost,-np.inf)
  ii,jj=np.nonzero(np.isfinite(localcost))
  for t,w in zip(ii,jj):
   st=int(start[t,w])
   if st>=0:margin[t,w]=(pref[t+1]-pref[st])-localcost[t,w]-float(os.environ.get('WIP','5'))
  print('events',[(vocab[w],a,b) for w,a,b in events],'final',final)
 else:
  fh,endnow,margin,start,minend,minendwid=decode_trie_multistart_contrast_phoneocc_fc(emi,fc,lex,lm,wip=float(os.environ.get('WIP','5')),fp=float(os.environ.get('FP','0')),enter=float(os.environ.get('ENTER','0')),exitp=float(os.environ.get('EXITP','0')),emap=emap,occpen=float(os.environ.get('OCC','0')),durmean=dm,durstd=ds,durpen=float(os.environ.get('DPEN','0')),durmin=dmin,durmax=dmax,K=int(os.environ.get('K','2')),statecap=int(os.environ.get('SCAP','24')),phcost=phcost,pdurscale=float(os.environ.get('PDUR','0.25')))
 print('decode',time.time()-t0)
 tag=os.environ.get('TAG','')+'-ct'
 out=f"/tmp/canonpost-{sp}-k{os.environ.get('K','2')}-prior{os.environ.get('PRIOR','1.5')}-wip{os.environ.get('WIP','5')}-pdur{os.environ.get('PDUR','0.25')}-hy{os.environ.get('HYBRIDFILL','0')}-hd{os.environ.get('HARDDUR','1')}-rb{os.environ.get('ROBUSTPH','1')}{tag}.pkl"
 obj={'sp':sp,'row':row['st']['row'],'vocab':vocab,'marginnow':margin,'startnow':start,'fc':fc,'fhist':fh,'config':dict(os.environ),'lexmeta':{'nstates':lex['nstates'],'nnodes':lex['nnodes']},'events':events,'final':final}
 if os.environ.get('SAVEEND','0')!='0':obj['endnow']=endnow
 pickle.dump(obj,open(out,'wb'))
 print('saved',out)
if __name__=='__main__':main()
