# Post-augment scan lattices with pseudo-phone-supported short consonantal function words.
# This fills teacher-supported one-phone words that broad lexical beams often omit.
import os,sys,pickle,glob,time,numpy as np
os.environ.setdefault('SELIDX','1');os.environ.setdefault('BEAMTAG','asc01lowidx');os.environ.setdefault('FULLVOCAB','1');os.environ.setdefault('VASCALE','0.05');os.environ.setdefault('FORCEBACKOFF','one')
src=open('/tmp/eval_lattice_duration_verifier_broad.py').read().split('for ii in indices:')[0]
exec(src)
def scan_one(st,cost,lex,wi,seq,t,ctxcost):
 ids=np.where(lex['wid']==wi)[0].astype(np.int64)
 if not len(ids):return None
 phonepos=(lex['depth'][ids]//2).astype(np.int64);nph=len(seq);scans=[]
 for dur in sorted(set([max(10,4*nph),max(12,5*nph),max(14,6*nph)])):
  for off in (-8,-5,0,5,8):
   bb=int(round(t+off));aa=bb-dur;lo=max(0,aa-15);hi=min(len(st['Z']),bb+16)
   if hi-lo<8:continue
   zz=st['Z'][lo:hi];flow=prep_filler(pk['prepfill'](zz))*ascale
   inc=context_loop_fast_cost(ctxcost[lo:hi],ctxcomp,phonepen=20.0,enter=0.0,costscale=ascale,restartpen=1e6,midstartpen=1e6)[1].astype(np.float32)
   ff=np.minimum(flow,inc).astype(np.float32);cc=cost[lo:hi]
   ac,rs,re,odur,pcost,pfill=scanword_lookup_trace_dur_cost(cc,ids,phonepos,ff,len(seq))
   scans.append((float(ac),int(rs+lo),int(re+lo),list(map(int,odur)),list(map(float,pcost)),list(map(float,pfill)),dur,off))
 return max(scans,key=lambda z:z[0]) if scans else None
MAP={
 'v':['в'],'f':['в'],
 'k':['к'],'ɡ':['к'],'g':['к'],
 's̪':['с'],'z̪':['с'],
}
ii=int(os.environ.get('SHORTIDX','1'));intag=os.environ.get('INTAG','ascmorph');outtag=os.environ.get('OUTTAG2','ascfx')
fs=glob.glob(f"/tmp/beam-config-{os.environ.get('BEAMTAG','asc01lowidx')}{ii}-*.pkl")
x=pickle.load(open(fs[0],'rb'));rid=x['row'];basefile=f'/tmp/lattice-{intag}-{ii}.pkl'
if not os.path.exists(basefile):basefile=f'/tmp/lattice-ascfinal-{ii}.pkl'
old=pickle.load(open(basefile,'rb'))
positions={}
for wi,sa,bb in x['events']:
 w=vocab[wi] if wi<len(vocab) else ''
 if not w.startswith('<ph_'):continue
 ph=w[4:-1] if w.endswith('>') else w[4:]
 # pseudo labels have the form <ph_v>; strip exactly for compatibility map.
 if w.startswith('<ph_') and w.endswith('>'):ph=w[4:-1]
 for outw in MAP.get(ph,[]):positions.setdefault(outw,[]).append(bb)
words=sorted(positions)
print('positions',{w:len(v) for w,v in positions.items()},flush=True)
ent2=pk['entries'];lex=build_lexicon(words,ent2,model,pmf,per=2)
Z,ta=pk['feat_ta'](pk['rows'][rid]);cost=flattened_state_costs(Z,lex['cls'].astype(np.int64),lex['typ'].astype(np.int64),*a,20.0)*ascale
st={'Z':Z};ctxcost=context_cost_matrix(Z,ctxcomp)
out=list(old);added=[];t0=time.time()
for wi,w in enumerate(words):
 seq=entries[w]
 for t in sorted(set(positions[w]))[:30]:
  z=scan_one(st,cost,lex,wi,seq,t,ctxcost)
  if z is None:continue
  ac,rs,re,odur,pcost,pfill,dur,off=z
  if ac<float(os.environ.get('SHORTMINSCORE','0')):continue
  q={'ii':ii,'row':rid,'word':w,'end':int(t),'rank':998,'endcost':0.0,'score':float(ac),'mean':float(ac),'positive_windows':1,'start':int(rs),'finish':int(re),'good':False,'durchi':0.0,'durabs':0.0,'durz':0.0,'durrate':1.0,'durations':odur,'phonecost':pcost,'phonegain':list(map(float,np.asarray(pfill)-np.asarray(pcost))),'scanlist':[],'shortseed':True}
  q['good']=any(w==rw and overlap(rs,re,ra,rb)>=0.3 for rw,ra,rb in x['refs'])
  added.append(q);out.append(q)
outpath=f'/tmp/lattice-{outtag}-{ii}.pkl';pickle.dump(out,open(outpath,'wb'))
print('added',len(added),'sec',round(time.time()-t0,2),'out',outpath,flush=True)
for q in sorted(added,key=lambda z:-z['score'])[:30]:print('SHORT',q['word'],q['start'],q['finish'],round(q['score'],1),flush=True)
