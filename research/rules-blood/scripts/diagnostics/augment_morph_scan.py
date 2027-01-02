# Prototype localized morphological-family scan augmentation.
# Seed: existing recall-beam word. Explicit suffix/case/verb alternation generates
# corpus-attested morphological neighbors; missing MFA pronunciations use readable G2P.
import os,sys,pickle,glob,json,time,difflib,numpy as np
os.environ.setdefault('SELIDX','1');os.environ.setdefault('BEAMTAG','asc01lowidx');os.environ.setdefault('FULLVOCAB','1');os.environ.setdefault('VASCALE','0.05');os.environ.setdefault('FORCEBACKOFF','exact')
src=open('/tmp/eval_lattice_duration_verifier_broad.py').read().split('for ii in indices:')[0]
exec(src)
sys.path.insert(0,'/tmp')
from explicit_russian_g2p import variants as g2p_variants
uni=pickle.load(open('/tmp/ruwiki-uni-fixed.pkl','rb'))
END=set('а е и о у ы я ь й л т н в ж з с р м'.split())
END.update('ам ем им ом ум ям ах ех их ох ух ях ой ей ий ый ая яя ое ее уе ые ие ого его ому ему ух ых им ым юю ии ла ло ли ть ет ит ут ют ат ят ал ел ил ала ело ило али ели или ать ить еть ает еет иет ают еют иют ется ится лся лась лось лись ен ена ено ены ан ана ано ны н на но ны т та то ты вши вшая вшее вшие вшего вшему'.split())
END=sorted(END,key=lambda x:(len(x),x))
def gen(w):
 if len(w)<4 or w.startswith('<ph_'):return []
 outs=[];seen=set()
 for strip in [1,2,3]:
  if len(w)<=strip+2:continue
  stem=w[:-strip]
  for e in END:
   q=stem+e
   if q==w or q in seen or len(q)<3 or uni.get(q,0)<2:continue
   ratio=difflib.SequenceMatcher(None,w,q).ratio()
   if ratio<float(os.environ.get('MORPHRATIO','0.6')):continue
   seen.add(q);outs.append((q,uni[q],ratio))
 # Frequency alone hides rare but grammatically critical participles; rank by a
 # similarity-weighted frequency and cap explicitly.
 outs.sort(key=lambda z:(z[2]*(z[1]**0.25),z[1]),reverse=True)
 return outs[:int(os.environ.get('MORPHCAP','12'))]
def scan_one(st,cost,lex,wi,seq,t,ctxcost):
 ids=np.where(lex['wid']==wi)[0].astype(np.int64)
 if not len(ids):return None
 phonepos=(lex['depth'][ids]//2).astype(np.int64);nph=len(seq);scans=[]
 for dur in sorted(set([max(12,6*nph),max(16,8*nph),max(20,10*nph)])):
  for off in (-5,0,5):
   bb=int(round(t+off));aa=bb-dur;lo=max(0,aa-15);hi=min(len(st['Z']),bb+16)
   if hi-lo<8:continue
   zz=st['Z'][lo:hi];flow=prep_filler(pk['prepfill'](zz))*ascale
   inc=context_loop_fast_cost(ctxcost[lo:hi],ctxcomp,phonepen=20.0,enter=0.0,costscale=ascale,restartpen=float(os.environ.get("VRESTART","0")),midstartpen=float(os.environ.get("VMID","1e6")))[1].astype(np.float32)
   ff=np.minimum(flow,inc).astype(np.float32);cc=cost[lo:hi]
   ac,rs,re,odur,pcost,pfill=scanword_lookup_trace_dur_cost(cc,ids,phonepos,ff,len(seq))
   scans.append((float(ac),int(rs+lo),int(re+lo),list(map(int,odur)),list(map(float,pcost)),list(map(float,pfill)),dur,off))
 return max(scans,key=lambda z:z[0]) if scans else None
ii=int(os.environ.get('MORPHIDX','1'))
fs=glob.glob(f"/tmp/beam-config-{os.environ.get('BEAMTAG','asc01lowidx')}{ii}-*.pkl")
x=pickle.load(open(fs[0],'rb'));rid=x['row'];intag=os.environ.get('INTAG','ascfinal');old=pickle.load(open(f'/tmp/lattice-{intag}-{ii}.pkl','rb'))
seed_events=[]
for wi,aa,bb in x['events']:
 w=vocab[wi] if wi<len(vocab) else ''
 if w and not w.startswith('<ph_') and len(w)>=4:seed_events.append((w,bb,aa))
# cap seed set: morphological alternation is only needed where the recall beam
# actually explains speech strongly enough to emit a lexical word.
seed_events=seed_events[:int(os.environ.get('MAXSEEDS','80'))]
genmap={};allvars={}
for w,t,sa in seed_events:
 for q,fr,ratio in gen(w):
  genmap.setdefault(q,[]).append((w,t,sa,fr,ratio))
  if q in entries:seq=entries[q]
  else:
   vv=g2p_variants(q);seq=vv[-1] if vv else []
  if seq:allvars[q]=seq
print('seeds',len(seed_events),'variants',len(allvars),sorted(list(genmap.items()))[:12],flush=True)
# build one lexicon over variant words only, using MFA when present and G2P otherwise
ent2=dict(pk['entries']);ent2.update(allvars)
cand=sorted(allvars)
lex=build_lexicon(cand,ent2,model,pmf,per=2)
Z,ta=pk['feat_ta'](pk['rows'][rid]);cost=flattened_state_costs(Z,lex['cls'].astype(np.int64),lex['typ'].astype(np.int64),*a,20.0)*ascale
st={'Z':Z};ctxcost=context_cost_matrix(Z,ctxcomp)
out=list(old);added=[];t0=time.time()
for wi,w in enumerate(cand):
 # scan only localized positions of seed words that generated this variant
 positions=sorted(set(t for seed,t,a,fr,ratio in genmap[w]))
 for t in positions[:4]:
  z=scan_one(st,cost,lex,wi,allvars[w],t,ctxcost)
  if z is None:continue
  ac,rs,re,odur,pcost,pfill,dur,off=z
  if ac<float(os.environ.get('MORPHMINSCORE','-20')):continue
  q={'ii':ii,'row':rid,'word':w,'end':int(t),'rank':999,'endcost':0.0,'score':float(ac),'mean':float(ac),'positive_windows':int(ac>0),'start':int(rs),'finish':int(re),'good':False,'durchi':0.0,'durabs':0.0,'durz':0.0,'durrate':1.0,'durations':odur,'phonecost':pcost,'phonegain':list(map(float,np.asarray(pfill)-np.asarray(pcost))),'scanlist':[],'morphseed':genmap[w][0][0],'g2p':w not in entries}
  # Label if it happens to be a target.
  q['good']=any(w==rw and overlap(rs,re,ra,rb)>=0.3 for rw,ra,rb in x['refs'])
  added.append(q);out.append(q)
outpath=f"/tmp/lattice-{os.environ.get('OUTTAG2','ascmorph')}-{ii}.pkl";pickle.dump(out,open(outpath,'wb'))
print('added',len(added),'sec',round(time.time()-t0,2),'out',outpath,flush=True)
for q in sorted(added,key=lambda z:-z['score'])[:40]:print('MORPH',q['word'],q['start'],q['finish'],round(q['score'],1),'seed',q['morphseed'],'g2p',q['g2p'],flush=True)
for w in ['сообщено','сообщены','сообщена','сезоне','этом','этот','этой']:
 arr=[z for z in out if z['word']==w]
 print('CMP',w,[(z['start'],z['finish'],round(z['score'],1),z.get('morphseed')) for z in sorted(arr,key=lambda q:-q['score'])[:4]],flush=True)
