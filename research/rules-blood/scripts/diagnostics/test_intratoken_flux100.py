# Validation-only experiment: deterministic intra-token phone segmentation using spectral-flux DP.
# Teacher forced alignment supplies token sequence/coarse spans; no neural inference in extracted rules.
import sys,json,numpy as np,time,pickle,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
import build_msw_teacher_rules as TM
from build_rule_artifacts import dba
OUT='/home/ubuntu/repos/Tiny/research/rules-blood'
B.uv_detail=TM.uv_detail_loose_energy
rows=[json.loads(x) for x in open(OUT+'/data/msw-ru-100-train80-manifest.jsonl')]
train=[x for x in rows if x['split']=='train'];pron=json.load(open(OUT+'/data/ru-mfa-pronunciation-msw100.json'))
t0=time.time();units0,lex0,used,missing=B.extract_segments(train,'/tmp/msw-teacher-traces-msw100-train80/beam1/train80',offset=-22,method='activation-center-flux',delta_mode='segment',unit_context='none',normalize_mode='uv',feature_mode='cep-energy',unit_space='pieces',pron=pron)
print('piece extraction',len(used),'missing',len(missing),'sec',time.time()-t0,flush=True)
basecache={}
# map labels to full canonical phone list
def allocphones(text,pieces):
 phones=pron['lexicon'][text]['phones'];counts=[]
 for piece in pieces:
  orth=piece.replace('▁','');counts.append(sum(1 for c in orth.lower() if c.isalpha() and c not in 'ьъ'))
 total=sum(counts);ends=[];acc=0
 for c in counts:acc+=c;ends.append(int(round(acc*len(phones)/total)))
 ends[-1]=len(phones);out=[];pos=0
 for end in ends:
  end=max(pos+1,end) if pos<len(phones) else pos;end=min(end,len(phones));out.append(phones[pos:end]);pos=end
 return out
# deterministic flux DP within [fa,fb); cost rewards boundary flux and mildly prefers equal durations
def fluxvals(base):
 if len(base)<3:return np.zeros(len(base))
 d=base[2:,:13]-base[:-2,:13];fl=np.zeros(len(base));fl[1:-1]=np.sqrt((d*d).sum(1));return np.log1p(fl)
def segdp(base,fa,fb,nph,fw,dw):
 L=fb-fa
 if nph<=1 or L<nph*2:return [(fa,fb)]
 if fw==0 and dw==0:
  cuts=[fa+round(i*L/nph) for i in range(nph+1)];return [(cuts[i],cuts[i+1]) for i in range(nph)]
 fl=fluxvals(base);mean=L/nph;inf=1e100
 # dp[p,end] min cost first p phones ending at end, end exclusive local
 dp=np.full((nph+1,L+1),inf);back=np.zeros((nph+1,L+1),dtype=np.int16);dp[0,0]=0
 for p in range(1,nph+1):
  for e in range(p*2,L+1):
   best=inf;bs=0
   lo=(p-1)*2;hi=e-2
   for s in range(lo,hi+1):
    if p>1 and dp[p-1,s]>=inf:continue
    dur=e-s;c=(0 if p==1 else dp[p-1,s])+dw*((dur-mean)/mean)**2
    if p>1:c-=fw*fl[fa+s]
    if c<best:best=c;bs=s
   dp[p,e]=best;back[p,e]=bs
 # force final end L
 # recompute final without boundary reward naturally through loop
 if dp[nph,L]>=inf:
  # proportional fallback
  cuts=[fa+round(i*L/nph) for i in range(nph+1)];return [(cuts[i],cuts[i+1]) for i in range(nph)]
 cuts=[L];p=nph
 while p>1:
  s=int(back[p,cuts[-1]]);cuts.append(s);p-=1
 cuts.append(0);cuts=cuts[::-1]
 return [(fa+cuts[i],fa+cuts[i+1]) for i in range(nph)]
def build(fw,dw,context):
 units={};lex={};usedrows=0
 for u in used:
  r=next(x for x in train if x['id']==u['id'])
  # recompute exact base because piece extraction only stores intervals, not full feature matrix
  from build_rule_artifacts import readwav
  if r['id'] not in basecache:basecache[r['id']]=TM.uv_detail_loose_energy(readwav(r['path']))[0]
  base=basecache[r['id']]
  pieces=u['pieces'];groups=allocphones(r['text'],pieces)
  if len(groups)!=len(u['segments']):continue
  rowparts=[]
  for i,(key,fa,fb) in enumerate(u['segments']):
   phs=groups[i]
   for j,(x0,x1) in enumerate(segdp(base,fa,fb,len(phs),fw,dw)):
    rowparts.append((phs[j],base[x0:x1]))
  phones=[z[0] for z in rowparts]
  for i,(ph,seg) in enumerate(rowparts):
   if context=='tri':key=(phones[i-1] if i else '<w>')+'|'+ph+'|'+(phones[i+1] if i+1<len(phones) else '</w>')
   elif context=='position':key=ph+(':end' if i+1==len(phones) else (':mid' if i else ':start'))
   else:key=ph
   if len(seg)>=2:units.setdefault(key,[]).append(seg)
  lex[u['label']]={'text':u['label'],'ids':[],'pieces':pieces,'unit_names':phones}
  usedrows+=1
 protos={}
 for k,xs in units.items():cen=dba(xs,iters=3) if len(xs)>1 else xs[0].copy();protos[k]={'frames':cen,'count':len(xs),'members':[],'variants':[cen]}
 templates,missing_units=B.compose_lexicon(lex,protos,1,'tri' if context=='tri' else ('position' if context=='position' else 'none'))
 ev=B.evaluate(rows,templates,'validation','uv','cep-energy') if templates else []
 acc=sum(x['correct'] for x in ev)/max(1,len(ev))
 return {'fw':fw,'dw':dw,'context':context,'units':len(protos),'lexicon':len(templates),'used':usedrows,'acc':acc,'mean_margin':float(np.mean([x['margin'] for x in ev])) if ev else 0}
for context in ['none','tri']:
 for fw,dw in [(0,0),(1,.2)]:
  print(json.dumps(build(fw,dw,context),ensure_ascii=False),flush=True)
