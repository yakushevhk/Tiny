# Direct scan-candidate acceptance evaluation. Unlike free joint decoding, LM/context
# may arbitrate but cannot amplify acoustically weak candidates into accepted commands.
import pickle,glob,json,re,os,numpy as np
TAG=os.environ.get('OUTTAG','fixscan')
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
cont=[json.loads(x) for x in open('/tmp/fleurs-continuous-validation.jsonl',encoding='utf-8')]
negtrue={ii:set(re.findall(r'[а-яё]+',cont[ii]['ref'].casefold())) for ii in range(len(cont))}
meta=pickle.load(open(os.environ.get('BEAMMETA','/tmp/beammeta-asc01lowidx.pkl'),'rb'))
DMIN=pickle.load(open('/tmp/duration-min-cache.pkl','rb')) if os.path.exists('/tmp/duration-min-cache.pkl') else {}
def overlap(a,b,c,d):return max(0,min(b,d)-max(a,c)+1)/max(1,min(b-a+1,d-c+1))
rows={}
beamcache={}
def add_beamgap(ii,x):
 if not x or 'beamgap' in x[0]:return x
 import glob as _glob
 fs=_glob.glob(f"/tmp/beam-config-{os.environ.get('BEAMTAG','fix01lowidx')}{ii}-*.pkl")
 if not fs:return x
 bm=pickle.load(open(fs[0],'rb'));E=bm['endnow']
 lm2=np.load(os.environ.get('SCANLM','/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz'),allow_pickle=True)
 vv=list(map(str,lm2['vocab']))
 pmf2=pickle.load(open('/tmp/fleurs-phone-backoff-blanksplit22-mix16.pkl','rb'))
 vv=vv+['<ph_'+ph+'>' for ph in pmf2['phones']];vi={w:i for i,w in enumerate(vv)}
 out=[]
 for z in x:
  z=dict(z);wi=vi.get(z['word'])
  if wi is not None and z.get('end',0)<len(E):
   rr=E[int(z['end'])].copy();cc=float(rr[wi]);rr[wi]=1e30;z['beamgap']=float(cc-np.min(rr))
  else:z['beamgap']=0.0
  out.append(z)
 return out
for p in sorted(glob.glob(f'/tmp/lattice-{TAG}-[0-9]*.pkl')):
 m=re.search(r'-(\d+)\.pkl$',p)
 if not m:continue
 ii=int(m.group(1))
 if os.environ.get('ROWFILTER') and ii not in set(map(int,os.environ['ROWFILTER'].split(','))):continue
 rows[ii]=add_beamgap(ii,pickle.load(open(p,'rb')))
print('TAG',TAG,'rows',sorted(rows),'n',len(rows))
def evaluate(scorefn,thr,nmsov=0.3):
 tp=fp=refhit=0;posrows=set();negrows=set();accdetail={}
 for ii,x in rows.items():
  refs=meta.get(ii,{}).get('refs',[])
  cand=[]
  anti=[q for q in x if q['word'] not in targets]
  antiov=float(os.environ.get('ANTIOV','0.7'));antimp=float(os.environ.get('ANTIMP','20'))
  for z in x:
   if z['word'] not in targets:continue
   # Compact antiword competition: a target fragment inside a much stronger
   # overlapping non-target analysis is rejected. The overlap gate prevents a
   # long preceding-word candidate from vetoing the genuinely separate target.
   amax=0.0;aov=0.0;aw=''
   for q in anti:
    ov=overlap(z['start'],z['finish'],q['start'],q['finish'])
    if ov>=antiov and float(q['score'])>amax:aov=ov;amax=float(q['score']);aw=q['word']
   z=dict(z);z['antiscore']=amax;z['antiov']=aov;z['antiword']=aw;z['antimargin']=float(z['score'])-amax if aov>=antiov else 0.0
   if aov>=antiov and amax-float(z['score'])>=antimp:continue
   sc=scorefn(z)
   if sc>=thr:cand.append((sc,z))
  # score-descending NMS across all target candidates; exact duplicates and cross-word fragments compete.
  acc=[]
  for sc,z in sorted(cand,key=lambda q:-q[0]):
   if any(overlap(z['start'],z['finish'],q['start'],q['finish'])>nmsov for q in acc):continue
   acc.append(z)
  accdetail[ii]=acc
  hit=set()
  for k,(rw,ra,rb) in enumerate(refs):
   if any(z['word']==rw and overlap(z['start'],z['finish'],ra,rb)>=0.3 for z in acc):hit.add(k)
  tp0=len(hit);fp0=0
  for z in acc:
   good=any(z['word']==rw and overlap(z['start'],z['finish'],ra,rb)>=0.3 for rw,ra,rb in refs)
   if ii>=78 and not refs and z['word'] in negtrue.get(ii,set()):good=True
   if not good:fp0+=1
  tp+=tp0;fp+=fp0;refhit+=len(hit)
  if refs and hit:posrows.add(ii)
  if ii>=78 and not refs and any(z['word'] not in negtrue.get(ii,set()) for z in acc):negrows.add(ii)
 return tp,fp,refhit,len(posrows),len(negrows),accdetail
funcs={
 'raw':lambda z:z['score'],
 's0':lambda z:z['score']-DMIN.get(z['word'],0.0),
 's0rank':lambda z:z['score']-DMIN.get(z['word'],0.0)-5*np.log1p(z.get('rank',999))-10*abs(np.log(max(z.get('durrate',1),0.05))),
 'mean':lambda z:z.get('mean',z['score']),
 'meanrank':lambda z:z.get('mean',z['score'])-0.02*z.get('rank',999),
 'meanrank2':lambda z:z.get('mean',z['score'])-0.05*z.get('rank',999),
 'rankmix':lambda z:z.get('mean',z['score'])-5*np.log1p(z.get('rank',999))-10*abs(np.log(max(z.get('durrate',1),0.05))),
 'rankmix0':lambda z:z.get('mean',z['score'])-5*np.log1p(z.get('rank',999)),
 'gaprank':lambda z:z.get('mean',z['score'])-2*z.get('beamgap',0)-5*np.log1p(z.get('rank',999))-10*abs(np.log(max(z.get('durrate',1),0.05))),
 'gap2':lambda z:z.get('mean',z['score'])-2*z.get('beamgap',0),
 'durz2':lambda z:z['score']-2*z.get('durz',0),
 'durz1':lambda z:z['score']-z.get('durz',0),
 'chi20':lambda z:z['score']-20*z.get('durchi',0),
 'rate':lambda z:z['score']-15*abs(np.log(max(z.get('durrate',1),0.05))),
 'durmix':lambda z:z['score']-z.get('durz',0)-10*z.get('durchi',0)-8*abs(np.log(max(z.get('durrate',1),0.05))),
}
for name,fn in funcs.items():
 out=[]
 for thr in [0,10,20,30,40,50]:out.append((thr,)+evaluate(fn,thr)[:5])
 print(name,'thr tp fp refhit posrows negfa')
 for z in out:print(' ',z)
# inspect default raw25
tp,fp,rh,pr,nf,det=evaluate(funcs[os.environ.get('SCOREFN','raw')],float(os.environ.get('THR','25')))
print('INSPECT',os.environ.get('SCOREFN','raw'),os.environ.get('THR','25'),(tp,fp,rh,pr,nf))
for ii in sorted(det):print('ROW',ii,[(z['word'],z['start'],z['finish'],round(z['score'],1),round(z.get('durrate',1),2),round(z.get('durz',0),1)) for z in det[ii]])
