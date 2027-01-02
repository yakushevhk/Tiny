# Corrected full-validation analysis of duration-constrained target scans.
# Uses repaired positive/zero-target split; no test data and no acceptance claim.
import pickle,json,glob,numpy as np
refs=pickle.load(open('/tmp/fleurs-cont-validation-fullrefs.pkl','rb'))['rows']
split=pickle.load(open('/tmp/fleurs-cont-validation-corrected-split.pkl','rb'))
zero=set(split['zero_target_rows'])
cmd=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
def met(s,e,r):
 a,b=r;inter=max(0,min(e,b)-max(s,a));union=max(1,max(e,b)-min(s,a));return inter/union,inter/max(1,b-a),inter/max(1,e-s+1),e-b
def goodmatch(s,e,r):
 iou,cov,prec,ee=met(s,e,r)
 return (iou>=.3 and cov>=.5 and prec>=.5) or (abs(ee)<=16 and cov>=.3)
def strictmatch(s,e,r):
 iou,cov,prec,ee=met(s,e,r);return iou>=.3 and cov>=.5 and prec>=.5
def ovmin(a,b,c,d):return max(0,min(b,d)-max(a,c)+1)/max(1,min(b-a+1,d-c+1))
def peaks(ws,maxn=4):
 sc=ws['scores'];en=ws['ends'];T=len(sc);out=[]
 for s in range(1,T-1):
  if np.isfinite(sc[s]) and sc[s]>=sc[s-1] and sc[s]>=sc[s+1]:out.append((float(sc[s]),s,int(en[s])))
 out.sort(reverse=True);sel=[]
 for z in out:
  if all(ovmin(z[1],z[2],q[1],q[2])<0.35 for q in sel):sel.append(z)
  if len(sel)>=maxn:break
 return sel
files=sorted(f for f in glob.glob('/tmp/durscan100-*.pkl') if f.rsplit('-',1)[1].split('.')[0].isdigit())
manifest=[json.loads(z) for z in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(z)['split']=='validation']
validix={r['id']:i for i,r in enumerate(manifest)}
def validation_index_for_selpos(sp):
 fs=glob.glob(f"/tmp/beam-config-fix01lowidx{sp}-*.pkl") or glob.glob(f"/tmp/beam-config-asc01lowidx{sp}-*.pkl")
 if not fs:return None
 return validix.get(pickle.load(open(fs[0],'rb'))['row'])
rows=[]
for f in files:
 sp=int(f.rsplit('-',1)[1].split('.')[0]);ii=validation_index_for_selpos(sp);x=pickle.load(open(f,'rb'))
 if ii is not None:rows.append((ii,x))

print('rows',len(rows),'missing',sorted(set(refs)-set(ii for ii,x in rows)))
oracle=[];candidates={}
for ii,x in rows:
 rf=refs.get(ii,[]);allc=[]
 for w,ws in x['words'].items():
  if 'scores' not in ws:continue
  for sc,s,e in peaks(ws):allc.append({'word':w,'score':sc,'start':s,'finish':e})
 candidates[ii]=allc
 for w,a,b in rf:
  if w not in cmd or w not in x['words'] or 'scores' not in x['words'][w]:continue
  ws=x['words'][w];sc=ws['scores'];en=ws['ends'];lo=max(0,a-30);hi=min(len(sc)-1,a+30)
  if lo>hi:continue
  s=int(np.argmax(sc[lo:hi+1])+lo);e=int(en[s]);iou,cov,prec,ee=met(s,e,(a,b))
  oracle.append({'score':float(sc[s]),'ii':ii,'word':w,'start':s,'finish':e,'ref':(a,b),'iou':iou,'cov':cov,'prec':prec,'enderr':ee})
print('oracle refs',len(oracle),'strict',sum(strictmatch(z['start'],z['finish'],z['ref']) for z in oracle),'end16',sum(abs(z['enderr'])<=16 and z['cov']>=.3 for z in oracle),'end8',sum(abs(z['enderr'])<=8 and z['cov']>=.3 for z in oracle))
print('enderr mean med q10 q90',*[round(float(v),2) for v in [np.mean([z['enderr'] for z in oracle]),np.median([z['enderr'] for z in oracle]),np.quantile([z['enderr'] for z in oracle],.1),np.quantile([z['enderr'] for z in oracle],.9)]])
print('worst oracle')
for z in sorted(oracle,key=lambda z:z['enderr'])[:8]:print({k:(round(v,2) if isinstance(v,float) else v) for k,v in z.items()})
# threshold sweep: reference-level recall and false candidate/row rates
for th in [-5,0,2,4,6,8,10,12,15,20]:
 reftot=refhit=stricttot=0;fp=0;zfa=0;zrows=0;posrows=0;posrowhit=0
 for ii,x in rows:
  rf=refs.get(ii,[]);acc=[z for z in candidates[ii] if z['score']>=th]
  hitrow=False
  for w,a,b in rf:
   if w not in cmd:continue
   reftot+=1
   ok=any(z['word']==w and abs(z['finish']-b)<=16 and met(z['start'],z['finish'],(a,b))[1]>=.3 for z in acc)
   okstrict=any(z['word']==w and strictmatch(z['start'],z['finish'],(a,b)) for z in acc)
   refhit+=ok;stricttot+=okstrict;hitrow|=ok
  for z in acc:
   if not any(z['word']==w and goodmatch(z['start'],z['finish'],(a,b)) for w,a,b in rf):
    fp+=1
    if ii in zero:zfa+=1
  if ii in zero:
   zrows+=1
  elif rf:posrows+=1;posrowhit+=hitrow
 print('th',th,'refend16',refhit,'/',reftot,'strict',stricttot,'fp',fp,'zeroFA',zfa,'zeroRows',zrows,'posrowhit',posrowhit)
# score distribution summaries for matching vs false candidates at broad generation
tr=[];fa=[];zsc=[]
for ii,x in rows:
 rf=refs.get(ii,[])
 for z in candidates[ii]:
  if any(z['word']==w and goodmatch(z['start'],z['finish'],(a,b)) for w,a,b in rf):tr.append(z['score'])
  else:
   fa.append(z['score'])
   if ii in zero:zsc.append(z['score'])
print('score true n q50 q90 max',len(tr),*[round(float(v),2) for v in [np.percentile(tr,50),np.percentile(tr,90),max(tr)]] if tr else [])
print('score false n q50 q90 max',len(fa),*[round(float(v),2) for v in [np.percentile(fa,50),np.percentile(fa,90),max(fa)]] if fa else [])
print('zero score n q90 max',len(zsc),*[round(float(v),2) for v in [np.percentile(zsc,90),max(zsc)]] if zsc else [])
