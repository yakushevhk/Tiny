# Fast direct scan-candidate acceptance evaluation for compact compositional lattices.
import pickle,glob,json,re,os,numpy as np
TAG=os.environ.get('OUTTAG','compositionalc')
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
cont=[json.loads(x) for x in open('/tmp/fleurs-continuous-validation.jsonl',encoding='utf-8')]
negtrue={ii:set(re.findall(r'[а-яё]+',cont[ii]['ref'].casefold())) for ii in range(len(cont))}
meta=pickle.load(open(os.environ.get('BEAMMETA','/tmp/beammeta-asc01lowidx.pkl'),'rb'))
def overlap(a,b,c,d):return max(0,min(b,d)-max(a,c)+1)/max(1,min(b-a+1,d-c+1))
rows={}
for p in sorted(glob.glob(f'/tmp/lattice-{TAG}-[0-9]*.pkl')):
 m=re.search(r'-(\d+)\.pkl$',p)
 if not m:continue
 ii=int(m.group(1))
 if os.environ.get('ROWFILTER') and ii not in set(map(int,os.environ['ROWFILTER'].split(','))):continue
 rows[ii]=pickle.load(open(p,'rb'))
print('TAG',TAG,'rows',sorted(rows),'n',len(rows),flush=True)
def prep_row(x):
 anti=[q for q in x if q['word'] not in targets];out=[]
 antiov=float(os.environ.get('ANTIOV','0.7'))
 for z in x:
  if z['word'] not in targets:continue
  amax=0.0;aov=0.0;aw=''
  for q in anti:
   ov=overlap(z['start'],z['finish'],q['start'],q['finish'])
   if ov>=antiov and float(q['score'])>amax:aov=ov;amax=float(q['score']);aw=q['word']
  z=dict(z);z['antiscore']=amax;z['antiov']=aov;z['antiword']=aw;z['antimargin']=float(z['score'])-amax if aov>=antiov else 999.0
  out.append(z)
 return out
prepped={ii:prep_row(x) for ii,x in rows.items()}
def evaluate(scorefn,thr,antimp=20,nmsov=0.3):
 tp=fp=refhit=0;posrows=set();negrows=set();accdetail={}
 for ii,cands0 in prepped.items():
  refs=meta.get(ii,{}).get('refs',[]);cand=[]
  for z in cands0:
   if z['antiov']>=float(os.environ.get('ANTIOV','0.7')) and z['antiscore']-float(z['score'])>=antimp:continue
   sc=scorefn(z)
   if sc>=thr:cand.append((sc,z))
  acc=[]
  for sc,z in sorted(cand,key=lambda q:-q[0]):
   if any(overlap(z['start'],z['finish'],q['start'],q['finish'])>nmsov for q in acc):continue
   acc.append(z)
  accdetail[ii]=acc;hit=set()
  for k,(rw,ra,rb) in enumerate(refs):
   if any(z['word']==rw and overlap(z['start'],z['finish'],ra,rb)>=0.3 for z in acc):hit.add(k)
  fp0=0
  for z in acc:
   good=any(z['word']==rw and overlap(z['start'],z['finish'],ra,rb)>=0.3 for rw,ra,rb in refs)
   if ii>=78 and not refs and z['word'] in negtrue.get(ii,set()):good=True
   fp0+=not good
  tp+=len(hit);fp+=fp0;refhit+=len(hit)
  if refs and hit:posrows.add(ii)
  if ii>=78 and not refs and any(z['word'] not in negtrue.get(ii,set()) for z in acc):negrows.add(ii)
 return tp,fp,refhit,len(posrows),len(negrows),accdetail
funcs={
 'raw':lambda z:z['score'],
 'mean':lambda z:z.get('mean',z['score']),
 'antim':lambda z:z['score']+float(os.environ.get('ANTIWB','0.5'))*z['antimargin'],
 'durmix':lambda z:z['score']-z.get('durz',0)-10*z.get('durchi',0)-8*abs(np.log(max(z.get('durrate',1),0.05))),
 'rankmix':lambda z:z.get('mean',z['score'])-5*np.log1p(z.get('rank',999))-10*abs(np.log(max(z.get('durrate',1),0.05))),
}
if __name__=='__main__':
 names=os.environ.get('FUNCS','raw,antim,durmix').split(',')
 thrs=[float(x) for x in os.environ.get('THRS','0,10,20,30,40').split(',')]
 ants=[float(x) for x in os.environ.get('ANTIMPS','20').split(',')]
 for name in names:
  if name not in funcs:continue
  print(name,'antimp thr tp fp refhit posrows negfa',flush=True)
  for antimp in ants:
   for thr in thrs:print(' ',antimp,thr,evaluate(funcs[name],thr,antimp)[:5],flush=True)
 if os.environ.get('INSPECT','0')=='1':
  tp,fp,rh,pr,nf,det=evaluate(funcs[os.environ.get('SCOREFN','raw')],float(os.environ.get('THR','20')),float(os.environ.get('ANTIMP','20')))
  print('INSPECT',(tp,fp,rh,pr,nf))
  for ii in sorted(det):print('ROW',ii,[(z['word'],z['start'],z['finish'],round(z['score'],1),round(z['antimargin'],1),z['antiword']) for z in det[ii]])
