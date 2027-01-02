# Postprocess per-row lattice duration verifier candidates into realistic overlap-NMS
# events and row-level continuous command-spotting metrics. Validation development only.
import pickle,glob,os,collections
TAG=os.environ.get('OUTTAG','durverify');BEAMTAG=os.environ.get('BEAMTAG','nbp20all')
rows=[]
for p in sorted(glob.glob(f'/tmp/lattice-{TAG}-[0-9]*.pkl'),key=lambda x:int(x.rsplit('-',1)[1].split('.')[0])):
 ii=int(p.rsplit('-',1)[1].split('.')[0]);zz=pickle.load(open(p,'rb'))
 fs=glob.glob(f'/tmp/beam-config-{BEAMTAG}{ii}-*.pkl')
 refs=pickle.load(open(fs[0],'rb'))['refs'] if fs else []
 for z in zz:
  z['goodtrans']=any(z['word']==w for w,a,b in refs)
  z['refpresent']=bool(refs)
 rows.extend(zz)
print('loaded rows',len(set(z['ii'] for z in rows)),'candidates',len(rows),'strictgood',sum(z['good'] for z in rows),'transgood',sum(z['goodtrans'] for z in rows))
def ov(a,b,c,d):return max(0,min(b,d)-max(a,c)+1)/max(1,min(b-a+1,d-c+1))
def nms(rr,lam,th):
 rr=sorted([z for z in rr if z['score']-lam*z['durz']>=th],key=lambda z:-(z['score']-lam*z['durz']));keep=[]
 for z in rr:
  if all(ov(z['start'],z['finish'],q['start'],q['finish'])<0.2 for q in keep):keep.append(z)
 return keep
for lam,th in [(0,100),(20,100),(50,100),(100,50)]:
 by=collections.defaultdict(list)
 for z in rows:by[z['ii']].append(z)
 keep=[]
 for ii,rr in by.items():keep.extend(nms(rr,lam,th))
 strict_tp=sum(z['good'] for z in keep);strict_fp=sum(not z['good'] for z in keep)
 trans_tp=sum(z['goodtrans'] for z in keep);trans_fp=sum(not z['goodtrans'] for z in keep)
 posrows=set(z['ii'] for z in rows if z['refpresent']);negrows=set(z['ii'] for z in rows if not z['refpresent'])
 negfa=collections.defaultdict(int)
 for z in keep:
  if z['ii'] in negrows:negfa[z['ii']]+=1
 print('CONFIG',lam,th,'accepted',len(keep),'strictTPFP',strict_tp,strict_fp,'transTPFP',trans_tp,trans_fp,'targetfreeFArows',sum(bool(negfa[i]) for i in negrows),'/',len(negrows),'posrows',len(posrows),'negrows',len(negrows))
 print(' accepted false sample',[(z['ii'],z['row'],z['word'],round(z['score']-lam*z['durz'],1),z['start'],z['finish']) for z in keep if not z['goodtrans']][:25])
 print(' accepted true sample',[(z['ii'],z['row'],z['word'],round(z['score']-lam*z['durz'],1),z['start'],z['finish']) for z in keep if z['goodtrans']][:25])
pickle.dump(rows,open(f'/tmp/lattice-{TAG}-postprocessed.pkl','wb'))
