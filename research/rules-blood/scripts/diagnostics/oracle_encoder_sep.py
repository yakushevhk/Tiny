import json,numpy as np,os,pickle,sys
d='/tmp/tiny-fleurs-teacher-traces-upstream-activations/beam1/fulltrain/'
rows=[]
for line in open(d+'index.jsonl'):
 r=json.loads(line)
 if os.path.exists(d+r['id']+'-encoder_output.f32bin') and os.path.exists(d+r['id']+'.final.json'):rows.append(r)
print('rows with traces',len(rows))
rows=rows[:150]
pool={}
for r in rows:
 E=np.fromfile(d+r['id']+'-encoder_output.f32bin',dtype=np.float32)
 nf=r['encoder_frames'];E=E.reshape(nf,-1)
 x=json.load(open(d+r['id']+'.final.json'))
 ev=[z for z in x.get('forced_events',[]) if not z.get('blank')]
 for e in ev:
  c=str(e.get('piece','')).casefold()
  a=int(e['frame']);b=min(nf,a+int(e.get('duration',1)))
  if b<=a:continue
  pool.setdefault(c,[]).append(E[a:b])
# aggregate
cls={c:np.concatenate(v,axis=0) for c,v in pool.items() if sum(len(z) for z in v)>=30}
print('classes',len(cls))
# nearest-centroid accuracy frame-wise
cent={c:X.mean(0) for c,X in cls.items()}
names=sorted(cls)
C=np.stack([cent[c] for c in names])
Cn=C/(np.linalg.norm(C,axis=1,keepdims=True)+1e-9)
targets=['ша','вал','▁это','▁при','вет','▁с','жа','ство']
for tc in targets:
 if tc not in cls:print(tc,'missing');continue
 X=cls[tc]
 sub=X[np.linspace(0,len(X)-1,min(200,len(X))).round().astype(int)]
 Xn=sub/(np.linalg.norm(sub,axis=1,keepdims=True)+1e-9)
 sims=Xn@Cn.T
 ti=names.index(tc)
 ranks=[]
 for i in range(len(sub)):
  order=np.argsort(-sims[i]);ranks.append(int(np.where(order==ti)[0][0]))
 print(tc,'oracle-encoder nearest-centroid medrank',int(np.median(ranks)),'top1frac',round(float(np.mean([r==0 for r in ranks])),2),'n',len(X))
pickle.dump({'cls_names':names},open('/tmp/oracle-cls.pkl','wb'))
