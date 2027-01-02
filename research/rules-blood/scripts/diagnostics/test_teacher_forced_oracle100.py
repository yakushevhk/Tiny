# Offline oracle diagnostic: can exact TinyASR forced-alignment score distinguish the correct label among hybrid top-5?
# Research only; never runtime. Uses cached encoder computation only indirectly because the current instrumented CLI encodes per invocation.
import sys,json,numpy as np,subprocess,time,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import importlib.util
ROOT=Path('/home/ubuntu/repos/Tiny')
spec=importlib.util.spec_from_file_location('tok',ROOT/'research/rules-blood/scripts/validate_tokenizer_roundtrip.py');tok=importlib.util.module_from_spec(spec);spec.loader.exec_module(tok)
INV,PIECES=tok.load();ALLOWED=tok.russian_allowed(PIECES,INV['settings'])
def forced_ids(text):
 for v in [text[:1].upper()+text[1:],text]:
  ids=tok.encode_phrase(PIECES,ALLOWED,v)
  if ids:return ids
 return []
rows=SM.load_rows(str(ROOT/'research/rules-blood/data/msw-ru-100-train80-manifest.jsonl'));byid={x['id']:x for x in rows}
z=np.load('/tmp/msw100-validation-score-matrices.npz',allow_pickle=True);Ss=z['Ss'];St=z['St'];labs=[str(x) for x in z['labs']];true=[str(x) for x in z['true']];ids=[str(x) for x in z['ids']]
N=int(os.environ.get('ORACLE_ROWS','200'));outroot=Path('/tmp/msw100-forced-oracle');outroot.mkdir(exist_ok=True)
jobs=[];meta=[]
for ri in range(N):
 Zs=(Ss[ri]-Ss[ri].mean())/(Ss[ri].std()+1e-9);Zt=(St[ri]-St[ri].mean())/(St[ri].std()+1e-9);Z=.7*Zs+.3*Zt;cand=np.argsort(Z)[:5]
 row=byid[ids[ri]]
 for ci in cand:
  lab=labs[ci];fids=forced_ids(lab)
  if not fids:continue
  prefix=outroot/(ids[ri]+'-'+lab)
  final=Path(str(prefix)+'.final.json')
  if not final.exists():
   cmd=[str(ROOT/'research/tinyasr-instrumented/target/release/trace_teacher'),'--model',str(ROOT/'models/en-ru-uk.tzf'),'--wav',row['path'],'--out',str(prefix),'--id',ids[ri]+'-'+lab,'--ref',lab,'--beam','1','--lang','ru','--force-ids',','.join(map(str,fids))]
   jobs.append((cmd,ri,lab,len(fids)))
  else:meta.append((ri,lab,len(fids)))
print('jobs',len(jobs),'cached',len(meta),flush=True)
def one(j):
 cmd,ri,lab,nt=j;cp=subprocess.run(cmd,capture_output=True,text=True)
 return ri,lab,nt,cp.returncode,cp.stderr[-200:]
t=time.time();errs=[]
with ThreadPoolExecutor(max_workers=int(os.environ.get('ORACLE_JOBS','5'))) as ex:
 for k,(ri,lab,nt,rc,err) in enumerate(ex.map(one,jobs),1):
  if rc:errs.append((ri,lab,err))
  if k%100==0:print('done',k,'sec',time.time()-t,flush=True)
# collect
res=[]
for ri in range(N):
 row=byid[ids[ri]];Zs=(Ss[ri]-Ss[ri].mean())/(Ss[ri].std()+1e-9);Zt=(St[ri]-St[ri].mean())/(St[ri].std()+1e-9);Z=.7*Zs+.3*Zt;cand=np.argsort(Z)[:5]
 rr=[]
 for ci in cand:
  lab=labs[ci];p=outroot/(ids[ri]+'-'+lab+'.final.json')
  if p.exists():
   x=json.load(open(p));ev=[e for e in x.get('forced_events',[]) if not e.get('blank')]
   rr.append({'label':lab,'correct':lab==true[ri],'score':x.get('forced_score'),'tokens':len(ev),'events':len(x.get('forced_events',[])),'score_per_token':(x.get('forced_score') or -1e9)/max(1,len(ev))})
 if rr:res.append({'row':ri,'true':true[ri],'cands':rr,'hybrid':rr[0]['label']})
outs=[]
for mode in ['score','score_per_token']:
 acc=sum(max(x['cands'],key=lambda z:z[mode] if z[mode] is not None else -1e9)['correct'] for x in res)
 hyb=sum(x['hybrid']==x['true'] for x in res);top=sum(any(z['correct'] for z in x['cands']) for x in res)
 outs.append({'mode':mode,'oracle_acc':acc/len(res),'correct':acc,'hybrid_acc':hyb/len(res),'top5':top/len(res),'rows':len(res)})
print(json.dumps({'results':outs,'errors':len(errs),'seconds':time.time()-t},ensure_ascii=False))
with open('/tmp/msw100-forced-oracle-results.json','w') as f:json.dump({'results':outs,'rows':res,'errors':errs},f,ensure_ascii=False,indent=2)
for x in res[:20]:print(x)
