# Small validation sweep for the flat continuous unigram lexicon beam.
import sys,json,pickle,collections,re,math,time,os
import numpy as np
sys.path.insert(0,'/tmp')
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from test_continuous_unigram_beam import build_lexicon,decode,emissions_parallel,filler_frames,norm
from test_boundary_shift_oracle import load_model
from build_fleurs_phone_rules import load_entries

def setup():
 entries=load_entries();model,pmf,a=load_model('/tmp/triphone-gaussian-hiddenflux22-16-adapttrain.pkl')
 anti=pickle.load(open('/tmp/antilexicon-costnorm-hiddenflux22-minfreq5.pkl','rb'))['stats'].keys();targets=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'].keys()
 vocab=sorted((set(anti)|set(targets))&set(entries));lex=build_lexicon(vocab,entries,model,pmf)
 uniC=collections.Counter()
 for line in open('/tmp/tiny-fleurs-teacher-traces-upstream/beam1/fulltrain/index.jsonl'):uniC.update(norm(json.loads(line)['normalized_text']))
 N=sum(uniC.values());V=len(uniC)+1;uni=np.array([-math.log((uniC[w]+1)/(N+V)) for w in vocab],dtype=np.float32)
 fm=pickle.load(open('/tmp/fleurs-phonebackoff-cross22-low35-filler.pkl','rb'));fargs=(fm['means'].astype(np.float32),(1/np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),np.log(np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),fm['log_weights'].astype(np.float32))
 return entries,model,pmf,a,vocab,lex,uni,fargs,set(targets)

def feat(r):
 base,ta,tb=B.uv_detail(readwav(r['path']),'uv','cep-energy',trim_rel=0.02,trim_pad=6);pad=np.pad(base,((6,6),(0,0)),mode='edge');return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(base))],axis=0).astype(np.float32)
def main(limit=8):
 entries,model,pmf,a,vocab,lex,uni,fargs,targetset=setup();rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 rows=rows[:limit]
 params=[]
 for wip in [0,20,50,100,200]:
  for fp in [0,-2,5]:params.append((wip,fp))
 agg={(w,f):{'hit':0,'reftarget':0,'false':0,'dec':0,'events':0} for w,f in params}
 for ri,r in enumerate(rows):
  Z=feat(r);emi=emissions_parallel(Z,lex['cls'],lex['typ'],*a);fc=filler_frames(Z,*fargs)
  ref=norm(json.loads(traces if False else '{}')) if False else None
  # use teacher normalized reference for evaluation only
  tr={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}[r['id']]['normalized_text']
  refwords=norm(tr);reft=set(refwords)&targetset
  print('row',r['id'],'ref targets',sorted(reft),flush=True)
  for wip,fp in params:
   out=decode(Z,lex,emi,fc,uni,wip=wip,fp=fp);words=[vocab[w] for w,a,b in out['events']];dect=set(words)&targetset
   g=agg[(wip,fp)];g['hit']+=len(dect&reft);g['reftarget']+=len(reft);g['false']+=len(dect-reft);g['dec']+=len(dect);g['events']+=len(words)
   if ri<2:print('wip fp',wip,fp,'hit',sorted(dect&reft),'false',sorted(dect-reft),'words',' '.join(words[:30]),flush=True)
 for k,g in sorted(agg.items()):print('PARAM',k,'target recall',g['hit'],'/',g['reftarget'],'false',g['false'],'dec',g['dec'],'events',g['events'],flush=True)
if __name__=='__main__':main()
