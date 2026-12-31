# Controlled comparison: center+delta explicit Gaussian emissions in the continuous lexicon beam.
import sys,json,pickle,collections,math
import numpy as np
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from test_continuous_unigram_beam import build_lexicon,decode,emissions_lexicon,filler_frames,norm
from test_boundary_shift_oracle import load_model
from build_fleurs_phone_rules import load_entries

def dfeat(r):
 base,ta,tb=B.uv_detail(readwav(r['path']),'uv','cep-energy',trim_rel=0.02,trim_pad=6);pad=np.pad(base,((6,6),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+6] if j==6 else pad[i+j]-pad[i+6] for j in range(13)]) for i in range(len(base))],axis=0).astype(np.float32)

def main(limit=8):
 entries=load_entries();model,pmf,a=load_model('/tmp/triphone-gaussian-hiddenflux22delta-16-adapttrain.pkl')
 anti=pickle.load(open('/tmp/antilexicon-costnorm-hiddenflux22-minfreq5.pkl','rb'))['stats'].keys();targets=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'].keys();vocab=sorted((set(anti)|set(targets))&set(entries));lex=build_lexicon(vocab,entries,model,pmf)
 uniC=collections.Counter()
 for line in open('/tmp/tiny-fleurs-teacher-traces-upstream/beam1/fulltrain/index.jsonl'):uniC.update(norm(json.loads(line)['normalized_text']))
 N=sum(uniC.values());V=len(uniC)+1;uni=np.array([-math.log((uniC[w]+1)/(N+V)) for w in vocab],dtype=np.float32)
 fm=pickle.load(open('/tmp/fleurs-phonebackoff-delta-low35-filler.pkl','rb'));fargs=(fm['means'].astype(np.float32),(1/np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),np.log(np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),fm['log_weights'].astype(np.float32))
 rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation'];tr={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')};targetset=set(targets)
 print('vocab',len(vocab),'states',lex['nstates'],flush=True)
 for wip in [20,50]:
  for skip in [1e30,10]:
   hit=refn=false=dec=events=0
   for ri,r in enumerate(rows[:limit]):
    Z=dfeat(r);emi,emap=emissions_lexicon(Z,lex,*a);fc=filler_frames(Z,*fargs);reft=set(norm(tr[r['id']]['normalized_text']))&targetset
    out=decode(Z,lex,emi,fc,uni,wip=wip,fp=0,skip=skip,emap=emap);words=[vocab[w] for w,aa,bb in out['events']];dect=set(words)&targetset
    hit+=len(dect&reft);refn+=len(reft);false+=len(dect-reft);dec+=len(dect);events+=len(words)
    if wip==20 and skip==10:print('row',r['id'],'reft',sorted(reft),'hit',sorted(dect&reft),'false',sorted(dect-reft),'words',' '.join(words[:35]),flush=True)
   print('PARAM',wip,skip,'recall',hit,'/',refn,'false',false,'dec',dec,'events',events,flush=True)
if __name__=='__main__':main()
