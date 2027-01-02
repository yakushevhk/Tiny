# Build exact sparse add-alpha Russian Wikipedia bigram artifacts with configurable vocabulary size.
# Fixed-input variant expects correctly NFC-recomposed n-gram counts.
# Aggregate counts only; no article text is redistributed.
import pickle,collections,math,numpy as np,sys,json,os
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from test_continuous_unigram_beam import norm
from build_fleurs_phone_rules import load_entries
TOPN=int(os.environ.get('TOPN','5000'));alpha=float(os.environ.get('ALPHA','3'))
x=pickle.load(open(os.environ.get('NGRAMS','/tmp/ruwiki-ngrams-10g-fixed.pkl'),'rb'));uni=x['uni'];bi=x['bi'];prevc=collections.Counter()
for (a,b),v in bi.items():prevc[a]+=v
c=collections.Counter()
for line in open('/tmp/tiny-fleurs-teacher-traces-upstream/beam1/fulltrain/index.jsonl'):c.update(norm(json.loads(line)['normalized_text']))
entries=load_entries();targets=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'].keys()
# Keep every upstream/training-derived word from the 1808-word control, then add the
# most frequent Wikipedia words that have explicit MFA pronunciations.
base=({w for w,v in c.items() if v>=3}|set(targets))&set(entries)
ranked=sorted((w for w in uni if w in entries),key=lambda w:-uni[w])
vocab=sorted(base|set(ranked[:TOPN]));idx={w:i for i,w in enumerate(vocab)};N=sum(uni.values());V=len(uni)+1
ep=[];en=[];ec=[];rowconst=np.empty(len(vocab),np.float32);byprev=collections.defaultdict(list)
for (a,b),v in bi.items():
 if a in idx and b in idx:byprev[a].append((b,v))
for i,a in enumerate(vocab):
 den=prevc[a]+alpha;rowconst[i]=math.log(den)
 for b,v in byprev.get(a,[]):
  j=idx[b];p=(v+alpha*((uni[b]+1)/(N+V)))/den
  ep.append(i);en.append(j);ec.append(-math.log(p))
out=os.environ.get('OUT',f'/tmp/ruwiki-sparse-lm-fixed-top{TOPN}-alpha{alpha:g}.npz')
np.savez_compressed(out,vocab=np.array(vocab),edge_prev=np.array(ep,np.int32),edge_next=np.array(en,np.int32),edge_cost=np.array(ec,np.float32),rowconst=rowconst,up=np.array([(uni.get(w,0)+1)/(N+V) for w in vocab],np.float32),alpha=np.float32(alpha),unigram=np.array([-math.log((uni.get(w,0)+1)/(N+V)) for w in vocab],np.float32))
print(json.dumps({'out':out,'edges':len(ep),'vocab':len(vocab),'base':len(base),'topn':TOPN,'alpha':alpha}),flush=True)
