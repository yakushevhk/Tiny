# Explicit compositional lexicon-trie/Viterbi diagnostic.
# Decoder state is (trie arc, within-unit template state); emissions are deterministic DSP distances.
# No neural/ML inference. This is the first true unit-sequenced finite-state decoding ablation,
# unlike concatenated whole-word template DTW.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from numba import njit,prange
OUT='/home/ubuntu/repos/Tiny/research/rules-blood';B.uv_detail=TM.uv_detail_loose_energy
art=json.load(open(OUT+'/artifacts/rules-msw100-alltrain-pieces-compositional.json'))
# Build lexical trie arcs. Each arc consumes one context-dependent piece-unit prototype.
nodes={():0};node_keys=[()];arc=[];children={0:[]};terminal={}
def nodefor(key):
 if key not in nodes:
  nodes[key]=len(node_keys);node_keys.append(key);children[nodes[key]]=[]
 return nodes[key]
for entry in art['lexicon']:
 keys=entry['unit_keys'];prefix=()
 for pos,k in enumerate(keys):
  pn=nodefor(prefix);child=prefix+(k,);cn=nodefor(child)
  a=len(arc);frames=np.array(art['units'][k]['frames'],dtype=np.float32)
  arc.append({'parent':pn,'node':cn,'key':k,'frames':frames});children[pn].append(a)
  if pos+1==len(keys):terminal.setdefault(cn,[]).append((a,entry['label']))
  prefix=child
print('trie nodes',len(node_keys),'arcs',len(arc),'states',sum(len(a['frames']) for a in arc),flush=True)
# Flatten state arrays: state k of arc a consumes emission template frame k.
starts=[];owners=[];local=[];em=[]
for ai,a in enumerate(arc):
 starts.append(len(owners))
 for k,f in enumerate(a['frames']):owners.append(ai);local.append(k);em.append(f)
starts.append(len(owners));owners=np.array(owners,dtype=np.int32);local=np.array(local,dtype=np.int32);starts=np.array(starts,dtype=np.int32);E=np.array(em,dtype=np.float32)
# predecessor arcs that can enter each arc: parent-terminal chain logic is represented by immediate prior arcs, not terminal words.
inarc=[];outchild=[]
for ai,a in enumerate(arc):
 preds=[]
 # arcs ending in this arc's parent node: any arc whose node == parent
 for pi,p in enumerate(arc):
  if p['node']==a['parent']:preds.append(pi)
 inarc.append(np.array(preds,dtype=np.int32))
outchild=[np.array(children.get(a['node'],[]),dtype=np.int32) for a in arc]
# Root arcs.
root=np.array(children[0],dtype=np.int32)
# terminal arc -> label index
labs=sorted(x['label'] for x in art['lexicon']);term_label=np.full(len(arc),-1,dtype=np.int32)
for node,vals in terminal.items():
 for a,lab in vals:term_label[a]=labs.index(lab)
# template-state length of the complete lexical path ending at each terminal arc
term_len=np.zeros(len(labs),dtype=np.float32)
for node,vals in terminal.items():
 for a,lab in vals:
  total=0;aa=a
  while True:
   total+=len(arc[aa]["frames"]);par=arc[aa]["parent"]
   preds=[pi for pi,p in enumerate(arc) if p["node"]==par]
   if not preds:break
   aa=preds[0]
  term_len[labs.index(lab)]=total
maxpred=max(len(x) for x in inarc) if inarc else 1
predarr=np.full((len(arc),maxpred),-1,dtype=np.int32)
for i,x in enumerate(inarc):
 for q,v in enumerate(x):predarr[i,q]=v
maxch=max(len(x) for x in outchild) if outchild else 1
childarr=np.full((len(arc),maxch),-1,dtype=np.int32)
for i,x in enumerate(outchild):
 for q,v in enumerate(x):childarr[i,q]=v
@njit(cache=True)
def decode_one(F,E,owners,local,starts,predarr,root,term_label,term_len,nlab,normmode,self_pen,prog_pen):
 ns=len(owners);na=len(predarr);inf=1e20;prev=np.full(ns,inf);cur=np.full(ns,inf)
 # initialize root arcs at first input frame, state 0 only
 for q in range(len(root)):
  a=root[q]
  if a>=0:
   st=starts[a];d=F[0]-E[st];prev[st]=np.dot(d,d)/len(d)
 for ti in range(1,len(F)):
  cur.fill(inf)
  for a in range(na):
   aa=starts[a];bb=starts[a+1]
   for st in range(aa,bb):
    k=local[st];best=inf
    # self-loop/repetition of same template state
    if prev[st]+self_pen<best:best=prev[st]+self_pen
    # Exact generalized DTW/Viterbi predecessors. Besides self-repetition,
    # diagonal moves consume input+template, while same-row template moves compress
    # several template states into one input frame. Ascending trie/state order is topological.
    if st>aa:
     pred=st-1
     if prev[pred]+prog_pen<best:best=prev[pred]+prog_pen
     if cur[pred]+prog_pen<best:best=cur[pred]+prog_pen
    else:
     for pp in range(predarr.shape[1]):
      pa=predarr[a,pp]
      if pa>=0:
       last=starts[pa+1]-1
       if prev[last]+prog_pen<best:best=prev[last]+prog_pen
       if cur[last]+prog_pen<best:best=cur[last]+prog_pen
    if best<inf:
     d=F[ti]-E[st];cur[st]=best+np.dot(d,d)/len(d)
  tmp=prev;prev=cur;cur=tmp
 # collect terminal last states
 out=np.full(nlab,inf)
 for a in range(na):
  lab=term_label[a]
  if lab>=0:
   val=prev[starts[a+1]-1]
   if val<out[lab]:out[lab]=val
 if normmode==1:
  # divide by input frame count plus a crude length of each word's terminal path unavailable here; use input only for now
  out=out/(len(F)+term_len)
 else:out=out/(len(F)+1)
 return out
@njit(parallel=True,cache=True)
def decode_all(Fs,lens,E,owners,local,starts,predarr,root,term_label,term_len,nlab,normmode,self_pen,prog_pen):
 out=np.empty((len(lens),nlab))
 for i in prange(len(lens)):out[i]=decode_one(Fs[i,:lens[i]],E,owners,local,starts,predarr,root,term_label,term_len,nlab,normmode,self_pen,prog_pen)
 return out
rows=SM.load_rows(OUT+'/data/msw-ru-100-train80-manifest.jsonl');validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=np.array([rows[i]['label'] for i in validx]);labix=np.array([labs.index(x) for x in true]);feats=[]
for i in validx:feats.append(B.uv_detail(readwav(rows[i]['path']),'uv','cep-energy')[0].astype(np.float32))
mx=max(len(x) for x in feats);F=np.zeros((len(feats),mx,15),dtype=np.float32);lens=np.array([len(x) for x in feats],dtype=np.int32)
for i,x in enumerate(feats):F[i,:len(x)]=x
print('features ready',F.shape,flush=True)
t0=time.time()
bestS=None;bestkey=None
for self_pen,prog_pen in [(0.0,0.0),(0.0,0.003),(0.0,0.01),(0.003,0.0),(0.003,0.003),(0.01,0.0),(0.01,0.01),(0.03,0.0),(0.0,0.03)]:
 S=decode_all(F,lens,E,owners,local,starts,predarr,root,term_label,term_len,len(labs),1,self_pen,prog_pen);pred=np.argmin(S,1);acc=np.mean(pred==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))]);print('trie norm1 selfpen',self_pen,'progpen',prog_pen,'acc',acc,'top5',top5,'sec',time.time()-t0,flush=True)
 if bestkey is None or acc>bestkey[0]:bestkey=(acc,self_pen,prog_pen);bestS=S
S=bestS
np.savez('/tmp/msw100-trie-validation.npz',S=S,labs=np.array(labs),true=true)
