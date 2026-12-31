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
def decode_one(F,E,owners,local,starts,predarr,root,term_label,term_len,nlab,normmode):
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
    if prev[st]<best:best=prev[st]
    # Exact generalized DTW/Viterbi predecessors. Besides self-repetition,
    # diagonal moves consume input+template, while same-row template moves compress
    # several template states into one input frame. Ascending trie/state order is topological.
    if st>aa:
     pred=st-1
     if prev[pred]<best:best=prev[pred]
     if cur[pred]<best:best=cur[pred]
    else:
     for pp in range(predarr.shape[1]):
      pa=predarr[a,pp]
      if pa>=0:
       last=starts[pa+1]-1
       if prev[last]<best:best=prev[last]
       if cur[last]<best:best=cur[last]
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
def decode_all(Fs,lens,E,owners,local,starts,predarr,root,term_label,term_len,nlab,normmode):
 out=np.empty((len(lens),nlab))
 for i in prange(len(lens)):out[i]=decode_one(Fs[i,:lens[i]],E,owners,local,starts,predarr,root,term_label,term_len,nlab,normmode)
 return out

# Continuous free-start variant: a lexical path may restart at any input frame.
# Tracks consumed input-frame path length so terminal scores remain normalized elastic-segment costs.
@njit(cache=True)
def decode_cont_one(F,E,owners,local,starts,predarr,root,term_label,term_len,nlab,self_pen,prog_pen):
 ns=len(owners);na=len(predarr);inf=1e20;prev=np.full(ns,inf);cur=np.full(ns,inf);lp=np.full(ns,0.0);lc=np.full(ns,0.0)
 bestscore=np.full(nlab,inf);bestframe=np.full(nlab,-1,dtype=np.int32)
 # initialize root arcs at first input frame
 for q in range(len(root)):
  a=root[q]
  if a>=0:
   st=starts[a];d=F[0]-E[st];prev[st]=np.dot(d,d)/len(d);lp[st]=1.0
 for ti in range(len(F)):
  if ti>0:
   cur.fill(inf);lc.fill(0.0)
   for a in range(na):
    aa=starts[a];bb=starts[a+1]
    isroot=False
    for q in range(len(root)):
     if root[q]==a:isroot=True
    for st in range(aa,bb):
     k=local[st];best=inf;blen=0.0
     if prev[st]+self_pen<best:best=prev[st]+self_pen;blen=lp[st]+1.0
     if st>aa:
      pred=st-1
      if prev[pred]+prog_pen<best:best=prev[pred]+prog_pen;blen=lp[pred]+1.0
      if cur[pred]+prog_pen<best:best=cur[pred]+prog_pen;blen=lc[pred]
     else:
      for pp in range(predarr.shape[1]):
       pa=predarr[a,pp]
       if pa>=0:
        last=starts[pa+1]-1
        if prev[last]+prog_pen<best:best=prev[last]+prog_pen;blen=lp[last]+1.0
        if cur[last]+prog_pen<best:best=cur[last]+prog_pen;blen=lc[last]
      # free lexical restart at this frame: current frame becomes length 1
      if isroot and 0.0<best:
       best=0.0;blen=1.0
     if best<inf:
      d=F[ti]-E[st];cur[st]=best+np.dot(d,d)/len(d);lc[st]=blen
   tmp=prev;prev=cur;cur=tmp;tmpl=lp;lp=lc;lc=tmpl
  # terminal states reachable ending at this frame
  use=prev if ti>0 else prev
  for a in range(na):
   lab=term_label[a]
   if lab>=0:
    st=starts[a+1]-1
    if use[st]<inf and lp[st]>0:
     val=use[st]/(lp[st]+term_len[lab])
     if val<bestscore[lab]:bestscore[lab]=val;bestframe[lab]=ti
 return bestscore,bestframe
@njit(cache=True)
def decode_cont_row(path_encode,F,E,owners,local,starts,predarr,root,term_label,term_len,nlab,self_pen,prog_pen):
 return decode_cont_one(F,E,owners,local,starts,predarr,root,term_label,term_len,nlab,self_pen,prog_pen)

from msc_features import frames_from_pcm,cmvn,CEP
def uv_untrimmed(x):
 f=frames_from_pcm(x);z=cmvn(f)[:,:CEP];z=z/(z.std(axis=0)+1e-6);w=np.array([1.0]*5+[.55]*8);cep=z[:,:13]*w
 ee=f[:,CEP].astype(float);zc=f[:,CEP+1].astype(float);ee=(ee-ee.mean())/(ee.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 return np.concatenate([cep,(.5*ee)[:,None],(.5*zc)[:,None]],1).astype(np.float32)
rows=[json.loads(x) for x in open(OUT+'/data/fleurs-ru-exact-speaker-manifest.jsonl')]
held=[x for x in rows if x['split']=='heldout']
print('continuous rows',len(held),flush=True)
t0=time.time();outs=[]
for x in held:
 F=uv_untrimmed(readwav(x['path']))
 sc,fr=decode_cont_one(F,E,owners,local,starts,predarr,root,term_label,term_len,len(labs),0.0,.03)
 order=np.argsort(sc);outs.append({'id':x['id'],'best_label':labs[order[0]],'best_score':float(sc[order[0]]),'second':float(sc[order[1]]),'margin':float(sc[order[1]]-sc[order[0]]),'best_frame':int(fr[order[0]]),'frames':len(F),'top5':[(labs[i],float(sc[i]),int(fr[i])) for i in order[:5]]})
 print('row',len(outs),x['id'],'best',outs[-1]['best_label'],outs[-1]['best_score'],'margin',outs[-1]['margin'],'sec',time.time()-t0,flush=True)
json.dump({'decoder':'free-start generalized lexicon trie','prog_pen':.03,'rows':outs},open('/tmp/msw100-trie-continuous-oov.json','w'),ensure_ascii=False,indent=2)
# Compare against isolated validation terminal score distribution and threshold/coverage operating points.
z=np.load('/tmp/msw100-trie-validation.npz',allow_pickle=True);S=z['S'];true=z['true'];ilabs=list(z['labs']);pred=np.argmin(S,1);correct=np.array([ilabs[j]==true[i] for i,j in enumerate(pred)]);best=S[np.arange(len(true)),pred];margin=np.sort(S,axis=1)[:,1]-best
cb=np.array([x['best_score'] for x in outs]);cm=np.array([x['margin'] for x in outs])
for q in [.5,.7,.8,.85,.9,.95]:
 th=np.quantile(best,q);rate=np.mean(cb<=th);print('threshold isolated-best-q',q,th,'continuous rows <=',rate,'count',int((cb<=th).sum()),flush=True)
for mq in [0,.25,.5]:
 mm=np.quantile(margin,mq)
 for q in [.85,.95]:
  th=np.quantile(best,q);sel=(best<=th)&(margin>=mm);print('op bestq',q,'marginq',mq,'isolated coverage',sel.mean(),'correct/all',np.mean(correct&sel),'continuous accepted',np.mean((cb<=th)&(cm>=mm)),flush=True)
