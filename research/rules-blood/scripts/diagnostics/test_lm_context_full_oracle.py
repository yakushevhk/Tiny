# Full all-candidate explicit n-gram/acoustic rescoring oracle.
# Unlike the first-pass diagnostic, the best competitor is recomputed after language-model fusion.
import sys,json,pickle,collections,re,math
import numpy as np
sys.path.insert(0,'/tmp')
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
# Reuse the expensive acoustic computation by importing and calling acoustic_rows once.
from test_lm_context_oracle import acoustic_rows,norm
import anti_lexicon_lib as AL
# acoustic_rows currently returns only best cost, so this compact variant reparses hidden cached details is impossible.
# We therefore exploit the fact candidate acoustic costs can be recomputed cheaply only for neighbors after loading; full implementation below duplicates scorer setup.
from build_fleurs_phone_rules import load_entries
from test_boundary_shift_oracle import load_model as load_wb,make_builder
from test_crossctx_oracle_competition import load as load_cc,make_seq,row_positions,basefor

def ngrams(files):
 uni=collections.Counter();bi=collections.Counter();prevc=collections.Counter()
 for fn in files:
  for line in open(fn):
   ws=norm(json.loads(line)['normalized_text']);uni.update(ws)
   for a,b in zip(ws,ws[1:]):bi[(a,b)]+=1;prevc[a]+=1
 N=sum(uni.values());V=len(uni)
 def lp_cond(w,prev,alpha=1.0):return math.log((bi[(prev,w)]+alpha*((uni[w]+1)/(N+V)))/(prevc[prev]+alpha))
 return lp_cond,uni,N

def compute(weight=0.5,shift=-10,pad=4):
 wm,wpmf,wa=load_wb('/tmp/triphone-gaussian-hiddenflux22-16-adapttrain.pkl');entries=load_entries();wbuild=make_builder(wm,wpmf,entries,'adaptive')
 cm,cpmf,ca=load_cc('/tmp/triphone-gaussian-crossctx22-backoff32.pkl');neigh=pickle.load(open('/tmp/antilexicon-neighbors-msw100.pkl','rb'))['neighbors']
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 wc={};ccache={};out=[]
 def ws(word,T):
  key=(word,T)
  if key not in wc:wc[key]=wbuild(word,T)
  return wc[key]
 def cs(word,left,right,T):
  key=(word,left,right,T)
  if key not in ccache:ccache[key]=make_seq(cm,cpmf,entries,word,left,right,T)
  return ccache[key]
 for row in rows:
  trace=traces[row['id']];words=trace['normalized_text'].split();wph=[[p.casefold() for p in entries[w]] if w in entries else None for w in words];Z,ta,tb=basefor(row['path'])
  for wi,w,ea,eb in row_positions(row,trace):
   if w not in neigh:continue
   fa=max(0,int(round(ea*4-14-ta))+shift-pad);fb=min(len(Z),max(fa+2,int(round(eb*4-14-ta))+shift+pad));Zi=Z[fa:fb]
   if len(Zi)<4:continue
   leftph=wph[wi-1][-1] if wi>0 and wph[wi-1] else '<w>';rightph=wph[wi+1][0] if wi+1<len(wph) and wph[wi+1] else '</w>'
   def ac(word):
    s,t,f=ws(word,len(Zi));cw=AL.strict_cost_mixed(Zi,np.array(s,dtype=np.int64),np.array(t,dtype=np.int64),*wa)
    ss,tt,mm=cs(word,leftph,rightph,len(Zi));cc=AL.strict_cost_mixed(Zi,np.array(ss,dtype=np.int64),np.array(tt,dtype=np.int64),*ca)
    if cw>=1e80:return weight*cc
    if cc>=1e80:return cw
    return cw+weight*cc
   costs={w:ac(w)}
   for x in neigh[w][:12]:costs[x['word']]=ac(x['word'])
   costs={k:v for k,v in costs.items() if v<1e80}
   prev=words[wi-1] if wi>0 else '<s>';nxt=words[wi+1] if wi+1<len(words) else '</s>'
   out.append({'word':w,'costs':costs,'prev':prev,'next':nxt,'len':len(Zi)})
 return out

def main():
 rows=compute();lp,uni,N=ngrams(['/tmp/tiny-fleurs-teacher-traces-upstream/beam1/fulltrain/index.jsonl'])
 pickle.dump(rows,open('/tmp/lm-full-acoustic-rows.pkl','wb'))
 def lm(word,prev,nxt,alpha):
  a=lp(word,prev,alpha) if prev!='<s>' else 0.0;b=lp(nxt,word,alpha) if nxt!='</s>' else 0.0
  return -(a+b)
 print('n',len(rows),flush=True)
 for alpha in [0.3,1.0,3.0]:
  for beta in [0,0.3,1,2,3,5,10]:
   wins=[];med=[]
   for r in rows:
    scores={w:c+beta*lm(w,r['prev'],r['next'],alpha) for w,c in r['costs'].items()}
    target=r['word'];best,bw=min((v,k) for k,v in scores.items() if k!=target)
    wins.append(scores[target]<=best);med.append(scores[target]-best)
   print('alpha',alpha,'beta',beta,'win',float(np.mean(wins)),'med',float(np.median(med)),flush=True)
if __name__=='__main__':main()
