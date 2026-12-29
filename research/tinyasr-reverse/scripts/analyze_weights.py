#!/usr/bin/env python3
"""Analyze Russian token rows in decoder embeddings and joiner output weights."""
import argparse,csv,json,math,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from tzf import Tzf,read_safetensors_f32

def norm(x):return float(np.linalg.norm(x))
def cos(a,b):
 na,nb=np.linalg.norm(a),np.linalg.norm(b)
 return float(np.dot(a,b)/(na*nb)) if na and nb else 0.0
def relerr(q,f):
 return float(np.linalg.norm(q-f)/max(np.linalg.norm(f),1e-12))
def top(items,n=20,reverse=True):return sorted(items,key=lambda x:x['value'],reverse=reverse)[:n]

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--model',default='/tmp/tinyasr-models/en-ru-uk.tzf')
 p.add_argument('--float32',default='/tmp/en-ru-uk-hf/model.safetensors')
 p.add_argument('--pieces-csv',default='data/tokenizer-analysis/pieces-classified.csv')
 p.add_argument('--outdir',default='data/weight-analysis')
 a=p.parse_args()
 root=Path(__file__).resolve().parents[1]
 outdir=Path(a.outdir) if Path(a.outdir).is_absolute() else root/a.outdir
 outdir.mkdir(parents=True,exist_ok=True)
 m=Tzf(a.model)
 W=m.tensor('joiner.output_linear.weight');b=m.tensor('joiner.output_linear.bias')
 E=m.tensor('decoder.embedding.weight');L=m.tensor('lang_embed.weight')
 durW=m.tensor('joiner.duration_linear.weight');durB=m.tensor('joiner.duration_linear.bias')
 meta=[]
 pcs={}
 pcsv=Path(a.pieces_csv) if Path(a.pieces_csv).is_absolute() else root/a.pieces_csv
 if pcsv.exists():
  for r in csv.DictReader(open(pcsv,encoding='utf8')):pcs[int(r['id'])]=r
 for i,piece in enumerate(m.pieces):
  wr,er=W[i],E[i]
  r=dict(id=i,piece=piece,bias=float(b[i]),output_norm=norm(wr),embedding_norm=norm(er),
         output_mean_abs=float(np.mean(np.abs(wr))),embedding_mean_abs=float(np.mean(np.abs(er))),
         out_emb_cosine=cos(wr,er),zero_output_fraction=float(np.mean(wr==0)),zero_embedding_fraction=float(np.mean(er==0)))
  if i in pcs:
   for k in ['block','local_id','cls','word_start','uppercase','digit','cyrillic','latin','chars']:
    r[k]=pcs[i].get(k)
  meta.append(r)
 with open(outdir/'token-weight-rows.csv','w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(meta[0]));w.writeheader();w.writerows(meta)
 shared=m.cfg['shared'];size=m.cfg['lang_size'];r0,r1=shared+size,shared+2*size
 ru=[x for x in meta if r0<=x['id']<r1 and not x['piece'].startswith('<dup:')]
 dup=[x for x in meta if r0<=x['id']<r1 and x['piece'].startswith('<dup:')]
 en=[x for x in meta if shared<=x['id']<shared+size and not x['piece'].startswith('<dup:')]
 uk=[x for x in meta if shared+2*size<=x['id']<shared+3*size and not x['piece'].startswith('<dup:')]
 def agg(rows,key):return dict(mean=float(np.mean([x[key] for x in rows])),p10=float(np.percentile([x[key] for x in rows],10)),p50=float(np.percentile([x[key] for x in rows],50)),p90=float(np.percentile([x[key] for x in rows],90)))
 summary={
  'blocks':{name:{'count':len(rows),'bias':agg(rows,'bias'),'output_norm':agg(rows,'output_norm'),'embedding_norm':agg(rows,'embedding_norm'),'out_emb_cosine':agg(rows,'out_emb_cosine')} for name,rows in [('ru',ru),('en',en),('uk',uk)]},
  'ru_duplicates':{'count':len(dup),'bias':agg(dup,'bias'),'output_norm':agg(dup,'output_norm'),'embedding_norm':agg(dup,'embedding_norm')},
  'lstm_gate':float(m.tensor('decoder.lstm_gate_m.g')[0] if m.tensor('decoder.lstm_gate_m.g').shape else m.tensor('decoder.lstm_gate_m.g')),
  'duration_bias':durB.tolist(),
  'duration_weight_norms':[norm(x) for x in durW],
  'duration_row_mean_abs':[float(np.mean(np.abs(x))) for x in durW],
 }
 # language vectors: runtime stores 16 rows although n_langs=3.
 lv=[]
 for i,x in enumerate(L):lv.append(dict(row=i,norm=norm(x),mean=float(np.mean(x)),std=float(np.std(x)),min=float(np.min(x)),max=float(np.max(x))))
 cosines=[]
 for i in range(len(L)):
  for j in range(i+1,len(L)):
   if i<3 or j<3 or i<6:cosines.append(dict(i=i,j=j,cosine=cos(L[i],L[j])))
 summary['lang_rows']=lv;summary['lang_cosines_selected']=cosines
 # nearest neighbors for representative tokens in embedding and output space.
 reps=[]
 for piece in ['▁ты','▁что','▁как','▁При','▁T','▁Ch','▁пять','▁тыся','ч','▁ру']:
  try:reps.append(m.pieces.index(piece))
  except ValueError:pass
 neigh={}
 for idx in reps:
  piece=m.pieces[idx]
  def nearest(mat):
   v=mat[idx];cs=np.dot(mat,v)/(np.linalg.norm(mat,axis=1)*np.linalg.norm(v)+1e-12)
   ids=np.argsort(-cs)[:12]
   return [dict(id=int(j),piece=m.pieces[int(j)],cosine=float(cs[int(j)])) for j in ids]
  neigh[piece]=dict(id=idx,embedding=nearest(E),output=nearest(W))
 summary['nearest_neighbors']=neigh
 # uppercase/lowercase or word-start pairs that both exist.
 pos={p:i for i,p in enumerate(m.pieces)}
 pairs=[]
 for i,piece in enumerate(m.pieces):
  if not (r0<=i<r1) or not piece.startswith('▁') or len(piece)<3:continue
  low=piece.lower()
  # compare capitalized first token with lowercase same piece, exact casing only
  cap='▁'+piece[1:].capitalize()
  if piece==cap and low in pos and low!=piece:
   j=pos[low]
   pairs.append(dict(upper=piece,lower=low,upper_id=i,lower_id=j,embedding_cosine=cos(E[i],E[j]),output_cosine=cos(W[i],W[j]),bias_diff=float(b[i]-b[j])))
 summary['case_pairs_count']=len(pairs)
 summary['case_pairs_mean']=dict(embedding_cosine=float(np.mean([x['embedding_cosine'] for x in pairs])) if pairs else 0,output_cosine=float(np.mean([x['output_cosine'] for x in pairs])) if pairs else 0,bias_diff=float(np.mean([x['bias_diff'] for x in pairs])) if pairs else 0)
 # quantization error against original checkpoint where shapes match.
 quant={}
 fp=Path(a.float32)
 if fp.exists():
  f32,_=read_safetensors_f32(str(fp))
  for name in ['joiner.output_linear.weight','decoder.embedding.weight','decoder.conv.weight','decoder.lstm.weight_ih_l0','decoder.lstm.weight_hh_l0','decoder.lstm_proj.weight','lang_embed.weight','joiner.encoder_proj.weight','joiner.decoder_proj.weight','joiner.duration_linear.weight']:
   if name in f32 and name in m.tensors and tuple(m.tensors[name].dims)==tuple(f32[name].shape):
    q=m.tensor(name);f=f32[name]
    quant[name]=dict(shape=list(f.shape),kind=m.tensors[name].as_dict()['kind'],group=m.tensors[name].group,relative_l2=relerr(q,f),max_abs_error=float(np.max(np.abs(q-f))),mean_abs_error=float(np.mean(np.abs(q-f))),weight_mean_abs=float(np.mean(np.abs(f))))
  extra=sorted(set(f32)-set(m.tensors));missing=sorted(set(m.tensors)-set(f32))
  summary['checkpoint_extra_tensors']=extra;summary['runtime_extra_tensors']=missing
 summary['quantization_error']=quant
 # top/bottom biases and norms.
 ruvals=[dict(id=x['id'],piece=x['piece'],value=x['bias']) for x in ru]
 summary['ru_bias_top']=top(ruvals,30,True);summary['ru_bias_bottom']=top(ruvals,30,False)
 summary['ru_output_norm_top']=top([dict(id=x['id'],piece=x['piece'],value=x['output_norm']) for x in ru],30,True)
 summary['ru_output_norm_bottom']=top([dict(id=x['id'],piece=x['piece'],value=x['output_norm']) for x in ru],30,False)
 def clean(x):
  if isinstance(x,np.generic):return x.item()
  if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
  if isinstance(x,list):return [clean(v) for v in x]
  return x
 (outdir/'weight-report.json').write_text(json.dumps(clean(summary),ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps(clean({k:summary[k] for k in ['blocks','ru_duplicates','lstm_gate','duration_bias','duration_weight_norms','quantization_error']}),ensure_ascii=False,indent=2)[:12000])
 print('\nwrote',outdir)
if __name__=='__main__':main()
