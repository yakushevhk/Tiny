#!/usr/bin/env python3
"""Measure quantization error of runtime .tzf tensors against the float32 checkpoint."""
import argparse,json,sys,collections
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from tzf import Tzf,read_safetensors_f32

def groupname(name):
 if name.startswith('encoder.encoders.'):return '.'.join(name.split('.')[:3])
 if name.startswith('decoder.'):return 'decoder'
 if name.startswith('joiner.'):return 'joiner'
 if name.startswith('eou_head.'):return 'eou_head'
 if name.startswith('encoder_embed.'):return 'encoder_embed'
 return name

def relerr(q,f):return float(np.linalg.norm(q-f)/max(np.linalg.norm(f),1e-12))
def main():
 p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('float32');p.add_argument('out')
 p.add_argument('--all',action='store_true',help='all matching tensors instead of a representative subset')
 a=p.parse_args()
 m=Tzf(a.model);f32,_=read_safetensors_f32(a.float32)
 rows=[]
 names=[]
 for name in m.tensor_order:
  if name not in f32 or tuple(f32[name].shape)!=tuple(m.tensors[name].dims):continue
  if not m.tensors[name].integer:continue
  if a.all or any(x in name for x in ['feed_forward1.in_proj','feed_forward2.in_proj','feed_forward3.in_proj','nonlin_attention.in_proj','conv_module1.in_proj','self_attn_weights.in_proj','output_linear.weight','embedding.weight','lstm.weight','lstm_proj','encoder_proj','decoder_proj','duration_linear','encoder_embed.out.weight','lang_embed.weight']):
   names.append(name)
 for z,name in enumerate(names):
  q=m.tensor(name);f=f32[name]
  re=relerr(q,f)
  rows.append(dict(name=name,group=groupname(name),kind=m.tensors[name].as_dict()['kind'],quant_group=m.tensors[name].group,dims=m.tensors[name].dims,values=int(f.size),relative_l2=re,max_abs_error=float(np.max(np.abs(q-f))),mean_abs_error=float(np.mean(np.abs(q-f))),weight_mean_abs=float(np.mean(np.abs(f)))))
  if z%25==0:print('done',z+1,'/',len(names))
 agg=collections.defaultdict(list)
 for r in rows:agg[(r['group'],r['kind'],r['quant_group'])].append(r)
 summary=[]
 for k,rr in sorted(agg.items(),key=lambda kv:-sum(x['values'] for x in kv[1])):
  vals=np.concatenate([np.array([x['relative_l2']]) for x in rr])
  # weight mean by tensor values, more meaningful than unweighted tensor average
  num=sum(x['relative_l2']*x['values'] for x in rr);den=sum(x['values'] for x in rr)
  summary.append(dict(group=k[0],kind=k[1],quant_group=k[2],tensors=len(rr),values=sum(x['values'] for x in rr),weighted_relative_l2=num/den,min_relative_l2=float(vals.min()),max_relative_l2=float(vals.max())))
 out=dict(rows=rows,summary=summary)
 Path(a.out).parent.mkdir(parents=True,exist_ok=True)
 Path(a.out).write_text(json.dumps(out,indent=2))
 print(json.dumps(summary,indent=2))
 print('wrote',a.out)
if __name__=='__main__':main()
