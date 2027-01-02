#!/usr/bin/env python3
"""Summarize tensor inventory, shapes, module sizes and quantization of a .tzf model."""
import argparse,csv,json,re,sys,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from tzf import Tzf

def groupname(name):
 if name.startswith('encoder.encoders.'):
  parts=name.split('.')
  return '.'.join(parts[:3])
 if name.startswith('decoder.'):return 'decoder'
 if name.startswith('joiner.'):return 'joiner'
 if name.startswith('eou_head.'):return 'eou_head'
 if name.startswith('encoder_embed.'):return 'encoder_embed'
 return name

def pattern(name):
 x=re.sub(r'encoder\.encoders\.\d+','encoder.encoders.N',name)
 x=re.sub(r'\.layers\.\d+','.layers.L',x)
 return x

def main():
 p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('outdir')
 a=p.parse_args();out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
 m=Tzf(a.model)
 rows=[]
 for name in m.tensor_order:
  z=m.tensors[name];d=z.as_dict()
  d['group_name']=groupname(name);d['pattern']=pattern(name)
  rows.append(d)
 def agg(rows):
  return dict(tensors=len(rows),values=sum(x['values'] for x in rows),stored_bytes=sum(x['stored_bytes'] for x in rows),
              int4_values=sum(x['values'] for x in rows if x['kind']=='int4'),int8_values=sum(x['values'] for x in rows if x['kind']=='int8'),f32_values=sum(x['values'] for x in rows if x['kind']=='f32'))
 bygroup=collections.defaultdict(list);bypat=collections.defaultdict(list)
 for r in rows:bygroup[r['group_name']].append(r);bypat[r['pattern']].append(r)
 groups={k:agg(v) for k,v in sorted(bygroup.items(),key=lambda kv:-sum(x['values'] for x in kv[1]))}
 pats={k:dict(**agg(v),dims=[x['dims'] for x in v[:3]],count=len(v)) for k,v in sorted(bypat.items(),key=lambda kv:-sum(x['values'] for x in kv[1]))}
 summary=dict(total=agg(rows),by_group=groups,by_pattern=pats,
              largest=sorted(rows,key=lambda x:x['values'],reverse=True)[:40],
              quant_counts=collections.Counter((x['kind'],x['group'],x['scale_type']) for x in rows),
              cfg=m.cfg,text=m.text)
 def clean(x):
  if isinstance(x,collections.Counter):return {'/'.join(map(str,k)):v for k,v in x.items()}
  if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
  if isinstance(x,list):return [clean(v) for v in x]
  return x
 (out/'architecture-summary.json').write_text(json.dumps(clean(summary),ensure_ascii=False,indent=2))
 with open(out/'module-groups.csv','w',newline='',encoding='utf8') as f:
  w=csv.writer(f);w.writerow(['group','tensors','values','stored_bytes','int4_values','int8_values','f32_values'])
  for k,v in groups.items():w.writerow([k,v['tensors'],v['values'],v['stored_bytes'],v['int4_values'],v['int8_values'],v['f32_values']])
 print(json.dumps(clean({'total':summary['total'],'by_group':groups,'quant_counts':summary['quant_counts']}),indent=2))
 print('wrote',out)
if __name__=='__main__':main()
