#!/usr/bin/env python3
"""Dump complete .tzf metadata: manifest JSON, tensor CSV, tokenizer pieces CSV."""
import argparse,csv,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from tzf import Tzf

def main():
 p=argparse.ArgumentParser()
 p.add_argument('model')
 p.add_argument('outdir')
 a=p.parse_args()
 out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
 m=Tzf(a.model)
 man=m.manifest()
 (out/'manifest.json').write_text(json.dumps(man,ensure_ascii=False,indent=2))
 with open(out/'tensors.csv','w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(next(iter(man['tensors'].values())).keys()))
  w.writeheader()
  for name in m.tensor_order:w.writerow(man['tensors'][name])
 with open(out/'pieces.csv','w',newline='',encoding='utf8') as f:
  w=csv.writer(f);w.writerow(['id','piece','block','local_id'])
  shared=m.cfg['shared'];size=m.cfg['lang_size']
  langs=[m.text.get(f'lang.{i}',str(i)) for i in range(m.cfg['n_langs'])]
  for i,pce in enumerate(m.pieces):
   if i<shared:block='shared';local=i
   else:
    k=(i-shared)//size;local=(i-shared)%size
    block=langs[k] if k<len(langs) else f'lang{k}'
   w.writerow([i,pce,block,local])
 print(json.dumps({k:man[k] for k in ['magic','file_size','end_offset','trailing_bytes','tensor_count','piece_count']},indent=2))
 print('wrote',out)
if __name__=='__main__':main()
