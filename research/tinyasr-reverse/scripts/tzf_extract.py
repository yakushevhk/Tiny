#!/usr/bin/env python3
"""Extract/dequantize tensors from .tzf into .npz.

Examples:
  tzf_extract.py model.tzf out.npz --names joiner.output_linear.weight decoder.embedding.weight
  tzf_extract.py model.tzf all.npz --all   # large: roughly float32 size
"""
import argparse,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from tzf import Tzf

def main():
 p=argparse.ArgumentParser()
 p.add_argument('model');p.add_argument('out')
 p.add_argument('--names',nargs='*',default=[])
 p.add_argument('--all',action='store_true')
 p.add_argument('--list',action='store_true')
 a=p.parse_args()
 m=Tzf(a.model)
 if a.list:
  for x in m.tensor_order:print(x)
  return
 names=m.tensor_order if a.all else a.names
 if not names:raise SystemExit('pass --all or --names')
 out={}
 for name in names:
  print('decode',name,m.tensors[name].dims,m.tensors[name].as_dict()['kind'])
  out[name]=m.tensor(name)
 np.savez_compressed(a.out,**out)
 print('wrote',a.out,len(out),'tensors')
if __name__=='__main__':main()
