#!/usr/bin/env python3
"""Re-quantize a tinyasr Zipformer .tzf from its float32 safetensors checkpoint.

Uses the original .tzf as the layout skeleton. Runtime-only tensors absent from the checkpoint
(eou_head.*) are copied bit-for-bit. Training-only checkpoint tensors (simple_*_proj) are omitted.

Example:
  tzf_repack.py --input en-ru-uk.tzf --float32 model.safetensors \
    --output en-ru-uk-g32.tzf --scheme all=4g32,join=8,dec=8,embed=8
"""
import argparse,re,struct,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from tzf import Tzf,read_safetensors_f32,quantize,pack_u16s,pad4

PARTS=[('ff',r'feed_forward'),('conv',r'conv_module'),('nla',r'nonlin_attention'),('attn',r'self_attn'),('embed',r'^encoder_embed'),('dec',r'^decoder'),('join',r'^joiner'),('lang',r'^lang_embed'),('eou',r'^eou_head')]
def part(name):
 for p,rx in PARTS:
  if re.search(rx,name):return p
 return 'rest'
def parse_scheme(s):
 out={}
 for item in s.split(','):
  k,v=item.split('=');m=re.fullmatch(r'(\d+)(?:g(\d+))?',v)
  if not m:raise ValueError('bad scheme item '+item)
  out[k]=(int(m.group(1)),int(m.group(2) or 0))
 return out

def write_header(out,cfg,text):
 out.extend(struct.pack('<I',len(cfg)))
 for k,v in cfg.items():out.extend(pack_u16s(k)+struct.pack('<i',int(v)))
 out.extend(struct.pack('<I',len(text)))
 for k,v in text.items():out.extend(pack_u16s(k)+pack_u16s(v))

def write_float_tensor(out,name,x):
 x=x.astype(np.float32, copy=False) if x.ndim == 0 else np.ascontiguousarray(x.astype(np.float32))
 out.extend(pack_u16s(name));out.extend(struct.pack('<BB',0,x.ndim));out.extend(struct.pack(f'<{x.ndim}I',*x.shape))
 pad4(out);out.extend(x.astype('<f4').tobytes())

def write_quant_tensor(out,name,x,bits,group):
 x=x.astype(np.float32, copy=False) if x.ndim == 0 else np.ascontiguousarray(x.astype(np.float32))
 row=int(np.prod(x.shape[1:],dtype=np.int64)) if x.ndim>1 else 1
 eff_group=group if group else row
 codes,scales,st=quantize(x,bits,group)
 out.extend(pack_u16s(name));out.extend(struct.pack('<BB',1,x.ndim));out.extend(struct.pack(f'<{x.ndim}I',*x.shape))
 out.extend(struct.pack('<BIB',bits,eff_group,st));pad4(out)
 cb=codes.ravel()
 if bits==4:
  u=(cb.astype(np.int16)+8).astype(np.uint8)
  if len(u)%2:u=np.append(u,0)
  out.extend((u[0::2]|(u[1::2]<<4)).astype(np.uint8).tobytes())
 elif bits==8:
  out.extend(cb.astype(np.int8).tobytes())
 else:raise ValueError('bits must be 4 or 8')
 pad4(out);out.extend(scales.astype('<f2' if st else '<f4').tobytes())

def tensor_record_bounds(m,name):
 # Re-parse enough to derive record boundaries from payload metadata and the next record's offsets is brittle;
 # instead use the fact that missing runtime-only tensors are the final records in en-ru-uk. Fallback: dequantize+requantize.
 raise NotImplementedError

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--input',required=True);p.add_argument('--float32',required=True);p.add_argument('--output',required=True)
 p.add_argument('--scheme',default='all=4g64,join=8,dec=8,embed=8')
 a=p.parse_args()
 m=Tzf(a.input);f32,_=read_safetensors_f32(a.float32);sch=parse_scheme(a.scheme)
 out=bytearray(m.magic.encode('ascii'))
 write_header(out,m.cfg,m.text)
 # Tensor count remains the original count; runtime-only missing tensors are requantized from their runtime values.
 out.extend(struct.pack('<I',len(m.tensor_order)))
 copied=[];requant=[];runtime=[]
 for name in m.tensor_order:
  info=m.tensors[name]
  src=f32.get(name)
  missing = src is None or tuple(src.shape)!=tuple(info.dims)
  if missing:
   # Runtime-only tensors (eou_head.*) are copied as the exact original record: header + quantized payload.
   out.extend(m.data[info.record_off:info.record_end])
   runtime.append(name)
   continue
  origin='checkpoint'
  # exporter quantizes every 2-D+ tensor except *.pos; scalar/vector stay f32.
  if src.ndim<2 or name.endswith('.pos'):
   write_float_tensor(out,name,src)
  else:
   bits,group=sch.get(part(name),sch.get('rest',sch.get('all',(8,0))))
   write_quant_tensor(out,name,src,bits,group)
   requant.append((name,bits,group,origin))
 out.extend(struct.pack('<I',len(m.pieces)))
 for piece in m.pieces:out.extend(pack_u16s(piece))
 Path(a.output).write_bytes(out)
 print('wrote',a.output,len(out),'bytes')
 print('requantized',len(requant),'runtime-preserved tensors',len(runtime),runtime[:20])
 print('scheme',a.scheme)
if __name__=='__main__':main()
