#!/usr/bin/env python3
"""Synthetic long-form smoke eval: concatenate cached FLEURS clips and compare two transcribe binaries."""
import argparse,json,wave,subprocess,tempfile,re
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).parent))
from fleurs_eval import align_wer

def readwav(p):
 with wave.open(str(p),'rb') as w:return np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').copy()
def writewav(p,x):
 with wave.open(str(p),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(x.astype('<i2').tobytes())
def transcribe(bin,wav,model):
 p=subprocess.run([bin,str(wav),'ru','4',model],capture_output=True,text=True,timeout=120)
 return ' '.join(p.stdout.splitlines()[1:]).strip()

def main():
 p=argparse.ArgumentParser();p.add_argument('--items',required=True);p.add_argument('--baseline',required=True);p.add_argument('--patched',required=True);p.add_argument('--model',default='/tmp/tinyasr-models/en-ru-uk.tzf');p.add_argument('--pairs',type=int,default=10);p.add_argument('--pause-ms',type=int,default=300);p.add_argument('--out')
 a=p.parse_args();items=json.load(open(a.items))[:a.pairs*2];outdir=Path(a.out or tempfile.mkdtemp());outdir.mkdir(parents=True,exist_ok=True)
 rows=[]
 for k in range(0,len(items),2):
  x1,x2=readwav(items[k]['wav']),readwav(items[k+1]['wav']);gap=np.zeros(int(16*a.pause_ms),dtype=np.int16)
  x=np.concatenate([x1,gap,x2]);wav=outdir/f'concat{k//2:02d}.wav';writewav(wav,x)
  ref=items[k]['transcript']+' '+items[k+1]['transcript'];row={'id':wav.stem,'ref':ref}
  for name,bin in [('baseline',a.baseline),('patched',a.patched)]:
   hyp=transcribe(bin,wav,a.model);row[name]=hyp;row[name+'_wer']=align_wer(ref,hyp)
  rows.append(row)
 agg={}
 for name in ['baseline','patched']:
  e=sum(r[name+'_wer']['errors'] for r in rows);n=sum(r[name+'_wer']['ref_words'] for r in rows);agg[name]=dict(errors=e,ref_words=n,wer=e/n)
 res=dict(rows=rows,total=agg);print(json.dumps(agg,ensure_ascii=False,indent=2))
 (outdir/'concat-results.json').write_text(json.dumps(res,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
