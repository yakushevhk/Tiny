#!/usr/bin/env python3
"""Copy final raw voice-agent evidence from a local run directory into the repo tree."""
import argparse,shutil
from pathlib import Path

def copytree(src,dst):
 if not src.exists(): return False
 if dst.exists(): shutil.rmtree(dst)
 shutil.copytree(src,dst); return True
def copyfile(src,dst):
 if not src.exists(): return False
 dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dst); return True
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('root'); ap.add_argument('--out',default='research/voice-agent/results'); a=ap.parse_args()
 root=Path(a.root); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
 copied=[]
 trees={
  'final-live-baseline':'final-live-baseline','final-live-candidate':'final-live-candidate',
  'negative-candidate':'nonspeech-live','nonspeech-live':'nonspeech-live',
  'nonspeech-file-plain':'nonspeech-file-plain','nonspeech-file-dict':'nonspeech-file-dict',
  'file-dev':'file-dev','e2e-agent':'e2e-agent','wordtimed':'wordtimed','fleurs-fast-live':'fleurs-fast-live','fleurs-fast-file':'fleurs-fast-file',
 }
 for srcname,dstname in trees.items():
  if copytree(root/srcname,out/dstname): copied.append(dstname)
 files=['final-live-baseline-resources.json','final-live-candidate-resources.json','final-live-paired.json','final-live-quality-paired.json','final-live-baseline-quality.json','final-live-candidate-quality.json','final-voice-verdict.json','final-voice-gates-print.json','baseline-revision-derived.json','candidate-revision-derived.json','bridge-stress-final.json','startup-idle-final.json','soak30-final.json','soak30-final.log','vosk-streaming-reference.jsonl','vosk-streaming-reference.jsonl.summary.json','wordtimed-latency.json','e2e-summary.json']
 for name in files:
  if copyfile(root/name,out/name): copied.append(name)
 for extra in ['/tmp/tiny-chunk-sweep/chunk-sweep-summary.json','/tmp/tiny-warmup-screen/warmup-screen-summary.json','/tmp/tiny-stable-display-screen/stable-display-summary.json']:
  p=Path(extra)
  if copyfile(p,out/p.name): copied.append(p.name)
 print('\n'.join(copied))
if __name__=='__main__': main()
