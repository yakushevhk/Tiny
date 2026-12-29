#!/usr/bin/env python3
"""Download pinned Piper TTS voices used only for local synthetic benchmarks.

See benchmark/README.md for exact license metadata and provenance caveats.
"""
import argparse, hashlib, urllib.request
from pathlib import Path

VOICES = {
  "ru_RU-dmitri-medium.onnx": ("https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium.onnx","9ed9941bac7373f2ec1be36627e0e71a349a59ca5522d4363fd50701db05193a"),
  "ru_RU-dmitri-medium.onnx.json": ("https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium.onnx.json","c3741c9c1558fc38e902fd80d39155c32a7d019d7d17e3a43eac66b7bd3fbe09"),
  "en_US-libritts_r-medium.onnx": ("https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx","10bb85e071d616fcf4071f369f1799d0491492ab3c5d552ec19fb548fac13195"),
  "en_US-libritts_r-medium.onnx.json": ("https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx.json","b471dc60d2d8335e819c393d196d6fbf792817f40051257b269878505bc9afb3"),
  "uk_UA-lada-medium.onnx": ("https://huggingface.co/rhasspy/piper-voices/resolve/main/uk/uk_UA/lada/medium/uk_UA-lada-medium.onnx","12a880820fa1088643a46c8d483624ca7df7bdca945c3496f5f9fa4386c75317"),
  "uk_UA-lada-medium.onnx.json": ("https://huggingface.co/rhasspy/piper-voices/resolve/main/uk/uk_UA/lada/medium/uk_UA-lada-medium.onnx.json","75fd595669f0777880f9a0d9d6548151ffe827e799fb67a069ce50af90a1993a"),
}

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--out",default="benchmark/tts-voices"); a=ap.parse_args()
 out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
 for name,(url,want) in VOICES.items():
  p=out/name
  if not p.exists() or sha(p)!=want:
   q=p.with_suffix(p.suffix+".tmp")
   print("download",name)
   urllib.request.urlretrieve(url,q)
   if sha(q)!=want: q.unlink(); raise SystemExit(f"sha256 mismatch for {name}")
   q.replace(p)
 print("all Piper voice artifacts verified")
if __name__=="__main__": main()
