#!/usr/bin/env python3
"""Generate deterministic synthetic silence/noise negative-control manifests.

The generated rows contain no speech, no music and no human recordings. They are
local benchmark fixtures only; the manifest records per-file SHA256 hashes.
"""
import argparse,hashlib,json,subprocess
from pathlib import Path

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(cmd): subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--out',default='/tmp/tiny-nonspeech-100'); ap.add_argument('--count',type=int,default=100); a=ap.parse_args()
 root=Path(a.out); audio=root/'audio'; audio.mkdir(parents=True,exist_ok=True)
 rows=[]
 colors=['white','pink','brown']
 for i in range(a.count):
  kind='silence' if i%4==0 else colors[(i//4)%len(colors)]
  dur=0.5+(i%6)*0.5
  amp=0.0 if kind=='silence' else 0.015+(i%5)*0.025
  path=audio/f'control-{i:03d}-{kind}.wav'
  if kind=='silence': src='anullsrc=r=16000:cl=mono'
  else: src=f'anoisesrc=color={kind}:amplitude={amp:.3f}:seed={1000+i}'
  run(['ffmpeg','-y','-v','error','-f','lavfi','-i',src,'-t',f'{dur:.3f}','-ar','16000','-ac','1',str(path)])
  rows.append({'id':path.stem,'lang':'ru','bucket':'non-speech control','variant':kind,'path':str(path),'ref':'','duration':dur,'split':'dev','synthetic':True,'speech':False,'sha256':sha(path),'noise_amplitude':amp,'generator':'ffmpeg lavfi anullsrc/anoisesrc deterministic seed'})
 (root/'manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
 manifest_sha=sha(root/'manifest.jsonl')
 summary={'rows':len(rows),'manifest_sha256':manifest_sha,'speech':False,'human_audio':False,'music':False,'generator':'scripts/generate_nonspeech_controls.py','note':'synthetic digital silence/noise negative controls only'}
 (root/'provenance.json').write_text(json.dumps(summary,indent=2)+'\n')
 print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
