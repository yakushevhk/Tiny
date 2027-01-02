#!/usr/bin/env python3
"""Build the voice-agent latency manifest from the synthetic robustness corpus."""
import argparse,hashlib,json
from pathlib import Path
CORE={'clean16k','fast115','fast135','fast160','quiet24','quiet48','noise15','noise25','rate8k','rate24k','rate441stereo'}
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('manifest'); ap.add_argument('--out',required=True); a=ap.parse_args()
 rows=[json.loads(x) for x in open(a.manifest,encoding='utf8')]
 rows=[r for r in rows if r.get('variant') in CORE and r.get('bucket')!='non-speech control']
 out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
 text=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
 out.write_text(text)
 prov={'source_manifest':a.manifest,'rows':len(rows),'variants':sorted(CORE),'sha256':hashlib.sha256(text.encode()).hexdigest(),'speech':'100% synthetic Piper TTS; digital tempo/noise/quiet/sample-rate perturbations; sample-rate rows are decoded to 16 kHz before injection and do not exercise capture resampling; no human whisper or human fast-speech claim'}
 (out.parent/'latency-manifest-provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
 print(json.dumps(prov,indent=2))
if __name__=='__main__': main()
