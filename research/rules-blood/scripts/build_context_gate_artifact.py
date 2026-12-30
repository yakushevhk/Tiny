#!/usr/bin/env python3
"""Build the validation-selected explicit boundary/context rejection artifact.

The gate is deliberately symbolic and inspectable: absolute speech-template DTW
confidence, duration-shape evidence, and leading-silence context. Teacher-guided
composite templates still participate in label selection; they are not a runtime
fallback and no model/teacher files are required by the produced artifact.
"""
import argparse,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'research/rules-blood'

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base',default=str(OUT/'artifacts/rules-msw-distinct50-train80-hybrid.json'))
    ap.add_argument('--out',default=str(OUT/'artifacts/rules-msw-distinct50-train80-context-hybrid.json'))
    a=ap.parse_args()
    base_path=Path(a.base);x=json.load(open(base_path))
    # Disable row-z hybrid rejection as the primary gate: z-scoring is useful for
    # label ranking but destroys absolute OOV evidence. Keep it very permissive;
    # acceptance is instead controlled by explicit absolute speech/context rules.
    x['reject']['max_distance']=1e100
    x['reject']['min_margin']=0.0
    x['min_duration_ratio']=0.6
    x['max_duration_ratio']=1.7
    x['duration_compensation_min_ratio']=0.9
    x['duration_compensation_margin']=0.3
    x['duration_compensation_distance']=3.0
    x['partial_speech_only']=False
    x['partial_max_distance']=3.664392950465579
    x['partial_min_margin']=0.06
    x['speech_gate_max_distance']=1e100
    x['speech_gate_min_margin']=0.0
    x['context_pre_silence_ms']=240
    x['context_short_speech_max_distance']=3.4
    x['context_long_speech_max_distance']=4.0
    x['context_min_speech_margin']=0.06
    x['context_gate']={
        'selection':'validation-only scan on MSW distinct50 train80 plus FLEURS continuous validation diagnostics; locked MSW heldout was not used to choose these constants',
        'rule':'observed duration ratio must be 0.6..1.7; if ratio<0.9 require raw DTW margin>=0.3 or distance<=3.0; leading silence <240ms requires raw DTW distance<=3.4, otherwise <=4.0; raw margin>=0.06',
        'continuous_oov_boundary':'this reduces but does not solve coarticulated continuous-speech hallucinations; see results JSON before interpreting as an OOV solution'
    }
    x['mode']='dtw-hybrid-context-gated'
    dst=Path(a.out);dst.write_text(json.dumps(x,ensure_ascii=False,separators=(',',':')))
    print(json.dumps({'out':str(dst),'sha256':hashlib.sha256(dst.read_bytes()).hexdigest(),'bytes':dst.stat().st_size,'base_sha256':hashlib.sha256(base_path.read_bytes()).hexdigest()}))
if __name__=='__main__':main()
