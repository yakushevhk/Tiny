#!/usr/bin/env python3
"""Convert teacher-guided subword composite prototypes to the tiny-rules-v1 Pure Blood runtime schema."""
import argparse,hashlib,json
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('src');ap.add_argument('dst');ap.add_argument('--max-distance',type=float,default=1e9);ap.add_argument('--min-margin',type=float,default=0.0);ap.add_argument('--weights',default='');ap.add_argument('--preweighted',action='store_true')
    a=ap.parse_args();x=json.load(open(a.src))
    weights=[float(x) for x in a.weights.split(',') if x] if a.weights else []
    labels=[];seen={}
    templates=[]
    prepared=[]
    for z in x['lexicon']:
        lab=z['label']
        if lab not in seen:
            seen[lab]=len(labels);labels.append({'id':lab,'text':z['text'],'phonemes':[]})
        frames=z['frames']
        if weights and not a.preweighted:
            frames=[[float(v)*weights[min(i,len(weights)-1)] for i,v in enumerate(row[:len(weights)])] for row in frames]
        elif weights:
            frames=[list(map(float,row[:len(weights)])) for row in frames]
        prepared.append({'label':lab,'source':'teacher-guided-subword-composite','sources':['instrumented-tinyasr-forced-activation-alignment','msc-ru-train'],'frames':frames,'variant':int(z.get('variant',0))})
    # Round-robin variant ranks across labels. Recognition is mathematically
    # unchanged (all templates are still scored unless exactly pruned), but the
    # runtime sees every label early and its exact second-best cutoff becomes
    # useful instead of staying disabled through label-major artifact order.
    bylab={}
    for z in prepared:bylab.setdefault(z['label'],[]).append(z)
    for z in bylab.values():z.sort(key=lambda q:q['variant'])
    order=[]
    for rank in range(max(len(z) for z in bylab.values())):
        for lab in sorted(bylab):
            if rank<len(bylab[lab]):
                q=dict(bylab[lab][rank]);q.pop('variant',None);order.append(q)
    templates=order
    out={'format':'tiny-rules-v1','mode':'dtw','license':x['license'],'attribution':'Teacher-guided explicit subword DTW prototypes. Teacher Telegram TinyASR used offline only for activation/alignment supervision; acoustic data MSC Russian CC-BY-4.0. Runtime does not contain or invoke teacher/model/ML runtime.','frontend':'mfcc13+selective-lifter+normalized-energy-zcr+edge-preserve-uv-25ms-10ms-explicit-fft','feature_weights':weights,'frontend_trim_rel':0.02,'frontend_trim_pad_frames':6,'frontend_average_frames':1,'frontend_delta':False,'frontend_energy_zcr':True,'dtw_band':8,'teacher_extraction':{k:x[k] for k in ['format','teacher','method','delta_mode','feature_offset_frames','runtime_rule_kind'] if k in x},'labels':labels,'templates':templates,'reject':{'max_distance':a.max_distance,'min_margin':a.min_margin},'source_artifact_sha256':hashlib.sha256(Path(a.src).read_bytes()).hexdigest()}
    Path(a.dst).write_text(json.dumps(out,ensure_ascii=False,separators=(',',':')))
    print(json.dumps({'dst':a.dst,'labels':len(labels),'templates':len(templates),'sha256':hashlib.sha256(Path(a.dst).read_bytes()).hexdigest(),'bytes':Path(a.dst).stat().st_size}))
if __name__=='__main__':main()
