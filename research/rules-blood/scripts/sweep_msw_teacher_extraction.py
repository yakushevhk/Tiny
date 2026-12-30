#!/usr/bin/env python3
"""Validation-only sweep of teacher-guided symbolic extraction methods on MSW Russian.

No heldout rows are evaluated here. Teacher TinyASR forced-alignment traces are offline
supervision only; output rules are explicit acoustic templates/lexicons.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).parent))
import build_teacher_rules as B
OUT=ROOT/'research/rules-blood'

def one(rows,traces,pron,cfg):
    units,lex,used,missing=B.extract_segments([x for x in rows if x['split']=='train'],traces,offset=cfg.get('offset',-14),method=cfg['method'],delta_mode=cfg.get('delta_mode','segment'),unit_context=cfg.get('unit_context','none'),normalize_mode='uv',feature_mode=cfg.get('feature_mode','cep-lifter'),agreement_filter=False,agreement_weight=1,unit_space=cfg.get('unit_space','pieces'),pron=pron)
    protos=B.build_prototypes(units,cfg.get('clusters',1))
    templates,missing_units=B.compose_lexicon(lex,protos,cfg.get('combinations',1),cfg.get('unit_context','none'))
    ev=B.evaluate(rows,templates,'validation','uv',cfg.get('feature_mode','cep-lifter')) if templates else []
    return {'config':cfg,'units':len(protos),'used_rows':len(used),'missing_rows':len(missing),'lexicon':len(templates),'missing_lexicon':len(missing_units),'validation_rows':len(ev),'validation_correct':sum(x['correct'] for x in ev),'validation_accuracy':sum(x['correct'] for x in ev)/max(1,len(ev)),'mean_margin':float(np.mean([x['margin'] for x in ev])) if ev else None,'missing_examples':missing[:5],'missing_unit_examples':dict(list(missing_units.items())[:3])}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--traces',default='/tmp/msw-teacher-traces/beam1/train8');ap.add_argument('--out',default=str(OUT/'results/msw100-teacher-extraction-validation-sweep.json'));a=ap.parse_args()
    rows=[json.loads(x) for x in open(OUT/'data/msw-ru-100-manifest.jsonl')]
    pron=json.load(open(OUT/'data/ru-mfa-pronunciation-msw100.json'))
    configs=[]
    for method in ['curve-dp','activation-center','activation-center-flux','duration-back','forced']:
        configs.append({'method':method,'unit_space':'pieces','unit_context':'none','feature_mode':'cep-lifter','offset':-14})
    for method in ['curve-dp','activation-center','activation-center-flux']:
        configs.append({'method':method,'unit_space':'phones','unit_context':'none','feature_mode':'cep-lifter','offset':-14})
        configs.append({'method':method,'unit_space':'phones','unit_context':'tri','feature_mode':'cep-lifter','offset':-14})
    configs += [
        {'method':'activation-center','unit_space':'pieces','unit_context':'position','feature_mode':'cep-lifter','offset':-14},
        {'method':'activation-center','unit_space':'pieces','unit_context':'none','feature_mode':'cep-delta','offset':-14},
        {'method':'activation-center','unit_space':'pieces','unit_context':'none','feature_mode':'cep-lifter','offset':0},
    ]
    results=[];t=time.time()
    for cfg in configs:
        r=one(rows,a.traces,pron,cfg);r['seconds']=time.time()-t;results.append(r)
        print(json.dumps(r,ensure_ascii=False),flush=True)
    Path(a.out).write_text(json.dumps({'note':'Validation-only teacher-guided extraction sweep; no heldout rows evaluated. Teacher traces are offline supervision, not runtime.','results':results},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
