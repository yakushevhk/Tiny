#!/usr/bin/env python3
"""Build validation-selected teacher-guided compositional MSW rules.

Offline research only. TinyASR forced-alignment traces supervise explicit symbolic unit
prototypes; the resulting runtime artifact contains no neural weights/inference and never
calls the teacher. Default evaluation is validation-only so heldout stays locked.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).parent))
import build_teacher_rules as B
from msc_features import frames_from_pcm,cmvn,CEP
OUT=ROOT/'research/rules-blood'

def uv_detail_loose_energy(x,normalize_mode='uv',feature_mode='cep-energy'):
    """Validation-selected explicit frontend: weak-edge trim + UV cepstra + normalized energy/ZCR."""
    f=frames_from_pcm(x)
    e=f[:,CEP]
    ids=np.where(e>=e.max()+np.log(.02))[0]
    a=max(0,int(ids[0])-6);b=min(len(f),int(ids[-1])+7)
    tr=f[a:b]
    z=cmvn(tr)[:,:CEP]
    z=z/(z.std(axis=0)+1e-6)
    w=np.array([1.0]*5+[0.55]*8)
    cep=z[:,:13]*w
    ee=tr[:,CEP].astype(float);zc=tr[:,CEP+1].astype(float)
    ee=(ee-ee.mean())/(ee.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
    return np.concatenate([cep,(0.5*ee)[:,None],(0.5*zc)[:,None]],axis=1),a,b

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',default=str(OUT/'data/msw-ru-100-manifest.jsonl'))
    ap.add_argument('--traces',default='/tmp/msw-teacher-traces/beam1/train24')
    ap.add_argument('--out',default=str(OUT/'artifacts/rules-msw100-teacher-compositional.json'))
    ap.add_argument('--validation-out',default=str(OUT/'results/msw100-teacher-compositional-validation.json'))
    ap.add_argument('--method',default='activation-center-flux')
    ap.add_argument('--feature-mode',default='cep-energy')
    ap.add_argument('--unit-space',default='phones',choices=['phones','pieces'])
    ap.add_argument('--offset',type=float,default=-14.0)
    ap.add_argument('--clusters',type=int,default=1);ap.add_argument('--combinations',type=int,default=1);ap.add_argument('--max-members-per-unit',type=int,default=0)
    ap.add_argument('--evaluate-heldout',action='store_true',help='one-time final evaluation only after validation freeze')
    a=ap.parse_args()
    if a.feature_mode!='cep-energy':raise SystemExit('this validated extractor currently supports cep-energy only')
    B.uv_detail=uv_detail_loose_energy
    t0=time.time()
    rows=[json.loads(x) for x in open(a.manifest)]
    pron=json.load(open(OUT/'data/ru-mfa-pronunciation-msw100.json'))
    train=[x for x in rows if x['split']=='train']
    units,lex,used,missing=B.extract_segments(train,a.traces,offset=a.offset,method=a.method,delta_mode='segment',unit_context='tri',normalize_mode='uv',feature_mode=a.feature_mode,unit_space=a.unit_space,pron=pron if a.unit_space=='phones' else None)
    protos=B.build_prototypes(units,a.clusters,a.max_members_per_unit or None)
    templates,missing_units=B.compose_lexicon(lex,protos,a.combinations,'tri')
    print(json.dumps({'stage':'extracted','units':len(protos),'lexicon':len(templates),'used_rows':len(used),'missing_rows':len(missing),'seconds':time.time()-t0}),flush=True)
    artifact={
        'format':'tiny-teacher-compositional-msw-v2','license':'CC-BY-4.0',
        'teacher':'offline instrumented Telegram TinyASR forced token alignment only; absent at runtime',
        'runtime_rule_kind':'explicit cepstral/energy/zcr context-dependent phone-group prototypes composed through deterministic lexicon; no neural inference',
        'method':a.method,'clusters':a.clusters,'combinations':a.combinations,'max_members_per_unit':a.max_members_per_unit or None,'unit_space':a.unit_space,'unit_context':'tri','feature_mode':a.feature_mode,
        'frontend':{'trim_rel':0.02,'trim_pad_frames':6,'uv':True,'average_frames':1,'delta':False,'energy_zcr':True,'cep_lifter':[1.0]*5+[0.55]*8},
        'feature_offset_frames':a.offset,
        'units':{k:{'count':v['count'],'frames':v['frames'].round(6).tolist(),'members':v['members']} for k,v in protos.items()},
        'lexicon':[{k:(v[k] if k!='frames' else v[k].round(6).tolist()) for k in v} for v in templates],
        'provenance':{
            'trace_dir':a.traces,'trace_index_sha256':hashlib.sha256((Path(a.traces)/'index.jsonl').read_bytes()).hexdigest(),
            'model_sha256':'78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69',
            'instrumented_source':'research/tinyasr-instrumented','manifest':a.manifest,
            'mfa_pronunciation':'data/ru-mfa-pronunciation-msw100.json CC-BY-4.0',
            'dataset':'MLCommons Multilingual Spoken Words Russian v1.0 CC-BY-4.0',
            'speaker_split':'custom exact hashed speaker-disjoint train/validation/heldout; zero speaker overlap',
            'used_rows':used,'missing_rows':missing,'missing_units':missing_units}}
    out=Path(a.out);out.write_text(json.dumps(artifact,ensure_ascii=False,separators=(',',':')))
    result={'artifact':str(out),'artifact_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'artifact_bytes':out.stat().st_size,'units':len(protos),'lexicon':len(templates),'seconds':time.time()-t0,'validation_selection':'activation-center-flux + tri phones + cep-energy + loose trim selected on validation only','heldout_evaluated':False}
    evals={}
    for split in ['validation']+(['heldout'] if a.evaluate_heldout else []):
        ev=B.evaluate(rows,templates,split,'uv',a.feature_mode)
        evals[split]={'rows':len(ev),'correct':sum(x['correct'] for x in ev),'raw_accuracy':sum(x['correct'] for x in ev)/len(ev),'mean_margin':float(np.mean([x['margin'] for x in ev])),'rows_detail':ev}
    result['evaluation']=evals;result['heldout_evaluated']=bool(a.evaluate_heldout)
    Path(a.validation_out).write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:result[k] for k in ['artifact_sha256','artifact_bytes','units','lexicon','seconds','heldout_evaluated']}|{'validation':{x:evals[x] for x in evals for x in ['rows','correct','raw_accuracy','mean_margin']} if False else {s:{k:v for k,v in evals[s].items() if k!='rows_detail'} for s in evals}},ensure_ascii=False))
if __name__=='__main__':main()
