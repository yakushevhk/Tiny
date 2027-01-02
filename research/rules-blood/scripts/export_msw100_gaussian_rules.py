#!/usr/bin/env python3
"""Export explicit compositional Gaussian triphone rules for the Pure Blood runtime.

Offline research artifact only. The exported numbers are diagonal Gaussian mixture
parameters and finite pronunciation state sequences; they are not a neural network,
ONNX graph, teacher runtime, or hidden machine-learning inference engine.
"""
import json,pickle,hashlib,base64,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
MODEL=Path(os.environ.get('GAUSSIAN_MODEL','/tmp/msw100-triphone-gaussian-correcttrim-ctx2-mix8.pkl'))
OUT=ROOT/os.environ.get('GAUSSIAN_OUT','artifacts/rules-msw100-gaussian-ctx2mix8-q16.json')
VAR_SCALE=float(os.environ.get('GAUSSIAN_VAR_SCALE','1.0'))
PRON=ROOT/'data/ru-mfa-pronunciation-msw100.json'

def basekey(phones,u):
    p=phones[u]
    l='<w>' if u==0 else phones[u-1]
    r='</w>' if u+1==len(phones) else phones[u+1]
    return l+'|'+p+'|'+r

def main():
    model=pickle.load(open(MODEL,'rb'))
    pron=json.load(open(PRON))['lexicon']
    names=list(model['names']);ni={k:i for i,k in enumerate(names)};nph=model['nphases']
    labels=sorted(pron)
    seqs=[]
    for lab in labels:
        phones=[p.casefold() for p in pron[lab]['phones']]
        seq=[]
        for u,p in enumerate(phones):
            bk=basekey(phones,u)
            for q in range(nph.get(bk,1)):
                seq.append(ni.get(bk+'#p'+str(q),0))
        seqs.append(seq)
    mu=np.asarray(model['mu'],dtype=np.float32)
    # Training stored class variance + 0.03. Validation calibration selected a
    # broader explicit variance floor of 0.10 on validation only; export the
    # effective variance directly so runtime has no hidden calibration step.
    var=np.maximum(np.asarray(model['var'],dtype=np.float32)*np.float32(VAR_SCALE)-np.float32(0.03),np.float32(1e-5))+np.float32(0.10)
    logw=np.asarray(model['weights'],dtype=np.float32)
    k,mix,dims=mu.shape
    artifact={
      'format':'tiny-rules-v1',
      'mode':'gaussian-triphone-segmental',
      'license':'CC-BY-4.0 speech/rules derivative; MFA pronunciation CC-BY-4.0',
      'attribution':'MLCommons Mozilla Common Voice Russian isolated words; Montreal Forced Aligner russian_mfa pronunciation dictionary v2.0.0a; teacher-inspection research derivation from pinned Telegram TinyASR without copying neural weights',
      'frontend':os.environ.get('GAUSSIAN_FRONTEND','cep-energy-uv-ctx2'),
      'feature_weighting':'cep-energy-lifter',
      'teacher_trim_rel':0.02,
      'teacher_trim_pad_frames':6,
      'teacher_average_frames':1,
      'teacher_delta':False,
      'teacher_energy_zcr':True,
      'gaussian_context_radius':int(os.environ.get('GAUSSIAN_RADIUS','2')),
      'gaussian_mixtures':mix,
      'gaussian_dims':dims,
      'gaussian_class_names':names,
      'gaussian_payload_encoding':'base64-int16le-v1',
      'gaussian_payload_layout':'means[K*mix*dims],variances[K*mix*dims],log_weights[K*mix],scale1000',
      'gaussian_payload_scale':1000,
      'gaussian_payload':base64.b64encode(np.concatenate([
          np.round(mu.reshape(-1)*1000).astype('<i2'),
          np.round(var.reshape(-1)*1000).astype('<i2'),
          np.round(logw.reshape(-1)*1000).astype('<i2')
      ]).tobytes()).decode('ascii'),
      'gaussian_lexicon':seqs,
      'labels':[{'id':w,'text':w,'phonemes':[p.casefold() for p in pron[w]['phones']]} for w in labels],
      'templates':[],
      'teacher_templates':[],
      'tree_nodes':[],
      'reject':{'max_distance':0.0,'min_margin':0.0},
      'provenance':{
        'model_pickle_sha256':hashlib.sha256(open(MODEL,'rb').read()).hexdigest(),
        'training_manifest':'research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl',
        'training_rows':13770,
        'training_speakers':617,
        'validation_selection':os.environ.get('GAUSSIAN_SELECTION','ctx2 mix8 strict segmental with effective variance floor 0.10'),
        'validation_accuracy':float(os.environ.get('GAUSSIAN_VALIDATION_ACCURACY','0.6725')),
        'validation_top5':float(os.environ.get('GAUSSIAN_VALIDATION_TOP5','0.90125')),
        'neural_weights_copied':False,
        'runtime_teacher_required':False
      }
    }
    OUT.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(artifact,separators=(',',':'),ensure_ascii=False).encode()
    OUT.write_bytes(data)
    print(OUT,len(data),'sha256',hashlib.sha256(data).hexdigest(),'classes',k,'mix',mix,'dims',dims,'labels',len(labels),'states',sum(map(len,seqs)))
if __name__=='__main__':main()
