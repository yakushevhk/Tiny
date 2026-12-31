#!/usr/bin/env python3
"""Build the validation-frozen hybrid speech+teacher Pure Blood rules artifact.

The hybrid rule is explicit: row-wise z-normalized DTW label scores,
0.8 speech-only whole-word + 0.2 teacher-guided compositional-phone score.
Validation rejection: max_distance=-2.2313933860290116, min_margin=0.005376337312517521.
"""
import argparse,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'research/rules-blood'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--speech-artifact',default=str(OUT/'artifacts/rules-msw-distinct50-train80-speech-dtw.json'));ap.add_argument('--teacher-artifact',default=str(OUT/'artifacts/rules-msw-distinct50-train80-teacher-acf22.json'));ap.add_argument('--trace-dir',default='/tmp/msw-teacher-traces-distinct50-train80/beam1/train80');ap.add_argument('--teacher-weight',type=float,default=0.2);ap.add_argument('--out',default=str(OUT/'artifacts/rules-msw-distinct50-train80-hybrid.json'));a=ap.parse_args()
    speech_path=Path(a.speech_artifact);speech=json.load(open(speech_path))
    teacher_path=Path(a.teacher_artifact);teacher=json.load(open(teacher_path))
    labels=speech['labels']
    teacher_templates=[]
    for z in teacher['lexicon']:
        teacher_templates.append({'label':z['label'],'source':'teacher-guided-context-phone-composite-acf22','sources':['offline instrumented TinyASR forced TDT alignment','MLCommons MSW Russian train exact-speaker disjoint rows'],'frames':z['frames']})
    out={
        'format':'tiny-rules-v1','mode':'dtw-hybrid-zscore','license':'CC-BY-4.0',
        'attribution':'Explicit hybrid finite-lexicon DTW runtime: 0.8 speech-only whole-word DBA rules + 0.2 teacher-guided context-dependent phone-composite rules. Telegram TinyASR en-ru-uk.tzf was used only as an isolated offline forced-alignment teacher; no weights, neural inference, ML/LLM runtime, teacher call, network or external API exist in this runtime artifact. MLCommons Multilingual Spoken Words Russian v1.0 CC-BY-4.0; MFA russian_mfa pronunciation data CC-BY-4.0.',
        'frontend':'speech: '+speech.get('frontend','mfcc13 selective lifter UV edge-preserve rel0005 pad6 avg2 delta')+'; teacher: mfcc13 selective lifter normalized energy/ZCR UV edge-preserve rel002 pad6 avg1 no-delta; explicit FFT 25ms/10ms',
        'feature_weights':speech['feature_weights'],
        'frontend_trim_rel':speech['frontend_trim_rel'],'frontend_trim_pad_frames':speech['frontend_trim_pad_frames'],'frontend_average_frames':speech['frontend_average_frames'],'frontend_delta':speech['frontend_delta'],'frontend_energy_zcr':speech.get('frontend_energy_zcr',False),'frontend_normalization':speech.get('frontend_normalization','uv'),'frontend_ema_alpha':speech.get('frontend_ema_alpha',0.05),'frontend_backward_delta':speech.get('frontend_backward_delta',False),'frontend_train_mean':speech.get('frontend_train_mean',[]),'frontend_train_scales':speech.get('frontend_train_scales',[]),
        'teacher_trim_rel':0.02,'teacher_trim_pad_frames':6,'teacher_average_frames':1,'teacher_delta':False,'teacher_energy_zcr':True,
        'hybrid_teacher_weight':a.teacher_weight,'teacher_dtw_band':0,
        'dtw_band':8,'tempo_cascade_threshold':0.0,
        'partial_interval_ms':160,'partial_speech_only':True,'partial_max_distance':speech['reject']['max_distance'],'partial_min_margin':speech['reject']['min_margin'],'max_duration_ratio':1.7,'stable_repeat_margin':0.3,'stable_partial_enabled':False,'stable_single_margin':1.0,'stable_min_completion':0.6,'stable_max_distance':-0.5,
        'labels':labels,'templates':speech['templates'],'teacher_templates':teacher_templates,
        'reject':{'max_distance':-2.2313933860290116,'min_margin':0.005376337312517521},
        'validation_selection':{
            'hybrid_rule':'row-wise z-normalized label DTW scores; combined=(1-w)*speech+w*teacher; w=0.2 selected on exact-speaker validation only',
            'teacher_method':'activation-center-flux offset -22 frames, tri-context MFA phone groups, one DBA prototype per unit; selected on validation only',
            'reject':'max_distance/min_margin selected on validation only: coverage 93.5%, accepted-correct/all 89.25%, accepted FA 4.55%',
            'heldout_policy':'artifact frozen before hybrid heldout evaluation; no heldout-selected parameter'
        },
        'provenance':{
            'manifest':speech['provenance']['manifest'],
            'speech_artifact_sha256':hashlib.sha256(speech_path.read_bytes()).hexdigest(),'speech_artifact_path':str(speech_path),
            'teacher_extraction_artifact_sha256':hashlib.sha256(teacher_path.read_bytes()).hexdigest(),'teacher_extraction_artifact_path':str(teacher_path),
            'teacher_trace_dir':a.trace_dir+' (offline local research traces; not needed at runtime)',
            'teacher_trace_index_sha256':teacher['provenance']['trace_index_sha256'],
            'model_sha256':teacher['provenance']['model_sha256'],
            'speaker_split':'custom exact hashed speaker-disjoint train/validation/heldout; zero speaker overlap; validation/heldout row IDs unchanged across train-scaling manifests'
        }
    }
    dst=Path(a.out)
    dst.write_text(json.dumps(out,ensure_ascii=False,separators=(',',':')))
    print(json.dumps({'out':str(dst),'sha256':hashlib.sha256(dst.read_bytes()).hexdigest(),'bytes':dst.stat().st_size,'labels':len(labels),'speech_templates':len(speech['templates']),'teacher_templates':len(teacher_templates)}))
if __name__=='__main__':main()
