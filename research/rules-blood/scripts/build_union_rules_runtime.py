#!/usr/bin/env python3
"""Build the validated union Pure Blood DTW runtime artifact.

Combines the speech-only whole-word DTW baseline with validation-selected teacher-guided
context-dependent phone-composite prototypes. All frames are pre-liftered static cepstra;
`feature_weights` documents exactly what runtime input weighting must apply.
"""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
W=[1.0]*5+[0.55]*8
OUT=ROOT/'research/rules-blood/artifacts/rules-union-validated.json'

def scale_frames(frames):
    return [[float(v)*W[min(i,len(W)-1)] for i,v in enumerate(row[:len(W)])] for row in frames]

def main():
    speech=json.load(open(ROOT/'research/rules-blood/artifacts/rules-c-dtw.json'))
    teacher=json.load(open(ROOT/'research/rules-blood/artifacts/rules-teacher-phone-tri-dtw.json'))
    labels=[];seen={}
    labeltext={x['id']:x['text'] for x in speech['labels']}
    for z in speech['templates']+teacher['lexicon']:
        lab=z['label']
        if lab not in seen:
            seen[lab]=len(labels);labels.append({'id':lab,'text':z.get('text') or labeltext[lab],'phonemes':[]})
    templates=[]
    for z in speech['templates']:
        templates.append({'label':z['label'],'source':z.get('source','speech-only-whole-word-dtw'),'sources':z.get('sources',['msc-ru-train']),'frames':scale_frames(z['frames'])})
    prepared=[]
    for z in teacher['lexicon']:
        # Selected teacher artifact frames are already truncated/liftered. Normalize to float
        # without applying the lifter a second time.
        frames=[[float(v) for v in row[:len(W)]] for row in z['frames']]
        prepared.append({'label':z['label'],'source':'teacher-guided-context-phone-composite','sources':['instrumented-tinyasr-forced-activation-alignment','msc-ru-train','mfa-russian-pronunciation-cc-by-4.0'],'frames':frames,'variant':int(z.get('variant',0))})
    bylab={}
    for z in prepared:bylab.setdefault(z['label'],[]).append(z)
    for z in bylab.values():z.sort(key=lambda q:q['variant'])
    for rank in range(max(len(z) for z in bylab.values())):
        for lab in sorted(bylab):
            if rank<len(bylab[lab]):
                q=dict(bylab[lab][rank]);q.pop('variant',None);templates.append(q)
    out={'format':'tiny-rules-v1','mode':'dtw','license':'CC-BY-4.0','attribution':'Union finite-lexicon explicit DTW runtime: speech-only whole-word baseline plus teacher-guided context-dependent phone-composite rules. Telegram TinyASR was used offline only for forced-activation alignment supervision; runtime has no teacher/model/ML runtime. Speech MSC Russian CC-BY-4.0; pronunciation Montreal Forced Aligner russian_mfa v2.0.0a CC-BY-4.0.','frontend':'mfcc13+selective-lifter-uv-25ms-10ms-explicit-fft','feature_weights':W,'dtw_band':8,'tempo_cascade_threshold':2.0,'stable_repeat_margin':0.3,'stable_single_margin':1.0,'stable_min_completion':0.6,'stable_max_distance':2.8,'labels':labels,'templates':templates,'reject':{'max_distance':3.176740371442161,'min_margin':0.04747091636707346},'validation_selection':{'feature_lifter':'coefficients 0-4 weight 1.0, 5-12 weight 0.55; validation-only scan','dtw_band':'8 feature frames; validation tie with 3, larger retained as less restrictive','reject':'max_distance/min_margin selected on validation by highest accepted-correct/all subject to coverage>=85% and false-accept<5%','variant_selection':'keep 8 per label by lowest mean induction DTW distance'},'source_artifacts':{'speech_rules':'rules-c-dtw.json','teacher_rules':'rules-teacher-phone-tri-dtw.json','teacher_sha256':hashlib.sha256((ROOT/'research/rules-blood/artifacts/rules-teacher-phone-tri-dtw.json').read_bytes()).hexdigest(),'speech_sha256':hashlib.sha256((ROOT/'research/rules-blood/artifacts/rules-c-dtw.json').read_bytes()).hexdigest()}}
    OUT.write_text(json.dumps(out,ensure_ascii=False,separators=(',',':')))
    print(json.dumps({'out':str(OUT),'templates':len(templates),'labels':len(labels),'bytes':OUT.stat().st_size,'sha256':hashlib.sha256(OUT.read_bytes()).hexdigest()}))
if __name__=='__main__':main()
