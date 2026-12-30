#!/usr/bin/env python3
"""Build an exact-speaker Russian FLEURS validation manifest with locked speaker-disjoint splits.

Uses the already downloaded local public Google FLEURS validation audio cache and the
reference text already present in benchmark artifacts. Audio is not vendored. The upstream
HF dataset card/API license is CC-BY-4.0 (verified 2026-12-30); older Tiny benchmark text
that says CC-BY-SA-4.0 is an incorrect conservative label and is corrected in new docs.
"""
import csv,hashlib,json,wave
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
CACHE=Path('/tmp/tiny-fleurs-validation')
TSV=Path('/tmp/fleurs-meta/data/ru_ru/dev.tsv')
BENCH=ROOT/'benchmark/results/fleurs-validation-beam4-results.jsonl'
OUT=ROOT/'research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'
SUM=ROOT/'research/rules-blood/data/fleurs-ru-exact-speaker-provenance.json'

def split_for_speaker(s):
    # Deterministic stable assignment independent of row order. 60/20/20 by hash rank.
    h=int.from_bytes(hashlib.sha256(('fleurs-ru-speaker-split-v1:'+s).encode()).digest()[:8],'big')/2**64
    return 'train' if h<0.60 else 'validation' if h<0.80 else 'heldout'

def main():
    rows=[json.loads(x) for x in open(BENCH)]
    rows=[x for x in rows if x.get('lang')=='ru']
    gender={}
    if TSV.exists():
        for line in open(TSV):
            p=line.rstrip('\n').split('\t')
            if len(p)>=7:gender.setdefault(p[0],p[6])
    out=[]
    for x in rows:
        base=Path(x['path']).name
        parts=base.split('-')
        speaker=parts[2].split('.')[0]
        path=CACHE/base
        with wave.open(str(path)) as w:
            frames=w.getnframes();sr=w.getframerate();channels=w.getnchannels();width=w.getsampwidth()
        out.append({
            'id':x['id'],'path':str(path),'ref':x['ref'],'lang':'ru','speaker_id':speaker,'split':split_for_speaker(speaker),
            'locked_before_tuning':True,'source':'google/fleurs validation ru_ru','license':'CC-BY-4.0','license_evidence':'HF dataset card/API license cc-by-4.0 verified 2026-12-30; attribution: Google FLEURS',
            'sha256':x['sha256'],'duration':frames/sr,'frames':frames,'sample_rate':sr,'channels':channels,'sample_width':width,
            'speaker_gender':gender.get(speaker),'note':'exact speaker id parsed from local cache filename; split is speaker-disjoint within validation rows, not the upstream train/test split'
        })
    speakers={x['speaker_id'] for x in out}
    assert len({x['speaker_id'] for x in out if x['split']=='train'} & {x['speaker_id'] for x in out if x['split']=='validation'})==0
    assert len({x['speaker_id'] for x in out if x['split']=='train'} & {x['speaker_id'] for x in out if x['split']=='heldout'})==0
    assert len({x['speaker_id'] for x in out if x['split']=='validation'} & {x['speaker_id'] for x in out if x['split']=='heldout'})==0
    with open(OUT,'w') as f:
        for x in sorted(out,key=lambda x:x['id']):f.write(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n')
    stats={}
    for sp in ['train','validation','heldout']:
        r=[x for x in out if x['split']==sp]
        stats[sp]={'rows':len(r),'speakers':len({x['speaker_id'] for x in r}),'seconds':sum(x['duration'] for x in r)}
    meta={'artifact':'fleurs-ru-exact-speaker-manifest-v1','rows':len(out),'speakers':len(speakers),'stats':stats,'manifest_sha256':hashlib.sha256(OUT.read_bytes()).hexdigest(),'license':'CC-BY-4.0','license_verification':{'hf_api_card_license':['cc-by-4.0'],'readme':'license: cc-by-4.0','date':'2026-12-30'},'audio_vendored':False,'split_rule':'sha256(fleurs-ru-speaker-split-v1:speaker) uniform hash <.60 train, <.80 validation, else heldout','correction':'older Tiny benchmark labels saying CC-BY-SA-4.0 are wrong; upstream metadata says CC-BY-4.0'}
    SUM.write_text(json.dumps(meta,ensure_ascii=False,indent=2,sort_keys=True))
    print(json.dumps(meta,ensure_ascii=False))
if __name__=='__main__':main()
