#!/usr/bin/env python3
"""Prepare a speaker-disjoint isolated-word Russian research manifest from MLCommons MSW.

The audio stays outside git. This script downloads nothing by itself; pass the local research
cache created from the public CC-BY-4.0 dataset. It selects real spoken words, assigns exact
hashed speaker IDs to disjoint train/validation/heldout buckets, extracts only selected wav
members, and writes a machine-readable manifest plus provenance. No audio is redistributed.
"""
import argparse,csv,hashlib,json,tarfile,wave,io
from collections import Counter,defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'research/rules-blood'
REQ={'train_rows':200,'validation_rows':40,'heldout_rows':20}
QUOTA={'train':24,'validation':8,'heldout':8}

def bucket(speaker):return int(hashlib.sha256(speaker.encode()).hexdigest()[:8],16)%10

def split_for(speaker):
    b=bucket(speaker)
    return 'train' if b<7 else ('validation' if b<9 else 'heldout')

def member_name(link):
    # CSV: WORD/common_voice_ru_123.opus; wav archives flatten members as WORD_common_voice_ru_123.wav
    return link.replace('/','_',1).rsplit('.',1)[0]+'.wav'

def load_rows(cache):
    rows=[]
    for original in ['train','dev','test']:
        with open(cache/'splits-extract'/f'{original}.csv',newline='') as f:
            for r in csv.DictReader(f):
                if r.get('VALID')!='True':continue
                r['original_split']=original;r['split']=split_for(r['SPEAKER']);r['member']=member_name(r['LINK'])
                rows.append(r)
    return rows

def word_stats(rows):
    by=defaultdict(list)
    for r in rows:by[r['WORD']].append(r)
    out=[]
    for w,rr in by.items():
        z={'word':w,'total_rows':len(rr)}
        for split in ['train','validation','heldout']:
            ss=[r for r in rr if r['split']==split]
            z[split+'_rows']=len(ss);z[split+'_speakers']=len(set(r['SPEAKER'] for r in ss))
        out.append(z)
    return sorted(out,key=lambda x:x['total_rows'],reverse=True)

CLIPS_PER_SPEAKER=[1]

def choose_rows(rows,words):
    selected=[];per_word={}
    for w in words:
        rr=[r for r in rows if r['WORD']==w];chosen=[];ok=True
        for split,quota in QUOTA.items():
            bysp=defaultdict(list)
            for r in rr:
                if r['split']==split:bysp[r['SPEAKER']].append(r)
            speakers=sorted(bysp,key=lambda sp:(hashlib.sha256((sp+w).encode()).hexdigest(),sp))
            effective=len(speakers) if split=='train' and quota==0 else quota
            if len(speakers)<effective:ok=False;break
            for sp in speakers[:effective]:
                # deterministic clips per speaker, avoiding speaker leakage across splits
                chosen.extend(sorted(bysp[sp],key=lambda r:r['LINK'])[:CLIPS_PER_SPEAKER[0] if split=='train' else 1])
        if ok:
            per_word[w]=chosen;selected.extend(chosen)
    return selected,per_word

def extract_selected(cache,dest,selected):
    need={r['member']:[] for r in selected}
    for r in selected:need[r['member']].append(r)
    audio=dest/'audio';audio.mkdir(parents=True,exist_ok=True)
    archives=[cache/'wav/ru/dev/audio/0.tar.gz',cache/'wav/ru/test/audio/0.tar.gz']+[cache/f'wav/ru/train/audio/{i}.tar.gz' for i in range(7)]
    found=set()
    for member in need:
        if (audio/member).exists():found.add(member)
    scanned={}
    for ap in archives:
        if len(found)==len(need):break
        if not ap.exists():raise FileNotFoundError(ap)
        count=0
        with tarfile.open(ap,'r|gz') as tf:
            for m in tf:
                count+=1
                if not m.isfile() or m.name not in need or m.name in found:continue
                data=tf.extractfile(m).read()
                # Validate expected mono PCM16 16kHz before writing.
                w=wave.open(io.BytesIO(data));fmt={'rate':w.getframerate(),'channels':w.getnchannels(),'width':w.getsampwidth(),'frames':w.getnframes()}
                if (fmt['rate'],fmt['channels'],fmt['width'])!=(16000,1,2):raise ValueError((m.name,fmt))
                p=audio/m.name;p.write_bytes(data);found.add(m.name)
        scanned[str(ap)]=count
        print(json.dumps({'archive':str(ap),'members':count,'found_total':len(found),'needed':len(need)}),flush=True)
    missing=sorted(set(need)-found)
    if missing:raise RuntimeError({'missing_count':len(missing),'missing':missing[:10]})
    return {r['member']:str(audio/r['member']) for r in selected},scanned

def leakage_counts(manifest):
    sp=defaultdict(set)
    for x in manifest:sp[x['speaker_id']].add(x['split'])
    def shared(a,b):return sum(a in z and b in z for z in sp.values())
    return {'train_validation_shared_speakers':shared('train','validation'),'train_heldout_shared_speakers':shared('train','heldout'),'validation_heldout_shared_speakers':shared('validation','heldout')}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cache',default='/tmp/msw-ru');ap.add_argument('--extract',default='/tmp/msw-ru-extracted');ap.add_argument('--words',type=int,default=100);ap.add_argument('--min-chars',type=int,default=1);ap.add_argument('--tag',default='');ap.add_argument('--word-list-file',default='');ap.add_argument('--train-quota',type=int,default=24,help='speaker quota; 0 means all eligible train speakers');ap.add_argument('--clips-per-speaker',type=int,default=1);a=ap.parse_args()
    QUOTA['train']=a.train_quota
    CLIPS_PER_SPEAKER[0]=a.clips_per_speaker
    cache=Path(a.cache);dest=Path(a.extract);rows=load_rows(cache);stats=word_stats(rows)
    eligible=[x for x in stats if len(x['word'])>=a.min_chars and all(x[k]>=v for k,v in REQ.items())]
    if a.word_list_file:
        words=[x.strip() for x in open(a.word_list_file) if x.strip()]
        byword={x['word']:x for x in eligible};missing=[w for w in words if w not in byword]
        if missing:raise RuntimeError(f'word-list entries fail independent eligibility screen: {missing}')
        chosen_stats=[byword[w] for w in words]
    else:
        chosen_stats=eligible[:a.words];words=[x['word'] for x in chosen_stats]
    if len(words)<a.words:raise RuntimeError(f'only {len(words)} eligible words')
    selected,per_word=choose_rows(rows,words)
    paths,scanned=extract_selected(cache,dest,selected)
    manifest=[]
    for w in words:
        for r in sorted(per_word[w],key=lambda r:(r['split'],r['SPEAKER'],r['LINK'])):
            p=Path(paths[r['member']])
            with wave.open(str(p)) as ww:frames=ww.getnframes();rate=ww.getframerate()
            manifest.append({'id':'msw-ru-'+hashlib.sha256(r['LINK'].encode()).hexdigest()[:16],'split':r['split'],'label':r['WORD'],'text':r['WORD'],'path':str(p),'audio_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'speaker_id':r['SPEAKER'],'gender':r['GENDER'],'source_link':r['LINK'],'source_member':r['member'],'original_split':r['original_split'],'sample_rate':rate,'frames':frames,'duration':frames/rate,'license':'CC-BY-4.0','dataset':'MLCommons Multilingual Spoken Words Russian v1.0','speaker_split':'deterministic sha256 speaker bucket: train buckets 0-6, validation 7-8, heldout 9'})
    tag=a.tag or f'msw-ru-{a.words}';mp=OUT/f'data/{tag}-manifest.jsonl';mp.parent.mkdir(parents=True,exist_ok=True)
    with open(mp,'w') as f:
        for x in manifest:f.write(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n')
    checksums={}
    sf=cache/'SHA256SUMS'
    if sf.exists():checksums=dict((z[1],z[0]) for z in [x.strip().split(None,1) for x in open(sf) if x.strip()])
    meta={'dataset':'MLCommons Multilingual Spoken Words','language':'Russian','version':'1.0','license':'CC-BY-4.0','source_url':'https://huggingface.co/datasets/MLCommons/ml_spoken_words','personal_data_note':'exact hashed speaker IDs are used only for disjoint evaluation; no speaker identity determination','selection':{'eligible_word_count':len(eligible),'selected_word_count':len(words),'requirements':REQ,'min_chars':a.min_chars,'quota_unique_speakers_per_split':QUOTA,'words':words},'counts':{'input_rows':len(rows),'input_words':len(set(r['WORD'] for r in rows)),'input_speakers':len(set(r['SPEAKER'] for r in rows)),'manifest_rows':len(manifest),'train':sum(x['split']=='train' for x in manifest),'validation':sum(x['split']=='validation' for x in manifest),'heldout':sum(x['split']=='heldout' for x in manifest)},'speaker_disjoint':True,'split_leakage_check':leakage_counts(manifest),'archive_members_scanned':scanned,'sha256sums':checksums,'audio_cache':'local research cache only; not vendored or redistributed','word_stats':chosen_stats}
    (OUT/f'data/{tag}-provenance.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    print(json.dumps({'manifest':str(mp),'rows':len(manifest),'words':len(words),'eligible':len(eligible),'provenance':str(OUT/f'data/{tag}-provenance.json')},ensure_ascii=False))
if __name__=='__main__':main()
