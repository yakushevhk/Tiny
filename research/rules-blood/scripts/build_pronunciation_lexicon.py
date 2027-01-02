#!/usr/bin/env python3
"""Extract the small licensed Russian pronunciation lexicon used in rule research.

Source: Montreal Forced Aligner russian_mfa v2.0.0a dictionary, CC-BY-4.0.
The 27 MB upstream dictionary is not vendored; this file preserves only target entries,
upstream checksum/provenance and attribution needed for reproducible research.
"""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
DIC=Path('/tmp/russian_mfa.dict')
OUT=ROOT/'research/rules-blood/data/ru-mfa-pronunciation-35.json'

def entries_for(path,words):
    ent={}
    for line in open(path,encoding='utf-8'):
        p=line.rstrip('\n').split('\t')
        if len(p)>=6 and p[0] in words:
            ent.setdefault(p[0],[]).append({'probability':float(p[1]),'silence_before':float(p[2]),'silence_after':float(p[3]),'pronunciation_probability':float(p[4]),'phones':p[5].split()})
    return ent

def main():
    rows=[json.loads(x) for x in open(ROOT/'research/rules-blood/data/msc-ru-manifest.jsonl')]
    texts=sorted(set(x['text'] for x in rows));words=set()
    for t in texts:words.update(t.split())
    ent=entries_for(DIC,words)
    lex={}
    missing=[]
    for text in texts:
        parts=[];ok=True;variants=[]
        for w in text.split():
            z=ent.get(w)
            if not z:ok=False;continue
            best=max(z,key=lambda x:x['probability'])
            parts.extend(best['phones']);variants.append({'word':w,'entries':z})
        if not ok or not parts:missing.append(text);continue
        lex[text]={'phones':parts,'parts':variants}
    data={'format':'tiny-ru-pronunciation-lexicon-v1','license':'CC-BY-4.0','attribution':'Montreal Forced Aligner russian_mfa pronunciation dictionary v2.0.0a (Montreal Corpus Tools), CC-BY-4.0','source_url':'https://github.com/MontrealCorpusTools/mfa-models/releases/tag/dictionary-russian_mfa-v2.0.0a','source_file':'russian_mfa.dict','source_sha256':hashlib.sha256(DIC.read_bytes()).hexdigest(),'source_bytes':DIC.stat().st_size,'coverage':{'target_texts':len(texts),'covered':len(lex),'missing':missing},'phone_inventory':sorted({p for x in lex.values() for p in x['phones']}),'lexicon':lex}
    OUT.write_text(json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True))
    print(json.dumps({'out':str(OUT),'covered':len(lex),'missing':missing,'phones':len(data['phone_inventory']),'sha256':hashlib.sha256(OUT.read_bytes()).hexdigest()},ensure_ascii=False))
if __name__=='__main__':main()
