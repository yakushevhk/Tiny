#!/usr/bin/env python3
"""Extract the complete ordered tokenizer vocabulary and weight-linked tokenizer evidence.

Offline audit only: reads the pinned TZF3 artifact, never changes it. Token pieces are
subword symbols, not words and not acoustic rules.
"""
import hashlib,json,sys,unicodedata
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'research/tinyasr-reverse/scripts'))
from tzf import Tzf
MODEL=ROOT/'models/en-ru-uk.tzf'
OUT=ROOT/'research/rules-blood/inventory'
OUT.mkdir(parents=True,exist_ok=True)

def cls(p):
    if p.startswith('<') and p.endswith('>'): return 'special-or-reserved'
    cats={unicodedata.category(c) for c in p if c!='▁'}
    if not cats: return 'space-marker'
    if cats <= {'Nd'}: return 'digit'
    letters=[c for c in p if c.isalpha()]
    if letters and all(('CYRILLIC' in unicodedata.name(c,'')) for c in letters):
        return 'cyrillic-upper' if letters and all(c.isupper() for c in letters) else 'cyrillic-lower' if all(c.islower() for c in letters) else 'cyrillic-mixed'
    if letters and all(('LATIN' in unicodedata.name(c,'')) for c in letters):
        return 'latin-upper' if all(c.isupper() for c in letters) else 'latin-lower' if all(c.islower() for c in letters) else 'latin-mixed'
    if letters: return 'mixed-script'
    return 'punctuation-symbol'

def main():
    z=Tzf(str(MODEL)); model_bytes=MODEL.read_bytes(); model_sha=hashlib.sha256(model_bytes).hexdigest()
    # The pieces table starts immediately after the last tensor record.
    pieces_count_off=max(z.tensors[n].record_end for n in z.tensor_order)
    pos=pieces_count_off
    count=int.from_bytes(model_bytes[pos:pos+4],'little');pos+=4
    rows=[]; raw_regions=[]
    for i in range(count):
        len_off=pos
        ln=int.from_bytes(model_bytes[pos:pos+2],'little');pos+=2
        data_off=pos
        raw=model_bytes[pos:pos+ln];pos+=ln
        p=raw.decode('utf-8')
        raw_regions.append((len_off,data_off,ln))
        rows.append({
            'id':i,'piece':p,'utf8_hex':raw.hex(),'utf8_len':ln,'char_len':len(p),'class':cls(p),
            'len_u16_offset':len_off,'data_offset':data_off,
            'piece_sha256':hashlib.sha256(raw).hexdigest(),
        })
    assert [x['piece'] for x in rows]==z.pieces and pos==z.end_offset
    raw_region=model_bytes[pieces_count_off:pos]
    # Source weight evidence: exact ordered tensor index and storage locations.
    tensor_refs=[]
    for name in ['decoder.embedding.weight','decoder.conv.weight','joiner.output_linear.weight','joiner.output_linear.bias']:
        info=z.tensors[name]
        tensor_refs.append({'name':name,'ordered_tensor_index':z.tensor_order.index(name),**info.as_dict()})
    emb=z.tensor('decoder.embedding.weight')
    outw=z.tensor('joiner.output_linear.weight')
    outb=z.tensor('joiner.output_linear.bias')
    stats=[]
    for i,p in enumerate(z.pieces):
        stats.append({
            'id':i,
            'embedding_l2':float(np.linalg.norm(emb[i])),
            'joiner_bias':float(outb[i]),
            'joiner_row_l2':float(np.linalg.norm(outw[i])),
        })
    shared=z.cfg['shared'];size=z.cfg['lang_size']
    blocks={
        'shared':{'start':0,'end_exclusive':shared},
        'english_or_first_language':{'start':shared,'end_exclusive':shared+size},
        'russian':{'start':shared+size,'end_exclusive':shared+2*size},
        'ukrainian':{'start':shared+2*size,'end_exclusive':shared+3*size},
    }
    counts={}
    for r in rows:counts[r['class']]=counts.get(r['class'],0)+1
    art={
        'artifact':'tinyasr-tokenizer-inventory-v1',
        'model':{'path':'models/en-ru-uk.tzf','sha256':model_sha,'bytes':len(model_bytes),'magic':z.magic,'end_offset':z.end_offset,'trailing_bytes':z.file_size-z.end_offset},
        'pieces_region':{'count_offset':pieces_count_off,'end_offset':pos,'count':count,'sha256':hashlib.sha256(raw_region).hexdigest(),'bytes':len(raw_region)},
        'format':{'string':'u16 little-endian byte length followed by exact UTF-8 bytes','ordering':'ordered ids as stored after tensor table','tokenizer_note':'pieces are SentencePiece-style BPE subword symbols; not words/phones/acoustic rules'},
        'settings':{'vocab':z.cfg.get('vocab'),'blank':z.cfg.get('blank'),'shared':shared,'lang_size':size,'n_langs':z.cfg.get('n_langs'),'context':z.cfg.get('context'),'text_settings':z.text},
        'language_blocks':blocks,
        'class_counts':counts,
        'upstream_semantics':{
            'encoder':'vendor/tinyasr/src/context.rs:239-329 exact dynamic program: minimum number of pieces, tie lowest sum of token ids; each word is prefixed with U+2581; phrases split on whitespace',
            'language_filter':'vendor/tinyasr/src/model.rs:1712-1733 shared+first block plus own language block; language-owned letters filtered',
            'word_decode':'vendor/tinyasr/src/text.rs:29-45 concatenate pieces; U+2581 starts a new written word; token id 12 is skipped as EOU sentinel',
            'eou_collision_evidence':'id 12 stored piece is a double quote in this TZF3 artifact while upstream text.rs hard-codes EOU_TOKEN=12; record exact observation, do not infer intent'
        },
        'tensor_refs':tensor_refs,
        'weight_stats_note':'embedding_l2/joiner_bias/joiner_row_l2 are exact decoded weight statistics for audit/provenance; no training frequencies are stored in TZF',
        'pieces':rows,
        'weight_stats':stats,
    }
    path=OUT/'tokenizer-vocabulary-3104.json'
    path.write_text(json.dumps(art,ensure_ascii=False,indent=2,sort_keys=True))
    with open(OUT/'tokenizer-vocabulary-3104.csv','w',encoding='utf-8') as f:
        f.write('id,piece,utf8_hex,class,len_u16_offset,data_offset\n')
        import csv
        w=csv.writer(f)
        for r in rows:w.writerow([r['id'],r['piece'],r['utf8_hex'],r['class'],r['len_u16_offset'],r['data_offset']])
    print(json.dumps({'pieces':count,'json':str(path),'json_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'json_bytes':path.stat().st_size,'region_sha256':art['pieces_region']['sha256'],'class_counts':counts},ensure_ascii=False))
if __name__=='__main__':main()
