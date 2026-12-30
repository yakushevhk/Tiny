#!/usr/bin/env python3
"""Extract broad teacher-guided phone-group prototypes from licensed FLEURS Russian speech.

Offline research experiment only. The instrumented teacher supplies forced token order and
coarse activation boundaries; MFA supplies pronunciations; all runtime features are explicit
MFCC-style DSP. Word-aware context keys are heuristic symbolic units, not neural states.
"""
import hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).parent))
import build_teacher_rules as B
from build_rule_artifacts import readwav
from dtw_numba import dtw_matrix,pack
DIC=Path('/tmp/russian_mfa.dict')

def load_entries():
    ent={}
    for line in open(DIC,encoding='utf-8'):
        p=line.rstrip('\n').split('\t')
        if len(p)>=6:ent.setdefault(p[0],[]).append((float(p[1]),p[5].split()))
    return {w:max(z,key=lambda q:q[0])[1] for w,z in ent.items() if not w.startswith('<')}

def piece_groups(pieces):
    starts=[i for i,p in enumerate(pieces) if p.startswith('▁')]
    starts.append(len(pieces))
    return [(starts[i],starts[i+1]) for i in range(len(starts)-1)]

def allocate(phones,pieces):
    counts=[sum(1 for c in p.replace('▁','').lower() if c.isalpha() and c not in 'ьъ') for p in pieces]
    total=sum(counts)
    if total<=0:return [' '.join(phones)]*len(pieces)
    out=[];pos=0
    for j,c in enumerate(counts):
        end=len(phones) if j+1==len(counts) else int(round((sum(counts[:j+1])*len(phones))/total))
        end=max(pos+1,end) if pos<len(phones) else pos;end=min(end,len(phones))
        out.append(' '.join(phones[pos:end]).casefold());pos=end
    return out

def map_units(norm_text,pieces,entries):
    groups=piece_groups(pieces);words=norm_text.split()
    orth=[''.join(p.replace('▁','') for p in pieces[a:b]).casefold() for a,b in groups]
    if len(groups)!=len(words) or any(a!=b for a,b in zip(orth,words)):
        raise ValueError('piece/word mismatch '+repr((orth[:5],words[:5])))
    units=['']*len(pieces);is_start=[False]*len(pieces);is_end=[False]*len(pieces)
    for wi,(a,b) in enumerate(groups):
        if words[wi] not in entries:
            is_start[a]=True;is_end[b-1]=True
            continue
        z=allocate(entries[words[wi]],pieces[a:b])
        units[a:b]=z;is_start[a]=True;is_end[b-1]=True
    return units,is_start,is_end

def context_keys(units,is_start,is_end):
    out=[]
    for i,u in enumerate(units):
        left='<w>' if is_start[i] else units[i-1]
        right='</w>' if is_end[i] else units[i+1]
        out.append(left+'|'+u+'|'+right)
    return out

def main():
    trace=Path('/tmp/tiny-fleurs-teacher-traces/beam1/train')
    rows=[json.loads(x) for x in open(trace/'index.jsonl')]
    entries=load_entries();units={};units_ci={};used=[];missing=[]
    for r in rows:
        fp=Path(r['prefix']+'.final.json')
        if not fp.exists():missing.append((r['id'],'no-final'));continue
        x=json.load(open(fp));ev=[z for z in x.get('forced_events',[]) if not z.get('blank')]
        pieces=[z.get('piece','') for z in ev]
        try:unames,st,en=map_units(r['normalized_text'],pieces,entries)
        except Exception as e:missing.append((r['id'],str(e)));continue
        pcm=readwav(r['path']);base,a,b=B.uv_detail(pcm,feature_mode='cep')
        tok,blk,T=B.curves(x);segs=B.segment_activation(tok,x.get('forced_events') or [],'activation-center')
        if len(segs)!=len(pieces):missing.append((r['id'],'segments'));continue
        keys=context_keys(unames,st,en);rowsegs=[]
        for u,aout,bout in segs:
            fa=int(round(aout*4-14-a));fb=int(round(bout*4-14-a))
            fa=max(0,min(len(base)-1,fa));fb=max(fa+1,min(len(base),fb))
            seg=B.with_delta(base[fa:fb],'cep')
            if len(seg)>=2 and keys[u].split("|")[1]:
                item={'frames':seg,'row':r['id'],'piece':pieces[u],'token_id':ev[u]['id'],'encoder_interval':[aout,bout],'feature_interval':[fa,fb]}
                units.setdefault(keys[u],[]).append(item)
                units_ci.setdefault(keys[u].split("|")[1],[]).append(item)
                rowsegs.append((keys[u],fa,fb))
        used.append({'id':r['id'],'speaker_id':r['speaker_id'],'pieces':len(pieces),'segments':rowsegs,'forced_score':x.get('forced_score')})
    protos=B.build_prototypes(units,3)
    protos_ci=B.build_prototypes(units_ci,3)
    out={'format':'tiny-fleurs-phone-prototypes-v1','license':'CC-BY-4.0','teacher':'offline instrumented TinyASR forced alignment only; no runtime dependency','unit_space':'mfa-phone-groups-word-aware-tri','feature':'uv cepstrum13 no delta; selective lifter applied later if desired','units':{k:{'count':v['count'],'frames':v['frames'].round(6).tolist(),'variants':[z.round(6).tolist() for z in v.get('variants',[v['frames']])],'members':v['members']} for k,v in protos.items()},'units_context_independent':{k:{'count':v['count'],'frames':v['frames'].round(6).tolist(),'variants':[z.round(6).tolist() for z in v.get('variants',[v['frames']])],'members':v['members']} for k,v in protos_ci.items()},'provenance':{'trace_index':str(trace/'index.jsonl'),'rows_used':len(used),'rows_missing':missing,'mfa_source_sha256':hashlib.sha256(DIC.read_bytes()).hexdigest(),'mfa_license':'CC-BY-4.0','fleurs_license':'CC-BY-4.0','used':used}}
    path=ROOT/'research/rules-blood/artifacts/fleurs-phone-prototypes.json';path.write_text(json.dumps(out,ensure_ascii=False,separators=(',',':')))
    print(json.dumps({'out':str(path),'rows':len(used),'missing':len(missing),'units':len(protos),'units_ci':len(protos_ci),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size,'top_units':sorted((k,v['count']) for k,v in protos.items())[:0]},ensure_ascii=False))
if __name__=='__main__':main()
