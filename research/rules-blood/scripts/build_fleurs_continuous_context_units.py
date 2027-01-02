#!/usr/bin/env python3
"""Extract teacher-aligned continuous-speech boundary/context phone-group units.

Offline research-only extraction from licensed FLEURS Russian train rows. Keys distinguish
word-internal context from cross-word continuous context (`<c>`) and sentence boundaries
(`<s>`/`</s>`). The output is evidence for explicit symbolic boundary scoring; it is not a
neural model or runtime dependency.
"""
import hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import build_teacher_rules as B
import build_msw_teacher_rules as TM
from build_rule_artifacts import readwav
from build_fleurs_phone_rules import load_entries,piece_groups,allocate
from build_segmental_verifier_artifact import resample,extract_segmental

def map_sentence_units(norm_text,pieces,entries):
    groups=piece_groups(pieces);words=norm_text.split()
    orth=[''.join(p.replace('▁','') for p in pieces[a:b]).casefold() for a,b in groups]
    if len(groups)!=len(words) or any(a!=b for a,b in zip(orth,words)):
        raise ValueError('piece/word mismatch')
    units=['']*len(pieces);word_index=[0]*len(pieces)
    for wi,(a,b) in enumerate(groups):
        if words[wi] not in entries:
            z=['']*(b-a)
        else:
            z=allocate(entries[words[wi]],pieces[a:b])
        units[a:b]=z
        for j in range(a,b):word_index[j]=wi
    return units,word_index,len(words)

def flux_refine(base,segs,a,offset=-22.0):
    flux=np.zeros(len(base))
    if len(base)>2:
        d=base[2:]-base[:-2]
        flux[1:-1]=np.sqrt((d*d).sum(axis=1))
    refined=[]
    for bi in range(1,len(segs)):
        shared=segs[bi-1][2]
        est=int(round(shared*4+offset-a))
        lo=max(2 if not refined else refined[-1]+2,est-5);hi=min(len(base)-2,est+5)
        q=max(range(lo,hi+1),key=lambda z:flux[z]) if hi>=lo else max(1,min(len(base)-1,est))
        refined.append(q)
    out=[]
    for u in range(len(segs)):
        start=0 if u==0 else refined[u-1]
        end=len(base) if u+1==len(segs) else refined[u]
        out.append((u,start,end))
    return out

def extract_units(trace_dir):
    rows=[json.loads(x) for x in open(Path(trace_dir)/'index.jsonl')]
    entries=load_entries();units={};used=[];missing=[]
    for r in rows:
        fp=Path(r['prefix']+'.final.json')
        if not fp.exists():missing.append((r['id'],'no-final'));continue
        x=json.load(open(fp));ev=[z for z in x.get('forced_events',[]) if not z.get('blank')]
        pieces=[z.get('piece','') for z in ev]
        try:unames,widx,nwords=map_sentence_units(r['normalized_text'],pieces,entries)
        except Exception as e:missing.append((r['id'],str(e)));continue
        pcm=readwav(r['path']);base,a,b=TM.uv_detail_loose_energy(pcm)
        tok,blk,T=B.curves(x)
        segs0=B.segment_activation(tok,x.get('forced_events') or [],'activation-center')
        if len(segs0)!=len(pieces):missing.append((r['id'],'segments'));continue
        segs=flux_refine(base,segs0,a)
        rowsegs=[]
        for u,fa,fb in segs:
            if fb-fa<2:continue
            wi=widx[u]
            if u>0 and widx[u-1]==wi:left=unames[u-1].casefold()
            else:left='<s>' if wi==0 else '<c>'
            if u+1<len(unames) and widx[u+1]==wi:right=unames[u+1].casefold()
            else:right='</s>' if wi+1==nwords else '<c>'
            if not unames[u]:continue
            key=left+'|'+unames[u].casefold()+'|'+right
            seg=base[fa:fb]
            item={'frames':seg,'row':r['id'],'piece':pieces[u],'token_id':ev[u]['id'],'feature_interval':[fa,fb],'word_index':wi}
            units.setdefault(key,[]).append(item);rowsegs.append((key,fa,fb))
        used.append({'id':r['id'],'speaker_id':r['speaker_id'],'pieces':len(pieces),'segments':rowsegs,'forced_score':x.get('forced_score')})
    return units,used,missing

def continuous_variant(key):
    left,mid,right=key.split('|',2)
    if left=='<w>':left='<c>'
    if right=='</w>':right='<c>'
    return left+'|'+mid+'|'+right

def main():
    trace=ROOT/'scripts'
    trace_dir='/tmp/tiny-fleurs-teacher-traces/beam1/train'
    units,used,missing=extract_units(trace_dir)
    keys=sorted(units)
    proto={}
    for key in keys:
        xs=units[key]
        arr=np.mean(np.stack([resample(z['frames']) for z in xs]),axis=0)
        lens=np.array([len(z['frames']) for z in xs],float)
        proto[key]={'count':len(xs),'frames':np.round(arr,6).tolist(),'duration_mean':float(lens.mean()),'duration_std':float(lens.std()+1.0),'members':[{'row':z['row'],'piece':z['piece'],'token_id':z['token_id'],'feature_interval':z['feature_interval'],'word_index':z['word_index']} for z in xs]}
    # Recover the exact isolated MSW tri-context key sequences, then construct their
    # cross-word continuous counterparts. This keeps the lexicon aligned with the runtime artifact.
    msw_keys,protos,dm,ds,labelseq,meta=extract_segmental(ROOT/'data/msw-ru-distinct50-d3-train80-manifest.jsonl',ROOT/'data/ru-mfa-pronunciation-msw100.json','/tmp/msw-teacher-traces-distinct50-train80/beam1/train80')
    embedded={};coverage={}
    for lab,seq in sorted(labelseq.items()):
        isokeys=[msw_keys[i] for i in seq]
        ckeys=[continuous_variant(k) for k in isokeys]
        embedded[lab]=ckeys
        coverage[lab]={'units':len(ckeys),'present':sum(k in proto for k in ckeys),'missing':[k for k in ckeys if k not in proto]}
    out={'format':'tiny-fleurs-continuous-context-units-v1','license':'CC-BY-4.0','teacher':'offline instrumented TinyASR forced alignment only; never runtime','feature':'same explicit loose-energy cepstrum/ZCR frontend family as segmental verifier; canonical 8-frame prototypes','units':proto,'embedded_lexicon':embedded,'coverage':coverage,'provenance':{'trace_index':trace_dir+'/index.jsonl','rows_used':len(used),'rows_missing':missing,'used':used,'mfa_sha256':hashlib.sha256(Path('/tmp/russian_mfa.dict').read_bytes()).hexdigest(),'fleurs_license':'CC-BY-4.0','msw_license':'CC-BY-4.0'}}
    path=ROOT/'artifacts/fleurs-continuous-context-units.json'
    path.write_text(json.dumps(out,ensure_ascii=False,separators=(',',':')))
    present=sum(v['present'] for v in coverage.values());total=sum(v['units'] for v in coverage.values())
    print(json.dumps({'out':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size,'rows':len(used),'missing_rows':len(missing),'units':len(proto),'embedded_unit_coverage':present/total,'embedded_present':present,'embedded_total':total,'labels':len(embedded)},ensure_ascii=False))
if __name__=='__main__':main()
