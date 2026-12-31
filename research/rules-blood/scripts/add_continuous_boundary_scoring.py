#!/usr/bin/env python3
"""Merge continuous-speech boundary/backoff units into a Pure Blood rules artifact."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from build_segmental_verifier_artifact import extract_segmental

def aggregate(items):
    # Items are canonical same-length prototypes; count-weighted averaging is therefore exact
    # for the canonical prototype mean. Duration statistics are count-weighted backoff estimates.
    n=sum(v['count'] for v in items)
    frames=sum(np.array(v['frames'],float)*v['count'] for v in items)/n
    dm=sum(v['duration_mean']*v['count'] for v in items)/n
    var=sum((v['duration_std']**2+(v['duration_mean']-dm)**2)*v['count'] for v in items)/n
    return {'frames':np.round(frames,6).tolist(),'duration_mean':float(dm),'duration_std':float(max(1.0,var**0.5)),'count':n}

def parts(key):return key.split('|',2)
def backoff_candidates(key,units):
    l,m,r=parts(key)
    exact=units.get(key)
    if exact:return [exact],'exact'
    cand=[]
    if l=='<c>':cand += [v for k,v in units.items() if k.startswith('<c>|'+m+'|')]
    if r=='<c>':cand += [v for k,v in units.items() if ('|'+m+'|<c>') in k]
    # Deduplicate object identities by count+frames shape is unnecessary; overlaps are acceptable
    # as a backoff estimate, but exact duplicate keys can occur when both edges match.
    if cand:return cand,'edge-backoff'
    center=[v for k,v in units.items() if parts(k)[1]==m]
    if center:return center,'context-independent'
    return [],'missing'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',required=True);ap.add_argument('--continuous',default=str(ROOT/'artifacts/fleurs-continuous-context-units.json'));ap.add_argument('--manifest',default=str(ROOT/'data/msw-ru-distinct50-d3-train80-manifest.jsonl'));ap.add_argument('--pron',default=str(ROOT/'data/ru-mfa-pronunciation-msw100.json'));ap.add_argument('--traces',default='/tmp/msw-teacher-traces-distinct50-train80/beam1/train80');ap.add_argument('--out',required=True);a=ap.parse_args()
    base=json.load(open(a.base));cont=json.load(open(a.continuous));units=cont['units']
    msw_keys,protos,dm,ds,labelseq,meta=extract_segmental(a.manifest,a.pron,a.traces)
    # Aggregates are cached by key. Missing continuous centers fall back to the isolated unit,
    # which adds no boundary evidence for that unit but keeps the finite-state chain complete.
    resolved={};fallbacks={};isolated_by_key={k:{'frames':protos[i].tolist(),'duration_mean':dm[i],'duration_std':ds[i],'count':1} for i,k in enumerate(msw_keys)}
    outunits=[];outindex={}
    labels=[x['id'] for x in base['labels']]
    lex=[];coverage=[]
    for lab in labels:
        seq=[]
        for ki in labelseq[lab]:
            key=msw_keys[ki]
            l,m,r=parts(key)
            ck=('<c>' if l=='<w>' else l)+'|'+m+('|<'+'c>' if False else '|'+('<c>' if r=='</w>' else r))
            # parts join above is deliberately explicit below to avoid ambiguity in separators.
            ck=('<c>' if l=='<w>' else l)+'|'+m+'|'+('<c>' if r=='</w>' else r)
            if ck not in resolved:
                cand,mode=backoff_candidates(ck,units)
                if not cand and key in isolated_by_key:
                    cand=[isolated_by_key[key]];mode='isolated-fallback'
                if not cand:raise SystemExit('no continuous or isolated unit for '+ck)
                resolved[ck]=aggregate(cand);fallbacks[ck]=mode
            if ck not in outindex:
                outindex[ck]=len(outunits);outunits.append(resolved[ck])
            seq.append(outindex[ck])
        lex.append(seq)
        modes=[fallbacks[('<c>' if parts(msw_keys[ki])[0]=='<w>' else parts(msw_keys[ki])[0])+'|'+parts(msw_keys[ki])[1]+'|'+('<c>' if parts(msw_keys[ki])[2]=='</w>' else parts(msw_keys[ki])[2])] for ki in labelseq[lab]]
        coverage.append({'label':lab,'units':len(seq),'exact':modes.count('exact'),'edge_backoff':modes.count('edge-backoff'),'context_independent':modes.count('context-independent'),'isolated_fallback':modes.count('isolated-fallback')})
    base['segmental_unit_keys']=msw_keys
    base['continuous_units']=[{'frames':u['frames'],'duration_mean':u['duration_mean'],'duration_std':u['duration_std']} for u in outunits]
    base['continuous_unit_keys']=list(outindex.keys())
    base['continuous_lexicon']=lex
    base.setdefault('provenance',{})['continuous_boundary_units']={'source_artifact':a.continuous,'source_sha256':hashlib.sha256(Path(a.continuous).read_bytes()).hexdigest(),'unit_keys':list(outindex.keys()),'fallbacks':fallbacks,'coverage':coverage,'rule':'continuous cross-word context score competes with isolated word-boundary score; backoff exact -> edge -> context-independent -> isolated'}
    Path(a.out).write_text(json.dumps(base,ensure_ascii=False,separators=(',',':')))
    print(json.dumps({'out':a.out,'sha256':hashlib.sha256(Path(a.out).read_bytes()).hexdigest(),'bytes':Path(a.out).stat().st_size,'continuous_units':len(outunits),'labels':len(lex),'exact_modes':sum(x['exact'] for x in coverage),'edge_modes':sum(x['edge_backoff'] for x in coverage),'ci_modes':sum(x['context_independent'] for x in coverage),'isolated_modes':sum(x['isolated_fallback'] for x in coverage)},ensure_ascii=False))
if __name__=='__main__':main()
