#!/usr/bin/env python3
"""Teacher-guided explicit subword acoustic rule extraction.

Offline research only. Uses instrumented TinyASR forced-alignment curves to segment licensed
speech into tokenizer subword units, then extracts explicit MFCC/DTW prototypes. The output is
not a neural graph: it contains only feature prototypes, tokenizer-unit lexicon entries and
provenance. Runtime recognition must be reimplemented in Pure Blood.
"""
import argparse,hashlib,json,sys,wave
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).parent))
from msc_features import frames_from_pcm,speech_segment,cmvn,CEP
from dtw_numba import dtw_matrix,pack
from build_rule_artifacts import readwav,dba,dba_clusters,label_scores

OUT=ROOT/'research/rules-blood'

def uv_detail(x,normalize_mode='uv',feature_mode='cep-delta',trim_rel=0.08,trim_pad=3):
    raw=frames_from_pcm(x)
    tr,a,b=speech_segment(raw,rel=trim_rel,pad=trim_pad)
    z=cmvn(tr)[:,:CEP]
    if normalize_mode=='uv':
        sd=z.std(axis=0)+1e-6
        base=z/sd
    elif normalize_mode=='cmvn':base=z
    else:base=tr[:,:CEP]
    if feature_mode=='cep-energy':
        w=np.array([1.0]*5+[0.55]*8)
        cep=base[:,:13]*w
        e=tr[:,CEP].astype(float);zc=tr[:,CEP+1].astype(float)
        e=(e-e.mean())/(e.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
        base=np.concatenate([cep,(0.5*e)[:,None],(0.5*zc)[:,None]],axis=1)
    return base,a,b

def delta_rows(f):
    out=np.zeros_like(f)
    for i in range(len(f)):out[i]=(f[min(len(f)-1,i+1)]-f[max(0,i-1)])*0.5
    return out

def with_delta(base,feature_mode='cep-delta'):
    if len(base)==0:return np.zeros((0,base.shape[1]*(2 if feature_mode=='cep-delta' else 1)))
    if feature_mode=='cep':return base.copy()
    if feature_mode=='cep-energy':return base.copy()
    if feature_mode=='cep-lifter':
        w=np.array([1.0]*5+[0.55]*8)
        return base[:,:13]*w
    return np.concatenate([base,delta_rows(base)],axis=1)

def curves(x):
    n=x['forced_curve_tokens'];t=x['forced_curve_frames'];states=x.get('forced_curve_states',n+1)
    tok=np.array([np.nan if v is None else v for v in x['forced_curve_token_logps']],dtype=float).reshape(states,t)
    blk=np.array([np.nan if v is None else v for v in x['forced_curve_blank_logps']],dtype=float).reshape(states,t)
    return tok[:n],blk,t

def segment_curve_dp(tok,blk):
    """Contiguous B/T/B/T.../B segmentation in encoder frames using teacher token+blank curves."""
    n=len(tok);T=tok.shape[1];S=2*n+1
    neg=-1e100
    dp=np.full((S+1,T+1),neg);bp=np.full((S+1,T+1,2),-1,dtype=np.int16)
    dp[0,0]=0.0
    # prefix sums per state for O(S T^2), tiny for isolated commands
    pref=[]
    for s in range(S):
        u=s//2
        src=blk[u] if s%2==0 else tok[u]
        c=np.concatenate([[0.0],np.cumsum(np.nan_to_num(src,nan=-20.0))])
        pref.append(c)
    for s in range(S):
        minlen=0 if s%2==0 else 1
        for i in range(T+1):
            if not np.isfinite(dp[s,i]):continue
            # end after this state at j; state s occupies [i,j)
            for j in range(i+minlen,T+1):
                val=dp[s,i]+pref[s][j]-pref[s][i]
                if val>dp[s+1,j]:
                    dp[s+1,j]=val;bp[s+1,j]=[s,i]
    if not np.isfinite(dp[S,T]):return None
    # backtrack state intervals
    intervals=[];s=S;i=T
    while s>0:
        ps,pi=map(int,bp[s,i]);intervals.append((ps,pi,i));s,i=ps,pi
    intervals.reverse()
    out=[]
    for ps,a,b in intervals:
        if ps%2==1:out.append((ps//2,a,b))
    return out,intervals,float(dp[S,T])

def segment_forced(tok,events):
    ev=[e for e in events if not e['blank']]
    out=[];prev=0
    for u,e in enumerate(ev):
        end=int(e['frame'])+1
        out.append((u,prev,end));prev=end
    return out

def segment_activation(tok,events,mode):
    n=len(tok);T=tok.shape[1]
    points=[]
    for u in range(n):
        z=np.nan_to_num(tok[u],nan=-20.0)
        peak=int(np.argmax(z));pv=float(z[peak])
        if mode=='activation-peak':points.append(float(peak))
        elif mode=='activation-center':
            lo=max(0,peak-4);hi=min(T,peak+5);w=np.exp(z[lo:hi]-pv);points.append(float((np.arange(lo,hi)*w).sum()/w.sum()))
        else:
            onset=peak
            while onset>0 and z[onset-1]>=pv-1.0:onset-=1
            points.append(float(onset))
    ev=[e for e in events if not e.get('blank')]
    # boundaries between units; keep monotonic even when a rare curve is noisy
    bounds=[0.0]
    for u in range(1,n):
        if mode in ('activation-peak','activation-center'):
            b=(points[u-1]+points[u])*0.5
        else:
            b=points[u]
        if b<=bounds[-1]+0.5:b=float(ev[u]['frame']) if u<len(ev) else bounds[-1]+1.0
        bounds.append(max(bounds[-1]+1.0,b))
    bounds.append(float(T))
    return [(u,int(round(bounds[u])),int(round(bounds[u+1]))) for u in range(n)]

def norm_teacher_text(s):
    import re
    return re.sub(r'\s+',' ',s.lower().replace('ё','е')).strip(' .!?"')

def teacher_agrees(x):
    text=''.join(z.get('piece','') for z in x.get('tokens',[])).replace('▁',' ')
    return norm_teacher_text(text)==norm_teacher_text(x.get('reference',''))

def phone_groups_for_pieces(text,pieces,pron):
    phones=pron['lexicon'][text]['phones']
    counts=[]
    for piece in pieces:
        orth=piece.replace('▁','')
        counts.append(sum(1 for c in orth.lower() if c.isalpha() and c not in 'ьъ'))
    total=sum(counts)
    if total<=0:return [' '.join(phones)]*len(pieces)
    ends=[]
    acc=0
    for c in counts:
        acc+=c
        ends.append(int(round(acc*len(phones)/total)))
    ends[-1]=len(phones)
    out=[];pos=0
    for end in ends:
        end=max(pos+1,end) if pos<len(phones) else pos
        end=min(end,len(phones))
        out.append(' '.join(phones[pos:end]));pos=end
    while len(out)<len(pieces):out.append(out[-1] if out else '')
    return out

def extract_segments(rows,trace_dir,offset=0,method='curve-dp',delta_mode='segment',unit_context='none',normalize_mode='uv',feature_mode='cep-delta',agreement_filter=False,agreement_weight=1,unit_space='pieces',pron=None,time_scale=1.0):
    byid={x['id']:x for x in rows}
    units={};lex={};used=[];missing=[]
    finals=sorted(Path(trace_dir).glob('*.final.json'))
    for fp in finals:
        x=json.load(open(fp));rid=x['id'].replace('_','/',1) if '/' not in x['id'] else x['id']
        if agreement_filter and not teacher_agrees(x):missing.append(x['id']+':teacher-disagreement');continue
        # Driver writes original row id in index; final id has slash sanitized. Recover by matching suffix.
        matches=[r for r in rows if r['id'].replace('/','_',1)==x['id'] or r['id']==x['id']]
        if not matches:missing.append(x['id']);continue
        r=matches[0]
        pcm=readwav(r['path']);base,a,b=uv_detail(pcm,normalize_mode,feature_mode)
        tok,blk,T=curves(x)
        if method=='curve-dp':
            z=segment_curve_dp(tok,blk)
            if z is None:missing.append(x['id']+':dp');continue
            segs,allint,score=z
        elif method in ('activation-onset','activation-peak','activation-center','activation-center-flux'):
            segs=segment_activation(tok,x.get('forced_events') or [],'activation-center' if method=='activation-center-flux' else method);score=x.get('forced_score')
        elif method=='duration-back':
            ev=[e for e in (x.get('forced_events') or []) if not e.get('blank')]
            segs=[]
            for u,e in enumerate(ev):
                end=int(e['frame'])+1
                start=max(0,end-max(1,int(e.get('duration',1))))
                segs.append((u,start,end))
            score=x.get('forced_score')
        else:
            ev=x.get('forced_events') or []
            segs=segment_forced(tok,ev);score=x.get('forced_score')
        if method=='activation-center-flux':
            # Refine teacher activation-center boundaries with deterministic local spectral flux in the
            # non-neural MFCC feature stream. The teacher supplies the ordered symbolic unit sequence and
            # coarse boundary; DSP only sharpens the boundary, never invokes a learned model.
            flux=np.zeros(len(base))
            if len(base)>2:
                d=base[2:]-base[:-2]
                flux[1:-1]=np.sqrt((d*d).sum(axis=1))
            rawb=[0.0]+[(z[1]+z[2])*2.0 for z in segs[:-1]]+[float('nan')]
            # segs boundaries are output-frame counts; shared boundary is end of unit u/start of next.
            refined=[]
            for bi in range(1,len(segs)):
                shared=segs[bi-1][2]
                est=int(round(shared*4+offset-a))
                lo=max(2 if not refined else refined[-1]+2,est-5);hi=min(len(base)-2,est+5)
                q=max(range(lo,hi+1),key=lambda z:flux[z]) if hi>=lo else max(1,min(len(base)-1,est))
                refined.append(q)
            nsegs=[]
            # convert back into output-boundary-like units by preserving feature positions in a side channel:
            # easiest is direct extraction below, so store scaled pseudo-output boundaries.
            for u in range(len(segs)):
                start_feat=0 if u==0 else refined[u-1]
                end_feat=len(base) if u+1==len(segs) else refined[u]
                # encode feature boundaries in quarter units so downstream conversion approximately inverts them
                nsegs.append((u,(start_feat+a-offset)/4.0,(end_feat+a-offset)/4.0))
            segs=nsegs
        evs=[e for e in x.get('forced_events',[]) if not e.get('blank')]
        if len(evs)!=len(x.get('force_ids',[])):
            # final JSON has no force_ids field on older batches; infer from nonblank events
            pass
        pieces=[e['piece'] for e in evs]
        ids=[e['id'] for e in evs]
        if not pieces or len(pieces)!=len(segs):missing.append(x['id']+':pieces');continue
        unit_names=pieces
        if unit_space=='phones':
            try:unit_names=phone_groups_for_pieces(r['text'],pieces,pron)
            except Exception as exc:missing.append(x['id']+':pronunciation');continue
        lex[r['label']]={'text':r['text'],'ids':ids,'pieces':pieces,'unit_names':unit_names}
        rowsegs=[]
        for u,aout,bout in segs:
            # Output-frame boundary count -> input feature frames at 10 ms (40 ms/output frame), then make trim-relative.
            fa=int(round((aout*4+offset)/time_scale-a));fb=int(round((bout*4+offset)/time_scale-a))
            fa=max(0,min(len(base)-1,fa));fb=max(fa+1,min(len(base),fb))
            key=unit_names[u].casefold()
            if unit_context=='position':key += ':end' if u+1==len(pieces) else (':mid' if u else ':start')
            elif unit_context=='tri':
                left=unit_names[u-1].casefold() if u else '<w>'
                right=unit_names[u+1].casefold() if u+1<len(unit_names) else '</w>'
                key=left+'|'+key+'|'+right
            seg=with_delta(base[fa:fb],feature_mode) if delta_mode=='segment' else with_delta(base,feature_mode)[fa:fb]
            if len(seg)>=2:
                item={'frames':seg,'row':r['id'],'piece':pieces[u],'token_id':ids[u],'encoder_interval':[aout,bout],'feature_interval':[fa,fb]}
                reps=max(1,agreement_weight if teacher_agrees(x) else 1)
                for _ in range(reps):units.setdefault(key,[]).append(item)
                rowsegs.append((key,fa,fb))
        used.append({'id':r['id'],'label':r['label'],'pieces':pieces,'segments':rowsegs,'score':score,'trim':[int(a),int(b)]})
    return units,lex,used,missing

def build_prototypes(units,clusters=1,max_members_per_unit=None):
    protos={}
    for key,xs in sorted(units.items()):
        if max_members_per_unit is not None and len(xs)>max_members_per_unit:
            xs=xs[:max_members_per_unit]
        seqs=[z['frames'] for z in xs]
        members=[{'row':z['row'],'piece':z['piece'],'token_id':z['token_id'],'encoder_interval':z['encoder_interval']} for z in xs]
        if clusters<=1:
            cen=dba(seqs,iters=4) if len(seqs)>1 else seqs[0].copy()
            protos[key]={'frames':cen,'count':len(seqs),'members':members,'variants':[cen]}
        else:
            cl=dba_clusters(seqs,clusters,iters=3)
            variants=[c for c,m in cl]
            protos[key]={'frames':variants[0],'count':len(seqs),'members':members,'variants':variants,'cluster_sizes':[len(m) for c,m in cl]}
    return protos

def compose_lexicon(lex,protos,max_combinations=1,unit_context='none'):
    out=[]
    missing={}
    for lab,x in sorted(lex.items()):
        keys=[p.casefold() for p in x.get('unit_names',x['pieces'])]
        if unit_context=='position':keys=[k+(':end' if ui+1==len(keys) else (':mid' if ui else ':start')) for ui,k in enumerate(keys)]
        elif unit_context=='tri':keys=[(keys[ui-1] if ui else '<w>')+'|'+keys[ui]+'|'+(keys[ui+1] if ui+1<len(keys) else '</w>') for ui in range(len(keys))]
        if all(k in protos for k in keys):
            import itertools
            variant_lists=[protos[k].get('variants',[protos[k]['frames']]) for k in keys]
            combos=list(itertools.product(*variant_lists))[:max_combinations]
            for ci,combo in enumerate(combos):
                frames=np.concatenate(combo,axis=0)
                out.append({'label':lab,'text':x['text'],'ids':x['ids'],'pieces':x['pieces'],'frames':frames,'unit_keys':keys,'variant':ci})
        else:missing[lab]=[k for k in keys if k not in protos]
    return out,missing

def evaluate(rows,templates,split,normalize_mode='uv',feature_mode='cep-delta'):
    ids=[i for i,x in enumerate(rows) if x['split']==split]
    feats=[]
    for i in ids:feats.append(with_delta(uv_detail(readwav(rows[i]['path']),normalize_mode,feature_mode)[0],feature_mode))
    X,L=pack(feats);T,TL=pack([x['frames'] for x in templates],maxlen=160)
    D=dtw_matrix(X,L,T,TL)
    labs,S=label_scores(D,list(range(len(templates))),[x['label'] for x in templates])
    order=np.argsort(S,axis=1);out=[]
    for k,i in enumerate(ids):
        bi=order[k,0];si=order[k,1] if S.shape[1]>1 else bi
        out.append({'id':rows[i]['id'],'true':rows[i]['label'],'pred':labs[bi],'correct':rows[i]['label']==labs[bi],'distance':float(S[k,bi]),'margin':float(S[k,si]-S[k,bi])})
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--traces',required=True);ap.add_argument('--out',required=True);ap.add_argument('--offset',type=float,default=0.0);ap.add_argument('--method',default='curve-dp');ap.add_argument('--evaluate',action='store_true');ap.add_argument('--eval-prefix',default='');ap.add_argument('--delta-mode',default='segment',choices=['segment','context']);ap.add_argument('--clusters',type=int,default=1);ap.add_argument('--combinations',type=int,default=1);ap.add_argument('--unit-context',default='none',choices=['none','position','tri']);ap.add_argument('--normalize-mode',default='uv',choices=['uv','cmvn','raw']);ap.add_argument('--feature-mode',default='cep-delta',choices=['cep-delta','cep','cep-lifter','cep-energy']);ap.add_argument('--agreement-filter',action='store_true');ap.add_argument('--agreement-weight',type=int,default=1);ap.add_argument('--unit-space',default='pieces',choices=['pieces','phones']);ap.add_argument('--pronunciation',default=str(OUT/'data/ru-mfa-pronunciation-35.json'))
    args=ap.parse_args()
    rows=[json.loads(x) for x in open(OUT/'data/msc-ru-manifest.jsonl')]
    pron=json.load(open(args.pronunciation)) if args.unit_space=='phones' else None
    train=[x for x in rows if x['split']=='train']
    units,lex,used,missing=extract_segments(train,args.traces,args.offset,args.method,getattr(args,'delta_mode','segment'),args.unit_context,args.normalize_mode,args.feature_mode,args.agreement_filter,args.agreement_weight,args.unit_space,pron)
    protos=build_prototypes(units,args.clusters)
    templates,missing_units=compose_lexicon(lex,protos,args.combinations,args.unit_context)
    art={'format':'tiny-teacher-subword-dtw-v1','license':'CC-BY-4.0','teacher':'Telegram TinyASR en-ru-uk.tzf offline instrumentation only; no teacher needed at runtime','method':args.method,'delta_mode':getattr(args,'delta_mode','segment'),'feature_mode':getattr(args,'feature_mode','cep-delta'),'normalize_mode':getattr(args,'normalize_mode','uv'),'unit_space':args.unit_space,'feature_offset_frames':args.offset,'units':{k:{'count':v['count'],'frames':v['frames'].round(6).tolist(),'members':v['members']} for k,v in protos.items()},'lexicon':[{k:(v[k] if k!='frames' else v[k].round(6).tolist()) for k in v} for v in templates],'provenance':{'trace_dir':str(args.traces),'msc_manifest_sha256':hashlib.sha256((OUT/'data/msc-ru-manifest.jsonl').read_bytes()).hexdigest(),'used_rows':used,'missing':missing,'missing_units':missing_units}}
    Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(art,ensure_ascii=False,separators=(',',':')))
    summ={'units':len(protos),'lexicon':len(templates),'missing_lexicon':len(missing_units),'used_rows':len(used),'missing_rows':len(missing),'artifact_sha256':hashlib.sha256(Path(args.out).read_bytes()).hexdigest()}
    if args.evaluate:
        evals={}
        for split in ['validation','heldout']:
            ev=evaluate(rows,templates,split,args.normalize_mode,args.feature_mode)
            if args.eval_prefix:
                ep=Path(args.eval_prefix+f'-{split}.jsonl');ep.parent.mkdir(parents=True,exist_ok=True)
                ep.write_text(''.join(json.dumps(z,ensure_ascii=False)+'\n' for z in ev))
            evals[split]={'rows':len(ev),'raw_top1':sum(x['correct'] for x in ev)/len(ev),'correct':sum(x['correct'] for x in ev),'mean_margin':float(np.mean([x['margin'] for x in ev]))}
        summ['evaluation']=evals
    print(json.dumps(summ,ensure_ascii=False))
if __name__=='__main__':main()
