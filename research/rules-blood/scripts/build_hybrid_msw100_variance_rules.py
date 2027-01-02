#!/usr/bin/env python3
"""Build the 100-word validation-frozen variance-weighted hybrid rules artifact.

Offline induction only. Speech templates are explicit causal-EMA DTW rules;
teacher templates are explicit compositional phone-group templates induced from
offline TinyASR forced-alignment traces. Diagonal variance arrays are empirical
train-aligned acoustic dispersion constraints, not neural weights. Runtime uses
only the generated JSON artifact.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).parent))
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
import build_msw_teacher_rules as TM
import build_teacher_rules as B
from build_rule_artifacts import dba,dtw_path,readwav
from numba import njit,prange
OUT=ROOT/'research/rules-blood'

def speech_feature(row,mean,scales,alpha):
    """Exact runtime ordering: trim, EMA cepstra, avg2, normalized energy/ZCR, backward delta."""
    z=C.trimmed(row)
    c=z[:,:13].astype(float).copy();m=mean.copy();base=np.empty_like(c)
    for i in range(len(c)):
        m=(1.0-alpha)*m+alpha*c[i]
        base[i]=(c[i]-m)/scales
    base=base*SM.W
    ee=z[:,13].astype(float);zc=z[:,14].astype(float)
    n=(len(base)//2)*2
    base=base[:n].reshape(n//2,2,13).mean(1)
    ee=ee[:n].reshape(n//2,2).mean(1);zc=zc[:n].reshape(n//2,2).mean(1)
    ee=(ee-ee.mean())/(ee.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
    out=np.concatenate([base,.5*ee[:,None],.5*zc[:,None]],axis=1)
    d=np.zeros_like(out[:,:13]);d[1:]=out[1:,:13]-out[:-1,:13]
    return np.concatenate([out,d],axis=1)

def template_variance(feats,ids,center):
    acc=np.zeros_like(center);cnt=np.zeros(len(center))+1e-9
    for i in ids:
        pi,pj,_=dtw_path(feats[i],center)
        for a,b in zip(pi,pj):
            acc[b]+=(feats[i][a]-center[b])**2;cnt[b]+=1
    return acc/cnt[:,None]

@njit(cache=True)
def dtw_weighted_one(a,b,var,floor,band):
    n=len(a);m=len(b);d=a.shape[1];inf=1e100;cost=np.full((n+1,m+1),inf);cost[0,0]=0.0
    for i in range(1,n+1):
        center=(i*m)//n;lo=center-band;hi=center+band+1
        if band<=0:lo=1;hi=m
        if lo<1:lo=1
        if hi>m:hi=m
        for j in range(lo,hi+1):
            c=0.0
            for k in range(d):
                z=a[i-1,k]-b[j-1,k];c+=z*z/(var[j-1,k]+floor)
            c/=d
            best=cost[i-1,j]
            if cost[i,j-1]<best:best=cost[i,j-1]
            if cost[i-1,j-1]<best:best=cost[i-1,j-1]
            cost[i,j]=best+c
    return cost[n,m]/(n+m)

@njit(parallel=True,cache=True)
def eval_weighted(X,Xl,T,Tl,V,floor,band):
    out=np.empty((len(Xl),len(Tl)))
    for ii in prange(len(Xl)):
        a=X[ii,:Xl[ii]]
        for j in range(len(Tl)):
            out[ii,j]=dtw_weighted_one(a,T[j,:Tl[j]],V[j,:Tl[j]],floor,band)
    return out

def packfixed(xs,maxlen):
    lens=np.array([min(len(x),maxlen) for x in xs]);m=max(lens);d=xs[0].shape[1];arr=np.zeros((len(xs),m,d))
    for i,x in enumerate(xs):arr[i,:len(x)]=x[:len(x)]
    return arr,lens

def zrows(S):
    return (S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9)

def scan_reject(Z,labs,true):
    bestidx=np.argmin(Z,1);correct=np.array([labs[j]==true[i] for i,j in enumerate(bestidx)])
    dist=Z[np.arange(len(true)),bestidx]
    sortedZ=np.sort(Z,axis=1);margin=sortedZ[:,1]-sortedZ[:,0]
    best=None
    for md in np.quantile(dist,np.linspace(.3,1.0,121)):
        for mm in np.quantile(margin,np.linspace(0,.8,121)):
            acc=dist<=md;acc&=margin>=mm
            cov=acc.mean();ca=(correct&acc).mean();fa=((~correct)&acc).sum()/max(1,acc.sum())
            key=(ca if cov>=.85 and fa<.05 else -1,cov,-fa)
            if best is None or key>best[0]:best=(key,float(md),float(mm),{'coverage':float(cov),'accepted_correct_all':float(ca),'false_accept_rate_of_accepted':float(fa),'raw_accuracy':float(correct.mean())})
    return best

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',default=str(OUT/'data/msw-ru-100-train80-manifest.jsonl'))
    ap.add_argument('--teacher-artifact',default='/tmp/rules-msw100-train80-teacher-compositional.json')
    ap.add_argument('--out',default=str(OUT/'artifacts/rules-msw100-train80-hybrid-variance.json'))
    ap.add_argument('--eval-out',default=str(OUT/'results/msw100-train80-hybrid-variance-validation.json'))
    ap.add_argument('--teacher-weight',type=float,default=.2)
    a=ap.parse_args();t0=time.time();B.uv_detail=TM.uv_detail_loose_energy
    rows=SM.load_rows(a.manifest);labels=sorted(set(x['label'] for x in rows))
    mean,scales=C.pooled_stats(rows);alpha=.05
    print(json.dumps({'stage':'features-start','rows':len(rows)}),flush=True)
    speech_feats=[speech_feature(x,mean,scales,alpha) for x in rows]
    teacher_feats=[B.with_delta(B.uv_detail(readwav(x['path']),'uv','cep-energy')[0],'cep-energy') for x in rows]
    print(json.dumps({'stage':'features-done','seconds':time.time()-t0}),flush=True)
    speech_templates=[];speech_vars=[]
    for lab in labels:
        ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
        cen=dba([speech_feats[i] for i in ids],iters=4)
        var=template_variance(speech_feats,ids,cen)
        speech_templates.append({'label':lab,'source':'msw100-train80-ema-causal-energy-zcr-dba-variance','sources':[rows[i]['id'] for i in ids],'frames':cen,'variance':var})
        speech_vars.append(var)
    teacher_art=json.load(open(a.teacher_artifact))
    teacher_templates=[];teacher_vars=[]
    for z in teacher_art['lexicon']:
        lab=z['label'];cen=np.array(z['frames'],float)
        ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
        var=template_variance(teacher_feats,ids,cen)
        teacher_templates.append({'label':lab,'source':'teacher-guided-context-phone-composite-acf22-variance','sources':['offline instrumented TinyASR forced TDT alignment','MLCommons MSW Russian train exact-speaker disjoint rows'],'frames':cen,'variance':var})
        teacher_vars.append(var)
    print(json.dumps({'stage':'templates-done','seconds':time.time()-t0}),flush=True)
    validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=[rows[i]['label'] for i in validx]
    Xs,Xsl=packfixed([speech_feats[i] for i in validx],120);Ts,Tsl=packfixed([x['frames'] for x in speech_templates],120);Vs,_=packfixed(speech_vars,120)
    Xt,Xtl=packfixed([teacher_feats[i] for i in validx],180);Tt,Ttl=packfixed([x['frames'] for x in teacher_templates],180);Vt,_=packfixed(teacher_vars,180)
    Ss=eval_weighted(Xs,Xsl,Ts,Tsl,Vs,.3,8);St=eval_weighted(Xt,Xtl,Tt,Ttl,Vt,.7,0)
    Z=(1-a.teacher_weight)*zrows(Ss)+a.teacher_weight*zrows(St)
    pred=np.argmin(Z,1);raw=sum(true[i]==labels[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labels[x] for x in np.argsort(Z[i])[:5]] for i in range(len(true)))/len(true)
    best=scan_reject(Z,labels,true)
    print(json.dumps({'stage':'validation-done','raw':raw,'top5':top5,'reject_scan':best[3],'seconds':time.time()-t0}),flush=True)
    def clean_templates(xs):
        out=[]
        for x in xs:
            y=dict(x);y['frames']=x['frames'].round(6).tolist();y['variance']=x['variance'].round(6).tolist();out.append(y)
        return out
    artifact={
      'format':'tiny-rules-v1','mode':'dtw-hybrid-zscore','license':'CC-BY-4.0',
      'attribution':'Explicit 100-word hybrid finite-lexicon DTW runtime: 0.8 causal speech-only whole-word variance-weighted rules + 0.2 teacher-guided compositional phone-composite variance-weighted rules. Telegram TinyASR en-ru-uk.tzf was used only as isolated offline forced-alignment teacher; no weights, neural inference, ML/LLM runtime, teacher call, network or external API exist in this runtime artifact. MLCommons MSW Russian v1.0 CC-BY-4.0; MFA pronunciation data CC-BY-4.0.',
      'frontend':'speech: mfcc13 selective lifter causal EMA fixed train scales avg2 normalized energy/ZCR backward-delta; teacher: mfcc13 selective lifter UV energy/ZCR avg1 no-delta; explicit FFT 25ms/10ms; diagonal per-template variance constraints floor speech=0.3 teacher=0.7',
      'feature_weights':[float(x) for x in SM.W],'feature_weighting':'cepstral-blocks',
      'frontend_trim_rel':.005,'frontend_trim_pad_frames':6,'frontend_average_frames':2,'frontend_delta':True,'frontend_energy_zcr':True,'frontend_normalization':'ema-causal','frontend_backward_delta':True,'frontend_ema_alpha':alpha,'frontend_train_mean':[float(x) for x in mean],'frontend_train_scales':[float(x) for x in scales],
      'teacher_trim_rel':.02,'teacher_trim_pad_frames':6,'teacher_average_frames':1,'teacher_delta':False,'teacher_energy_zcr':True,
      'hybrid_teacher_weight':a.teacher_weight,'teacher_dtw_band':0,'speech_variance_floor':.3,'teacher_variance_floor':.7,
      'dtw_band':8,'tempo_cascade_threshold':0.0,
      'partial_interval_ms':160,'partial_speech_only':True,'partial_max_distance':4.0,'partial_min_margin':.05,'max_duration_ratio':1.7,'stable_repeat_margin':.3,'stable_partial_enabled':False,'stable_single_margin':1.0,'stable_min_completion':.6,'stable_max_distance':-.5,
      'labels':[{'id':x,'text':x,'phonemes':[]} for x in labels],
      'templates':clean_templates(speech_templates),'teacher_templates':clean_templates(teacher_templates),
      'reject':{'max_distance':best[1],'min_margin':best[2]},
      'validation_selection':{
        'hybrid_rule':'row-wise z-normalized variance-weighted DTW label scores; combined=(1-w)*speech+w*teacher; w=0.2 selected on exact-speaker validation only',
        'variance':'diagonal empirical per-template variance from unweighted DTW alignment of exact-speaker train rows; floor swept validation only; no log-determinant term in whole-word DTW',
        'teacher_method':'activation-center-flux offset -22 frames, tri-context MFA phone groups, one DBA prototype per unit; selected on validation only',
        'validation_raw_accuracy':float(raw),'validation_top5_truth_coverage':float(top5),'validation_reject_scan':best[3],
        'heldout_policy':'artifact frozen before any 100-word hybrid heldout evaluation; no heldout-selected parameter'
      },
      'provenance':{
        'manifest':a.manifest,'manifest_sha256':hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),
        'teacher_extraction_artifact':a.teacher_artifact,'teacher_extraction_artifact_sha256':hashlib.sha256(Path(a.teacher_artifact).read_bytes()).hexdigest(),
        'teacher_trace_dir':teacher_art.get('provenance',{}).get('trace_dir','')+' (offline local research traces; not needed at runtime)',
        'teacher_trace_index_sha256':teacher_art.get('provenance',{}).get('trace_index_sha256',''),
        'model_sha256':teacher_art.get('provenance',{}).get('model_sha256','78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69'),
        'speaker_split':'custom exact hashed speaker-disjoint train/validation/heldout; zero speaker overlap; validation/heldout row IDs unchanged across train-scaling manifests'
      }}
    out=Path(a.out);out.write_text(json.dumps(artifact,ensure_ascii=False,separators=(',',':')))
    result={'artifact':str(out),'artifact_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'artifact_bytes':out.stat().st_size,'seconds':time.time()-t0,'validation':{'raw_accuracy':float(raw),'top5_truth_coverage':float(top5),'reject_scan':best[3],'max_distance':best[1],'min_margin':best[2]},'speech_validation_accuracy':float(sum(true[i]==labels[j] for i,j in enumerate(np.argmin(Ss,1)))/len(true)),'teacher_validation_accuracy':float(sum(true[i]==labels[j] for i,j in enumerate(np.argmin(St,1)))/len(true))}
    Path(a.eval_out).write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
