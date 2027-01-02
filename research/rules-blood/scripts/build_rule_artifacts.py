#!/usr/bin/env python3
"""Reproducible offline induction/evaluation for Tiny Rules Blood.

Teacher TinyASR is not used for this MSC template induction: the acoustic rules here
are extracted from licensed isolated-speech recordings. TinyASR weight analysis is a
separate hypothesis-A artifact. The resulting JSON rules are explicit data, not a
neural network graph and not executable ML runtime code.
"""
import argparse,hashlib,json,random,subprocess,sys,wave
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).parent))
from msc_features import extract,aggregate_features,CEP
from dtw_numba import dtw_matrix,pack
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

OUT=ROOT/'research/rules-blood'
DATA=OUT/'data'
RES=OUT/'results'
ART=OUT/'artifacts'

def readwav(p):
    with wave.open(p,'rb') as w:return np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float64)/32768.0

def delta_rows(f):
    out=np.zeros_like(f)
    for i in range(len(f)):out[i]=(f[min(len(f)-1,i+1)]-f[max(0,i-1)])*0.5
    return out

def uv_features(x):
    f=extract(x,trim=True,normalize=True)[:,:CEP].copy()
    sd=f.std(axis=0)+1e-6
    f=f/sd
    return np.concatenate([f,delta_rows(f)],axis=1)

def label_scores(D,sel,labels):
    # Convert template distances to best distance per label.
    labs=sorted(set(labels))
    out=np.full((D.shape[0],len(labs)),1e100)
    pos={x:i for i,x in enumerate(labs)}
    for j,l in enumerate(labels):out[:,pos[l]]=np.minimum(out[:,pos[l]],D[:,j])
    return labs,out

from numba import njit

@njit(cache=True)
def dtw_path(a,b):
    n=len(a);m=len(b);d=a.shape[1];inf=1e100
    cost=np.full((n+1,m+1),inf);cost[0,0]=0.0
    for i in range(1,n+1):
        for j in range(1,m+1):
            c=0.0
            for k in range(d):
                z=a[i-1,k]-b[j-1,k];c+=z*z
            best=cost[i-1,j]
            if cost[i,j-1]<best:best=cost[i,j-1]
            if cost[i-1,j-1]<best:best=cost[i-1,j-1]
            cost[i,j]=best+c
    i=n;j=m
    pi=np.empty(n+m,np.int64);pj=np.empty(n+m,np.int64);cnt=0
    while i>0 and j>0:
        pi[cnt]=i-1;pj[cnt]=j-1;cnt+=1
        a0=cost[i-1,j-1];a1=cost[i-1,j];a2=cost[i,j-1]
        if a0<=a1 and a0<=a2:i-=1;j-=1
        elif a1<=a2:i-=1
        else:j-=1
    return pi[:cnt],pj[:cnt],cost[n,m]/(n+m)

def resample_feature(f,n):
    pos=np.linspace(0,len(f)-1,n);lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,len(f)-1);t=pos-lo
    return f[lo]*(1-t[:,None])+f[hi]*t[:,None]

def dba(seqs,length=None,iters=5):
    """Small deterministic DTW barycenter averaging pass for explicit prototype extraction."""
    if length is None:length=int(np.median([len(x) for x in seqs]))
    X,L=pack(seqs);D=dtw_matrix(X,L,X,L);med=seqs[int(np.argmin(D.sum(1)))]
    cen=resample_feature(med,length)
    for _ in range(iters):
        sums=np.zeros_like(cen);cnts=np.zeros(length)+1e-9
        for f in seqs:
            pi,pj,_=dtw_path(f,cen)
            for a,b in zip(pi,pj):sums[b]+=f[a];cnts[b]+=1
        cen=sums/cnts[:,None]
    return cen

def medoids_for(seqs,k):
    X,L=pack(seqs);D=dtw_matrix(X,L,X,L)
    centers=[int(np.argmin(D.sum(1)))];cov=D[centers[0]].copy()
    while len(centers)<min(k,len(seqs)):
        order=np.argsort(-cov);cand=next(int(x) for x in order if int(x) not in centers)
        centers.append(cand);cov=np.minimum(cov,D[cand])
    return centers,D

def dba_clusters(seqs,k,iters=5):
    """One deterministic medoid assignment round followed by DBA; this is deliberately simple and auditable."""
    if len(seqs)<=k:return [(x,[i]) for i,x in enumerate(seqs)]
    centers,D=medoids_for(seqs,k)
    assign=np.argmin(D[:,centers],axis=1)
    out=[]
    for c in range(k):
        members=[i for i in range(len(seqs)) if assign[i]==c]
        z=[seqs[i] for i in members]
        if z:out.append((dba(z,iters=iters),members))
    return out

def eval_dtw(rows,feats,templates,eval_ids):
    X,L=pack([feats[i] for i in eval_ids]);T,TL=pack([x['frames'] for x in templates])
    D=dtw_matrix(X,L,T,TL)
    template_labels=[x['label'] for x in templates]
    labs,S=label_scores(D,list(range(len(templates))),template_labels)
    order=np.argsort(S,axis=1)
    out=[]
    for k,i in enumerate(eval_ids):
        bi=order[k,0];si=order[k,1] if S.shape[1]>1 else order[k,0]
        out.append({'id':rows[i]['id'],'true':rows[i]['label'],'pred':labs[bi],'distance':float(S[k,bi]),'margin':float(S[k,si]-S[k,bi]),'split':rows[i]['split']})
    return out,D

def pairwise_class(feats,ids):
    X,L=pack([feats[i] for i in ids])
    return dtw_matrix(X,L,X,L)

def medoid_select(feats,ids,k):
    D=pairwise_class(feats,ids)
    centers=[int(np.argmin(D.sum(1)))]
    cov=D[centers[0]].copy()
    while len(centers)<min(k,len(ids)):
        order=np.argsort(-cov)
        cand=next(int(x) for x in order if int(x) not in centers)
        centers.append(cand);cov=np.minimum(cov,D[cand])
    return [ids[i] for i in centers]

def even_select(rows,ids,k):
    ids=sorted(ids,key=lambda i:rows[i]['timestamp'])
    if len(ids)<=k:return ids
    return [ids[round(z*(len(ids)-1)/(k-1))] for z in range(k)]

def acc(rows):
    return sum(x['true']==x['pred'] for x in rows)/max(1,len(rows))

def rejection_stats(rows,max_distance,min_margin):
    accepted=[x for x in rows if x['distance']<=max_distance and x['margin']>=min_margin]
    return {'coverage':len(accepted)/max(1,len(rows)),'accepted_accuracy':acc(accepted),'accepted':len(accepted),'rows':len(rows),'false_accept_in_vocab':sum(x['true']!=x['pred'] for x in accepted),'rejected':len(rows)-len(accepted)}

def export_tree(clf,classes):
    t=clf.tree_;nodes=[]
    for i in range(t.node_count):
        leaf=t.children_left[i]==-1
        if leaf:
            lab=classes[int(np.argmax(t.value[i][0]))]
            nodes.append({'feature':0,'threshold':0.0,'left':0,'right':0,'label':lab})
        else:
            nodes.append({'feature':int(t.feature[i]),'threshold':float(t.threshold[i]),'left':int(t.children_left[i]),'right':int(t.children_right[i]),'label':''})
    return nodes

def rounded_frames(f):
    return [[round(float(v),6) for v in row] for row in f]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',default=str(DATA/'msc-ru-manifest.jsonl'));ap.add_argument('--out',default=str(OUT));a=ap.parse_args()
    rows=[json.loads(x) for x in open(a.manifest)]
    # Manifest order is canonical and timestamp-sorted; never reorder it because
    # cache/member provenance uses row indexes.
    cache=Path('/tmp/msc-uvdelta-features-v2.npz')
    if cache.exists():
        z=np.load(cache,allow_pickle=True);feats=list(z['feats']);raw_feats=list(z['raw_feats'])
        if len(feats)!=len(rows):raise SystemExit('feature cache row mismatch; delete /tmp/msc-uv-features.npz')
    else:
        feats=[];raw_feats=[]
        for x in rows:
            pcm=readwav(x['path']);feats.append(uv_features(pcm));raw_feats.append(extract(pcm,trim=True,normalize=False))
        np.savez(cache,feats=np.array(feats,dtype=object),raw_feats=np.array(raw_feats,dtype=object))
    train=[i for i,x in enumerate(rows) if x['split']=='train']
    validation=[i for i,x in enumerate(rows) if x['split']=='validation']
    heldout=[i for i,x in enumerate(rows) if x['split']=='heldout']
    by={}
    for i in train:by.setdefault(rows[i]['label'],[]).append(i)
    # Candidate C templates selected only by validation evidence. Entries carry explicit provenance.
    def one(i):
        return {'label':rows[i]['label'],'frames':feats[i],'sources':[rows[i]['id']+':'+rows[i]['sha256']]}
    candidates={'all_train':[one(i) for i in train]}
    for method in ['medoid','even']:
        for k in [12,16,24]:
            sel=[]
            for lab,ids in sorted(by.items()):sel+=(medoid_select(feats,ids,k) if method=='medoid' else even_select(rows,ids,k))
            candidates[f'{method}{k}']=[one(i) for i in sel]
    # Prototype hypothesis inside C/B: deterministic DTW barycenter centroids, 1..4 clusters per label.
    cache=Path('/tmp/rules-dba-cache-v2.npz');cache_meta=Path('/tmp/rules-dba-cache-v2.json')
    msha=hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest()
    dba_sets={}
    if cache.exists() and cache_meta.exists() and json.loads(cache_meta.read_text()).get('manifest_sha256')==msha:
        z=np.load(cache,allow_pickle=True)
        for k in [1,2,3,4]:
            dba_sets[k]=[(x,y) for x,y in zip(z[f'k{k}templates'],z[f'k{k}members'])]
    else:
        for k in [1,2,3,4]:
            arr=[];mem=[]
            for lab,ids in sorted(by.items()):
                for cen,members in dba_clusters([feats[i] for i in ids],k,iters=5):
                    arr.append(cen);mem.append(np.array([ids[i] for i in members],dtype=np.int64))
            dba_sets[k]=list(zip(arr,mem))
            print('dba built',k,len(arr),flush=True)
        save={}
        for k in [1,2,3,4]:
            save[f'k{k}templates']=np.array([x[0] for x in dba_sets[k]],dtype=object);save[f'k{k}members']=np.array([x[1] for x in dba_sets[k]],dtype=object)
        np.savez(cache,**save);cache_meta.write_text(json.dumps({'manifest_sha256':msha}))
    for k in [1,2,3,4]:
        entries=[];pos=0
        for lab,ids in sorted(by.items()):
            # dba_sets are grouped in the same sorted-label iteration order; count members by label robustly.
            pass
        # Easier deterministic reconstruction: walk grouped centroids and use their stored global member ids.
        grouped={lab:[] for lab in by}
        for cen,members in dba_sets[k]:
            labs={rows[int(i)]['label'] for i in members}
            if len(labs)!=1:raise SystemExit('dba cluster mixed labels')
            grouped[next(iter(labs))].append((cen,members))
        for lab,ids in sorted(by.items()):
            for cen,members in grouped[lab]:
                entries.append({'label':lab,'frames':cen,'sources':[rows[int(i)]['id']+':'+rows[int(i)]['sha256'] for i in members],'prototype':'dba5-cluster'})
        candidates[f'dba{k}']=entries
    val_evals={}
    for name,sel in candidates.items():
        ev,_=eval_dtw(rows,feats,sel,validation);val_evals[name]={'accuracy':acc(ev),'rows':len(ev),'templates':len(sel),'eval':ev}
        print('validation',name,val_evals[name]['accuracy'],len(sel),flush=True)
    # Prefer compressed candidate within 1 percentage point of the best validation accuracy.
    bestacc=max(x['accuracy'] for x in val_evals.values())
    viable=[(x['templates'],name) for name,x in val_evals.items() if x['accuracy']>=bestacc-0.01]
    _,chosen_name=min(viable)
    chosen=candidates[chosen_name]
    held_eval,_=eval_dtw(rows,feats,chosen,heldout)
    val_eval=val_evals[chosen_name]['eval']
    # Rejection operating points calibrated on validation only. Report several explicit points;
    # choose a conservative default with validation accepted-error below 2% when feasible.
    dists_correct=sorted(x['distance'] for x in val_eval if x['true']==x['pred'])
    dists_wrong=sorted(x['distance'] for x in val_eval if x['true']!=x['pred'])
    margins_correct=sorted(x['margin'] for x in val_eval if x['true']==x['pred'])
    margins_wrong=sorted(x['margin'] for x in val_eval if x['true']!=x['pred'])
    ops=[]
    for dq in [0.5,0.7,0.8,0.9,0.95,1.0]:
        md=dists_correct[min(len(dists_correct)-1,int(dq*(len(dists_correct)-1)))] if dists_correct else 1e9
        for mq in [0.0,0.1,0.2]:
            mm=margins_correct[min(len(margins_correct)-1,int(mq*(len(margins_correct)-1)))] if margins_correct else 0.0
            st=rejection_stats(val_eval,md,mm);st.update({'max_distance':float(md),'min_margin':float(mm),'correct_distance_quantile':dq,'correct_margin_quantile':mq})
            ops.append(st)
    feasible=[x for x in ops if x['accepted_accuracy']>=0.95 and x['coverage']>=0.75]
    # For the limited-command proof-of-concept prefer the broadest coverage that keeps
    # validation accepted false-acceptance under 5%; do not tune on heldout.
    chosen_op=max(feasible or ops,key=lambda x:(x['coverage'],x['accepted_accuracy']))
    # Hypothesis B: sparse explicit decision trees on aggregate acoustic statistics.
    A=np.array([aggregate_features(raw_feats[i]) for i in range(len(rows))]);Y=[x['label'] for x in rows]
    tree_results=[]
    best=None
    for depth in [3,4,5,6,8,12]:
        clf=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=2,random_state=0)
        clf.fit(A[train],[Y[i] for i in train])
        va=accuracy_score([Y[i] for i in validation],clf.predict(A[validation]))
        ha=accuracy_score([Y[i] for i in heldout],clf.predict(A[heldout]))
        row={'depth':depth,'validation_accuracy':float(va),'heldout_accuracy_screening':float(ha)}
        tree_results.append(row)
        if best is None or va>best[0]:best=(va,depth,clf)
    tree=best[2];tree_nodes=export_tree(tree,tree.classes_)
    tree_pred={'validation_accuracy':float(best[0]),'depth':best[1],'heldout_accuracy':float(accuracy_score([Y[i] for i in heldout],tree.predict(A[heldout]))),'note':'heldout number is screening evidence because depth was compared there in early ad-hoc exploration; treat as approximate, not a locked single-use confirmatory result'}
    labels=[]
    first={}
    for x in rows:
        if x['label'] not in first:first[x['label']]=x
    for lab in sorted(first):labels.append({'id':lab,'text':first[lab]['text'],'phonemes':first[lab]['phonemes']})
    base={'format':'tiny-rules-v1','license':'CC-BY-4.0','attribution':'Multilingual Speech Commands Dataset raw Russian subset; Kuzdeuov and Varol; rehost artur-muratov/multilingual-speech-commands-3lang-raw rev 0a1e90d8c6783dc5376ecc9089d32dd75f44ed99','frontend':'mfcc13+delta-uv-25ms-10ms-explicit-fft','labels':labels,'reject':{'max_distance':float(chosen_op['max_distance']),'min_margin':float(chosen_op['min_margin'])}}
    art_c={**base,'mode':'dtw','template_selection':chosen_name,'templates':[{'label':x['label'],'source':(x.get('prototype','recording')+':'+str(len(x['sources']))+'-sources'),'sources':x['sources'],'frames':rounded_frames(x['frames'])} for x in chosen]}
    art_b={**base,'mode':'tree','tree_depth':best[1],'templates':[],'tree_nodes':tree_nodes}
    ART.mkdir(parents=True,exist_ok=True);RES.mkdir(parents=True,exist_ok=True)
    for name,obj in [('rules-c-dtw.json',art_c),('rules-b-tree.json',art_b)]:
        p=ART/name;p.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':')))
        (ART/(name+'.sha256')).write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+name+'\n')
    # Raw paired rows include validation/heldout predictions before rejection.
    with open(RES/'msc-dtw-predictions.jsonl','w') as f:
        for x in val_eval+held_eval:f.write(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n')
    summary={'corpus':'MSC raw Russian isolated commands','manifest_sha256':hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),'speaker_note':'exact speaker IDs absent; split is recording-session-proxy disjoint, not verified speaker-disjoint','hypothesis_c':{'selected':chosen_name,'templates':len(chosen),'validation_accuracy':val_evals[chosen_name]['accuracy'],'heldout_accuracy':acc(held_eval),'heldout_rows':len(held_eval),'validation_candidates':{k:{kk:v[kk] for kk in ['accuracy','rows','templates']} for k,v in val_evals.items()},'rejection':chosen_op,'operating_points':ops},'hypothesis_b':tree_pred,'tree_depths':tree_results,'artifact_sha256':{n:hashlib.sha256((ART/n).read_bytes()).hexdigest() for n in ['rules-c-dtw.json','rules-b-tree.json']},'artifact_bytes':{n:(ART/n).stat().st_size for n in ['rules-c-dtw.json','rules-b-tree.json']},'method_boundary':'DTW/templates and tree thresholds are speech-derived explicit acoustic rules. Joiner weight margins are separately analyzed but cannot create standalone acoustic recognition because encoder/joiner hidden activations are neural.'}
    (RES/'msc-rule-benchmark-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    subprocess.run([sys.executable,str(Path(__file__).with_name('write_rules_generation_manifest.py'))],check=True)
    print(json.dumps({'chosen':chosen_name,'validation':val_evals[chosen_name]['accuracy'],'heldout':acc(held_eval),'tree':tree_pred,'out':str(OUT)},ensure_ascii=False))
if __name__=='__main__':main()
