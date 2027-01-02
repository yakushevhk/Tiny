#!/usr/bin/env python3
"""Offline research probe: can explicit MFCC threshold rules predict teacher latent states?

This is not runtime code and does not ship a neural network. It measures the hard bridge
from non-neural DSP features to discrete states derived from instrumented teacher encoder
activations. Negative or weak results are evidence about mathematical extraction boundaries.
"""
import argparse,hashlib,json,random,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).parent))
from build_teacher_rules import uv_detail,with_delta
from build_rule_artifacts import readwav
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.metrics import accuracy_score,mutual_info_score

OUT=ROOT/'research/rules-blood'

def enc_path(trace_dir,rowid):
    return Path(trace_dir)/(rowid.replace('/','_',1)+'-encoder_output.f32bin')

def load_enc(p,rows):
    z=np.fromfile(p,dtype='<f4')
    if z.size%512:raise ValueError(f'bad encoder payload {p} floats={z.size}')
    return z.reshape(-1,512)

def collect(rows,trace_dir,offset=-14.0):
    art=json.load(open(OUT/'artifacts/rules-teacher-phone-tri-dtw.json'))
    used=art['provenance']['used_rows']
    byid={x['id']:x for x in rows}
    items=[];missing=[]
    cache={}
    for u in used:
        rid=u['id'];p=enc_path(trace_dir,rid)
        if not p.exists():missing.append(rid);continue
        if rid not in cache:
            f=json.load(open(str(p).replace('-encoder_output.f32bin','.final.json')))
            cache[rid]=(load_enc(p,f['encoder_frames']),uv_detail(readwav(byid[rid]['path']),'uv','cep-lifter')[0])
        enc,base=cache[rid];trim_start=u['trim'][0]
        for key,fa,fb in u['segments']:
            # Invert extraction mapping fa ~= output_frame*4 + offset - trim_start.
            ea=int(np.floor((fa+trim_start-offset)/4.0));eb=int(np.ceil((fb+trim_start-offset)/4.0))
            ea=max(0,min(len(enc)-1,ea));eb=max(ea+1,min(len(enc),eb))
            if fb<=fa+1:continue
            acoust=base[fa:fb]
            latent=enc[ea:eb].mean(axis=0)
            feat=np.concatenate([acoust.mean(axis=0),acoust.std(axis=0),acoust.min(axis=0),acoust.max(axis=0)])
            items.append({'row':rid,'key':key,'fa':fa,'fb':fb,'ea':ea,'eb':eb,'x':feat,'h':latent})
    return items,missing

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--traces',default='/tmp/tiny-teacher-curvesall/beam4/train');ap.add_argument('--out',default=str(OUT/'results/teacher-latent-bridge.json'));a=ap.parse_args()
    rows=[json.loads(x) for x in open(OUT/'data/msc-ru-manifest.jsonl')]
    items,missing=collect(rows,a.traces)
    if len(items)<20:raise SystemExit(f'not enough aligned items: {len(items)}')
    X=np.array([z['x'] for z in items]);H=np.array([z['h'] for z in items]);keys=[z['key'] for z in items];rids=sorted(set(z['row'] for z in items))
    random.Random(20261230).shuffle(rids);cut=int(len(rids)*.8);trset=set(rids[:cut])
    tr=[i for i,z in enumerate(items) if z['row'] in trset];va=[i for i,z in enumerate(items) if z['row'] not in trset]
    result={'items':len(items),'rows':len(rids),'missing_rows':len(missing),'split':'row-disjoint deterministic 80/20 inside MSC train; not final speaker-disjoint','note':'KMeans quantizes mean teacher encoder activation per aligned unit; explicit trees classify that discrete state from MFCC-only segment statistics. This evaluates bridge difficulty, not standalone ASR accuracy.'}
    for k in [16,32,64]:
        km=KMeans(n_clusters=k,random_state=0,n_init=10).fit(H[tr])
        ytr=km.predict(H[tr]);yva=km.predict(H[va])
        # Teacher symbolic consistency: how much cluster identity knows about phone-context keys.
        mi=mutual_info_score(keys,[int(x) for x in km.predict(H)])/max(1e-9,np.log(k))
        best=None
        for depth in [2,3,4,5,6,8,10,14]:
            clf=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=2,random_state=0)
            clf.fit(X[tr],ytr);pred=clf.predict(X[va]);acc=accuracy_score(yva,pred)
            row={'depth':int(depth),'validation_state_accuracy':float(acc),'train_state_accuracy':float(accuracy_score(ytr,clf.predict(X[tr])))}
            if best is None or acc>best[1]['validation_state_accuracy']:best=(clf,row)
        clf,row=best;majority=max(np.bincount(ytr))/len(ytr)
        result[f'k{k}']={'cluster_key_mutual_information_fraction_logk':float(mi),'majority_train_state_rate':float(majority),'best_tree':row,'feature_count':int(X.shape[1]),'example_rules':export_text(clf,max_depth=3,feature_names=[f'f{i}' for i in range(X.shape[1])]).splitlines()[:16]}
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps({'summary':result,'provenance':{'trace_dir':a.traces,'artifact_sha256':hashlib.sha256((OUT/'artifacts/rules-teacher-phone-tri-dtw.json').read_bytes()).hexdigest()}},ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
