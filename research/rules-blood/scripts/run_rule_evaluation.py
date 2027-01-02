#!/usr/bin/env python3
"""Run the Pure Blood rule-only runtime on the locked MSC heldout split and write raw evidence."""
import argparse,hashlib,json,os,resource,statistics,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'research/rules-blood/results'

def lev(a,b):
    if len(a)<len(b):a,b=b,a
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]

def run(cmd,outpath):
    r0=resource.getrusage(resource.RUSAGE_CHILDREN);t=time.time()
    with open(outpath,'w') as f:cp=subprocess.run(cmd,stdout=f,stderr=subprocess.PIPE,text=True)
    dt=time.time()-t;r1=resource.getrusage(resource.RUSAGE_CHILDREN)
    return {'cmd':cmd,'returncode':cp.returncode,'wall':dt,'cpu':r1.ru_utime+r1.ru_stime-r0.ru_utime-r0.ru_stime,'maxrss_kib':r1.ru_maxrss,'stderr':cp.stderr[-2000:]}

def pct(xs,p):
    if not xs:return None
    xs=sorted(xs);k=(len(xs)-1)*p/100;lo=int(k);hi=min(lo+1,len(xs)-1);f=k-lo
    return xs[lo]*(1-f)+xs[hi]*f

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--binary',default='/tmp/tiny-rules');ap.add_argument('--rules',default=str(ROOT/'research/rules-blood/artifacts/rules-c-dtw.json'));ap.add_argument('--endpoint-ms',type=int,default=100);a=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=ROOT/'research/rules-blood/data/msc-ru-manifest.jsonl'
    batch_out=OUT/'rules-heldout-blood.jsonl';stream_out=OUT/'rules-stream-heldout-blood.jsonl'
    br=run([a.binary,'batch',a.rules,str(manifest),'heldout'],batch_out)
    sr=run([a.binary,'batch-stream',a.rules,str(manifest),'heldout','20',str(a.endpoint_ms)],stream_out)
    rows=[json.loads(x) for x in open(batch_out)]
    meta={x['id']:x for x in map(json.loads,open(manifest))}
    for x in rows:
        ref=meta[x['id']]['text'];hyp=x.get('text','') if x.get('accepted') else ''
        x['wer']=0.0 if hyp==ref else 1.0;x['cer']=lev(list(ref),list(hyp))/max(1,len(ref))
    batch_out.write_text(''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in rows))
    accepted=[x for x in rows if x.get('accepted')]
    # Run stream latency evaluator as a reproducible subprocess, then load its summary.
    se=OUT/'rules-stream-eval.json'
    ev=subprocess.run(['python3',str(ROOT/'research/rules-blood/scripts/evaluate_stream_events.py'),str(stream_out),'--out',str(se)],stdout=subprocess.PIPE,text=True)
    stream_summary=json.loads(ev.stdout) if ev.returncode==0 else {'error':ev.stdout}
    # Process startup and explicit dependency-surface measurement.
    times=[]
    for _ in range(20):
        t=time.time();subprocess.run([a.binary,'deps'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);times.append(time.time()-t)
    audio=sum(meta[x['id']]['duration'] for x in rows)
    summary={
      'binary':a.binary,'binary_sha256':hashlib.sha256(Path(a.binary).read_bytes()).hexdigest(),'binary_bytes':Path(a.binary).stat().st_size,
      'rules':a.rules,'rules_sha256':hashlib.sha256(Path(a.rules).read_bytes()).hexdigest(),'rules_bytes':Path(a.rules).stat().st_size,
      'batch_process':br,'stream_process':sr,'heldout_rows':len(rows),'audio_seconds':audio,
      'accuracy':{
        'top1_raw':sum(x['true']==x['pred'] for x in rows)/len(rows),
        'wer_counting_reject_as_error':sum(x['wer'] for x in rows)/len(rows),'cer_counting_reject_as_error':sum(x['cer'] for x in rows)/len(rows),
        'coverage':len(accepted)/len(rows),'accepted_accuracy':sum(x['true']==x['pred'] for x in accepted)/max(1,len(accepted)),
        'false_accepts':sum(x['true']!=x['pred'] for x in accepted),'false_accept_rate_of_accepted':sum(x['true']!=x['pred'] for x in accepted)/max(1,len(accepted)),
        'overall_correct_accepted_over_all':sum(x.get('accepted') and x['true']==x['pred'] for x in rows)/len(rows),
        'rejected':len(rows)-len(accepted),'unknown':sum(x.get('pred')=='unknown' for x in rows)
      },
      'cpu_per_audio_second_batch':br['cpu']/audio,'cpu_per_audio_second_stream_simulation':sr['cpu']/audio,
      'startup_seconds':{'n':len(times),'mean':statistics.mean(times),'p50':pct(times,50),'p95':pct(times,95),'max':max(times)},
      'stream':stream_summary,
      'notes':['batch/stream are deterministic injected-file simulations, not microphone capture','stream CPU includes all partial recognitions and one rules-file parse for the whole batch','rejection is counted as error in WER-like overall metrics and separately as coverage']
    }
    (OUT/'rules-runtime-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps({'accuracy':summary['accuracy'],'batch_cpu_per_audio_s':summary['cpu_per_audio_second_batch'],'stream_cpu_per_audio_s':summary['cpu_per_audio_second_stream_simulation'],'stream_stable':stream_summary.get('latency',{}).get('word_end_to_stable_correct'),'out':str(OUT/'rules-runtime-summary.json')},ensure_ascii=False))
if __name__=='__main__':main()
