#!/usr/bin/env python3
"""Run Vosk small Russian reference model on the controlled-tempo corpus.

Reference-only comparison: different architecture/toolkit/model. Uses the same lowercase,
yo-folded, punctuation-stripped word normalization as Tiny's benchmark for WER/CER.
Audio/model are external cache artifacts and are not vendored.
"""
import json, re, statistics, subprocess, sys, time, wave
from collections import defaultdict
from pathlib import Path

from vosk import KaldiRecognizer, Model, SetLogLevel

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = Path("/tmp/tiny-forensic-tempo-corpus/manifest.jsonl")
MODEL = Path("/tmp/vosk-models/vosk-model-small-ru-0.22")
OUTDIR = ROOT / "research/model-forensics/results"
PUNCT_RE = re.compile(r"[\.,!\?;:«»\"'()\[\]{}—–-]", re.UNICODE)
WORD_RE = re.compile(r"[\w]+(?:['’][\w]+)?", re.UNICODE)


def words(s):
    return WORD_RE.findall(PUNCT_RE.sub(" ", s.lower().replace("ё", "е")))


def lev(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1): cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]


def pct(xs,p):
    if not xs: return None
    xs=sorted(xs); k=(len(xs)-1)*p/100; lo=int(k); hi=min(lo+1,len(xs)-1); f=k-lo
    return xs[lo]*(1-f)+xs[hi]*f


def load_mono16(path):
    with wave.open(str(path),'rb') as w:
        if w.getnchannels()==1 and w.getframerate()==16000 and w.getsampwidth()==2:
            return w.readframes(w.getnframes()), w.getnframes()/16000.0
    tmp=Path('/tmp/vosk-ref-16k.wav')
    subprocess.run(['ffmpeg','-y','-v','error','-i',str(path),'-ac','1','-ar','16000','-sample_fmt','s16',str(tmp)],check=True)
    with wave.open(str(tmp),'rb') as w:
        return w.readframes(w.getnframes()), w.getnframes()/16000.0


def main():
    if not MODEL.exists(): raise SystemExit('missing '+str(MODEL))
    rows=[json.loads(x) for x in MANIFEST.read_text().splitlines() if x.strip()]
    SetLogLevel(-1)
    model=Model(str(MODEL))
    out=[]
    for n,row in enumerate(rows,1):
        pcm,dur=load_mono16(row['path'])
        rec=KaldiRecognizer(model,16000)
        t0=time.time(); rec.AcceptWaveform(pcm); result=json.loads(rec.FinalResult()); elapsed=time.time()-t0
        hyp=result.get('text','')
        rw=words(row['ref']); hw=words(hyp)
        ed=lev(rw,hw)
        rc=''.join(words(row['ref'])); hc=''.join(words(hyp))
        cer=lev(list(rc),list(hc))/max(1,len(rc))
        out.append({**{k:row.get(k) for k in ('id','path','ref','lang','bucket','variant','split','duration','sha256')},'hyp':hyp,'wer':ed/max(1,len(rw)),'cer':cer,'ref_words':len(rw),'edit_errors':ed,'elapsed':elapsed,'rtf':dur/elapsed if elapsed else 0,'audio':dur,'engine':'vosk-model-small-ru-0.22'})
        if n%10==0: print(n,'/',len(rows),file=sys.stderr)
    def agg(rs):
        refs=sum(r['ref_words'] for r in rs); errs=sum(r['edit_errors'] for r in rs)
        return {'n':len(rs),'pooled_wer':errs/max(1,refs),'mean_row_wer':statistics.mean([r['wer'] for r in rs]) if rs else None,'cer_mean':statistics.mean([r['cer'] for r in rs]) if rs else None,'rtf_p50':pct([r['rtf'] for r in rs],50),'rtf_p95':pct([r['rtf'] for r in rs],95),'elapsed_p50':pct([r['elapsed'] for r in rs],50)}
    byv=defaultdict(list); bysplit=defaultdict(list)
    for r in out: byv[r['variant']].append(r); bysplit[r['split']].append(r)
    summary={'engine':'vosk-model-small-ru-0.22','engine_version':'vosk python 0.3.45 / model 0.22','model_zip_sha256':'961d5ff98a17f4aa6de69864d0aa71fa5bac682301d2b5d17a3f24c5c99a46d4','license':'Apache 2.0 per https://alphacephei.com/vosk/models table','published_wer_note':'model README reports WER 22.71 openstt audiobooks, 31.97 openstt youtube, 29.89 sova devices, 11.79 golos crowd; not directly comparable to this synthetic corpus','normalization':'same primary normalization as Tiny benchmark: lowercase, ё→е, punctuation stripped; Vosk inherently outputs lowercase/no punctuation so this is the fairest available comparison','rows':len(out),'overall':agg(out),'by_variant':{k:agg(v) for k,v in sorted(byv.items())},'by_split':{k:agg(v) for k,v in sorted(bysplit.items())},'caveat':'reference uses a different model/toolkit and no punctuation/capitalization; compare only same-corpus normalized lexical error, not product quality'}
    (OUTDIR/'vosk-tempo-results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))
    (OUTDIR/'vosk-tempo-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps({'ok':True,'rows':len(out),'wer':summary['overall']['pooled_wer'],'out':str(OUTDIR/'vosk-tempo-summary.json')},indent=2))

if __name__=='__main__': main()
