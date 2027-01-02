# Teacher-boundary local-cutout diagnostic: does isolated-style UV normalization recover
# compositional Gaussian recognition of lexicon words embedded in continuous licensed speech?
# This is an offline ceiling diagnostic, not a runtime segmentation claim.
import sys,json,re,wave,os,subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
trace=Path('/tmp/tiny-fleurs-teacher-traces/beam1/validation');rows=[json.loads(x) for x in open(trace/'index.jsonl')];lex=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
def write_wav(path,x):
 with wave.open(str(path),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(np.clip(np.asarray(x,dtype=np.float64)*32767.0,-32768,32767).astype('<i2').tobytes())
def piece_groups(pieces):
 starts=[i for i,p in enumerate(pieces) if p.startswith('▁')];starts.append(len(pieces));return [(starts[i],starts[i+1]) for i in range(len(starts)-1)]
outroot=Path('/tmp/fleurs-cutout-validation');outroot.mkdir(exist_ok=True)
summary={}
for shift in [0.0,-0.14]:
 for expand in [1,3,5]:
  aud=outroot/f'a{shift}-e{expand}';aud.mkdir(exist_ok=True)
  manifest=outroot/f'manifest-a{shift}-e{expand}.jsonl';made=[];missing=[]
  with open(manifest,'w') as mf:
   for r in rows:
    fp=Path(r['prefix']+'.final.json')
    if not fp.exists():missing.append((r['id'],'no-final'));continue
    x=json.load(open(fp));ev=[z for z in x.get('forced_events',[]) if not z.get('blank')];pieces=[z.get('piece','') for z in ev];groups=piece_groups(pieces);orth=[''.join(p.replace('▁','') for p in pieces[a:b]).casefold() for a,b in groups]
    words=r['normalized_text'].split()
    if len(words)!=len(orth) or any(a!=b for a,b in zip(words,orth)):missing.append((r['id'],'word-mismatch'));continue
    pcm=readwav(r['path'])
    try:
     tok,blk,T=B.curves(x);segs=B.segment_activation(tok,x.get('forced_events') or [],'activation-center')
    except Exception as e:missing.append((r['id'],'segments'));continue
    if len(segs)!=len(pieces):missing.append((r['id'],'segments-len'));continue
    for wi,(a,b) in enumerate(groups):
     word=words[wi]
     if word not in lex:continue
     st=segs[a][1];en=segs[b-1][2]
     ss=max(0,int((st*0.04+shift-expand*0.04)*16000));ee=min(len(pcm),int((en*0.04+shift+expand*0.04)*16000))
     if ee-ss<1600:continue
     rid=f'{r["id"]}-{wi}-{word}';wp=aud/(rid+'.wav');write_wav(wp,pcm[ss:ee])
     mf.write(json.dumps({'id':rid,'label':word,'path':str(wp),'split':'validation','row':r['id'],'speaker_id':r['speaker_id'],'word_index':wi,'encoder_interval':[st,en]},ensure_ascii=False)+'\n');made.append(rid)
  summary[str((shift,expand))]={'made':len(made),'missing':len(missing),'manifest':str(manifest)}
  print('variant',shift,expand,'made',len(made),'missing',len(missing),flush=True)
(outroot/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True))
