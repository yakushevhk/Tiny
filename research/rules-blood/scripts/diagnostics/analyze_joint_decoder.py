# Position-aware evaluation of joint continuous decoder JSON outputs.
import sys,json,re
import numpy as np
exec(open('/tmp/analyze_spotting_positions.py').read().split('def main(')[0])

def main(fn):
 obj=json.load(open(fn));res=obj['rows']
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 lex=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
 correct=[];false=[];hitrows=set();negrows=[];posrows=set();negfa=set();examples=[]
 for rr in res:
  i=rr['row'];r=rows[i];inter=intervals_for(r,traces[r['id']]);has=bool(inter and any(w in inter for w in lex))
  if has:posrows.add(i)
  else:negrows.append(i)
  rowcorrect=False
  for sg in rr['segments']:
   w=sg['word'];ov=0
   for a,b in inter.get(w,[]):ov=max(ov,max(0,min(sg['end'],b)-max(sg['start'],a)+1)/max(1,min(b-a+1,sg['end']-sg['start']+1)))
   if w in inter and ov>=0.25:
    correct.append((rr,sg,ov));rowcorrect=True
   else:
    false.append((rr,sg,ov));
    if not has:negfa.add(i)
    examples.append((rr,sg,ov,r['ref']))
  if rowcorrect:hitrows.add(i)
 print(fn,'segments correct',len(correct),'false',len(false),'correct rows',len(hitrows),'/',len(posrows),'negative rows fa',len(negfa),'/',len(negrows),'decoded rows',sum(bool(x['segments']) for x in res))
 print('top false examples')
 for rr,sg,ov,ref in false[:20]:print(rr['id'],sg['word'],sg['start'],sg['end'],'ov',round(ov,2),ref[:90])
if __name__=='__main__':main(sys.argv[1])
