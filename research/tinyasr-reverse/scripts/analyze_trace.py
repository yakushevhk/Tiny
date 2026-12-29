#!/usr/bin/env python3
"""Parse traceprobe TSV output and summarize TDT duration/token behavior."""
import argparse,csv,json,sys,collections

def parse(path):
 rows=[]
 for line in open(path,encoding='utf8'):
  if line.startswith('frame\t') or not line.strip():continue
  parts=line.rstrip('\n').split('\t')
  if len(parts)<5:continue
  frame,time_s,dur,dlogp=parts[0],float(parts[1]),int(parts[2]),parts[3]
  toks=parts[4].split() if len(parts)>4 else []
  first=toks[0].split(':',2)
  token_id=int(first[0]);piece=first[1] if len(first)>1 else '';logp=float(first[2]) if len(first)>2 else 0.0
  top=[]
  for z in toks:
   q=z.split(':',2)
   if len(q)==3:top.append(dict(id=int(q[0]),piece=q[1],logp=float(q[2])))
  rows.append(dict(frame=int(frame),time_s=time_s,duration=dur,token_id=token_id,piece=piece,logp=logp,blank=token_id==0,top=top,duration_logp=dlogp))
 return rows

def summarize(rows):
 out={}
 for blank in [False,True]:
  rr=[x for x in rows if x['blank']==blank]
  c=collections.Counter(x['duration'] for x in rr)
  out['tokens' if not blank else 'blank']=dict(steps=len(rr),durations={str(k):v for k,v in sorted(c.items())},fraction={str(k):v/max(len(rr),1) for k,v in sorted(c.items())})
 gaps=[b['frame']-a['frame'] for a,b in zip(rows,rows[1:])]
 out['visited_frame_gap']=dict(mean=sum(gaps)/max(len(gaps),1),hist=dict(collections.Counter(gaps)))
 emit=[x for x in rows if not x['blank']]
 out['emitted_tokens']=len(emit)
 out['same_frame_token_runs']=sum(1 for a,b in zip(emit,emit[1:]) if a['frame']==b['frame'])
 out['mean_logp_emitted']=sum(x['logp'] for x in emit)/max(len(emit),1)
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('trace');p.add_argument('--out')
 a=p.parse_args();rows=parse(a.trace);s=summarize(rows)
 txt=json.dumps(s,ensure_ascii=False,indent=2)
 print(txt)
 if a.out:open(a.out,'w').write(txt+'\n')
if __name__=='__main__':main()
