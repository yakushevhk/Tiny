#!/usr/bin/env python3
"""Download FLEURS Russian validation clips and compare tinyasr .tzf models by WER.

Needs ffmpeg and a compiled tinyasr transcribe example accepting:
  transcribe WAV LANG BEAM MODEL
"""
import argparse,concurrent.futures,json,re,subprocess,time,urllib.request
from pathlib import Path

def norm_words(s):
 s=s.lower().replace('ё','е')
 s=re.sub(r'[^\w\s]',' ',s,flags=re.UNICODE)
 return re.sub(r'\s+',' ',s).strip().split()

def align_wer(ref,hyp):
 r,h=norm_words(ref),norm_words(hyp)
 D=[[(0,0,0,0) for _ in range(len(h)+1)] for __ in range(len(r)+1)] # cost,sub,del,ins
 for i in range(1,len(r)+1):D[i][0]=(i,0,i,0)
 for j in range(1,len(h)+1):D[0][j]=(j,0,0,j)
 for i in range(1,len(r)+1):
  for j in range(1,len(h)+1):
   cand=[]
   c=D[i-1][j-1];cand.append((c[0]+(r[i-1]!=h[j-1]),c[1]+(r[i-1]!=h[j-1]),c[2],c[3]))
   c=D[i-1][j];cand.append((c[0]+1,c[1],c[2]+1,c[3]))
   c=D[i][j-1];cand.append((c[0]+1,c[1],c[2],c[3]+1))
   D[i][j]=min(cand)
 cost,sub,dele,ins=D[len(r)][len(h)]
 return dict(errors=cost,ref_words=len(r),hyp_words=len(h),wer=cost/max(len(r),1),substitutions=sub,deletions=dele,insertions=ins)

def rows_api(n,offset):
 u=f'https://datasets-server.huggingface.co/rows?dataset=google%2Ffleurs&config=ru_ru&split=validation&offset={offset}&length={n}'
 return json.load(urllib.request.urlopen(u,timeout=60))['rows']

def download(args):
 out=Path(args.workdir);out.mkdir(parents=True,exist_ok=True)
 rows=rows_api(args.count,args.offset)
 def one(z):
  row=z[1]['row'];aid=f"{z[0]:04d}-{row['id']}";wav=out/(aid+'.wav')
  if not wav.exists():
   data=urllib.request.urlopen(row['audio'][0]['src'],timeout=60).read()
   subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i','pipe:0','-ac','1','-ar','16000','-sample_fmt','s16',str(wav)],input=data,check=True)
  return dict(id=aid,wav=str(wav),transcript=row['raw_transcription'],duration=row['num_samples']/16000)
 with concurrent.futures.ThreadPoolExecutor(args.jobs) as ex:items=list(ex.map(one,enumerate(rows)))
 (out/'items.json').write_text(json.dumps(items,ensure_ascii=False,indent=2))
 return items

def transcribe(bin,model,item,beam):
 p=subprocess.run([bin,item['wav'],'ru',str(beam),model],capture_output=True,text=True,timeout=60)
 if p.returncode:return dict(id=item['id'],error=p.stderr[-1000:])
 lines=p.stdout.splitlines()
 return dict(id=item['id'],text=' '.join(lines[1:]).strip(),runtime_line=lines[0] if lines else '')

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--models',nargs='+',required=True)
 p.add_argument('--transcribe-bin',default='/tmp/tinyasr-repo/target/release/examples/transcribe')
 p.add_argument('--workdir',default='eval/fleurs-ru')
 p.add_argument('--count',type=int,default=50);p.add_argument('--offset',type=int,default=0)
 p.add_argument('--beam',type=int,default=4);p.add_argument('--jobs',type=int,default=4)
 p.add_argument('--out',default=None)
 a=p.parse_args()
 items=download(a)
 allout={}
 for model in a.models:
  t=time.time()
  with concurrent.futures.ThreadPoolExecutor(a.jobs) as ex:outs=list(ex.map(lambda x:transcribe(a.transcribe_bin,model,x,a.beam),items))
  byid={x['id']:x for x in outs};tot=dict(errors=0,ref_words=0,hyp_words=0,substitutions=0,deletions=0,insertions=0);rows=[]
  for item in items:
   o=byid[item['id']]
   if 'error' in o:rows.append(dict(id=item['id'],error=o['error']));continue
   z=align_wer(item['transcript'],o['text'])
   for k in tot:tot[k]+=z[k]
   rows.append(dict(id=item['id'],ref=item['transcript'],hyp=o['text'],**z))
  res=dict(model=model,seconds=time.time()-t,total=tot,wer=tot['errors']/max(tot['ref_words'],1),rows=rows)
  allout[model]=res
  print(model,'WER',res['wer'],'errors',tot,'evaltime',res['seconds'])
 out=a.out or str(Path(a.workdir)/'results.json')
 Path(out).parent.mkdir(parents=True,exist_ok=True)
 Path(out).write_text(json.dumps(allout,ensure_ascii=False,indent=2))
 print('wrote',out)
if __name__=='__main__':main()
