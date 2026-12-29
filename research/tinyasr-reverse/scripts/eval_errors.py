#!/usr/bin/env python3
"""Aggregate word-level substitutions/deletions/insertions from fleurs_eval results."""
import argparse,json,collections,re

def norm_words(s):
 s=s.lower().replace('ё','е')
 s=re.sub(r'[^\w\s]',' ',s,flags=re.UNICODE)
 return re.sub(r'\s+',' ',s).strip().split()

def ops(ref,hyp):
 n,m=len(ref),len(hyp);dp=[[0]*(m+1) for _ in range(n+1)]
 for i in range(n+1):dp[i][0]=i
 for j in range(m+1):dp[0][j]=j
 for i in range(1,n+1):
  for j in range(1,m+1):dp[i][j]=min(dp[i-1][j]+1,dp[i][j-1]+1,dp[i-1][j-1]+(ref[i-1]!=hyp[j-1]))
 out=[];i=n;j=m
 while i or j:
  if i and j and dp[i][j]==dp[i-1][j-1]+(ref[i-1]!=hyp[j-1]):
   if ref[i-1]!=hyp[j-1]:out.append(('s',ref[i-1],hyp[j-1]))
   i-=1;j-=1
  elif i and dp[i][j]==dp[i-1][j]+1:out.append(('d',ref[i-1],''));i-=1
  else:out.append(('i','',hyp[j-1]));j-=1
 return out[::-1]

def main():
 p=argparse.ArgumentParser();p.add_argument('results');p.add_argument('--model');p.add_argument('--top',type=int,default=40)
 a=p.parse_args();x=json.load(open(a.results));m=a.model or list(x)[0]
 c=collections.Counter();examples={}
 for r in x[m]['rows']:
  if 'error' in r:continue
  for z in ops(norm_words(r['ref']),norm_words(r['hyp'])):
   c[z]+=1;examples.setdefault(z,r['id'])
 print('model',m)
 print('type\tref\thyp\tcount\texample_id')
 for (t,r,h),n in c.most_common(a.top):print(f'{t}\t{r}\t{h}\t{n}\t{examples[(t,r,h)]}')
if __name__=='__main__':main()
