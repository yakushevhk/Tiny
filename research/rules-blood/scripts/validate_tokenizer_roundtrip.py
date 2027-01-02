#!/usr/bin/env python3
"""Validate exact BPE tokenization/roundtrip semantics against an isolated upstream-source harness.

The Rust harness is generated in /tmp from vendor/tinyasr/src/context.rs with only
visibility/doc-comment mechanical patches so the private upstream BpeEncoder can be
called. Production tinyasr sources and the bridge are not modified.
"""
import hashlib,json,re,subprocess,sys,tempfile,unicodedata
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
INV=ROOT/'research/rules-blood/inventory/tokenizer-vocabulary-3104.json'
OUT=ROOT/'research/rules-blood/inventory/tokenizer-roundtrip-validation.json'
CTX=ROOT/'vendor/tinyasr/src/context.rs'

def load():
 x=json.load(open(INV));return x,[p['piece'] for p in x['pieces']]

def russian_allowed(pieces,cfg):
 # vendor/tinyasr/src/model.rs:1712-1733 for TZF3 first_block_all absent: shared + first block + Russian block.
 shared=cfg['shared'];size=cfg['lang_size'];ids=list(range(shared+size))+list(range(shared+size,shared+2*size))
 theirs=set('ґҐ')
 out=[]
 for i in ids:
  p=pieces[i] if i<len(pieces) else ''
  if i==0 or i==12 or not p or p.startswith('<'):continue
  if any(c in theirs for c in p):continue
  out.append(i)
 return sorted(set(out))

def encode_word(pieces,allowed,word):
 if not word:return None
 s=('▁'+word).encode('utf-8');n=len(s)
 piece_bytes={i:pieces[i].encode('utf-8') for i in allowed}
 dp=[(10**9,10**30,0,0) for _ in range(n+1)];dp[0]=(0,0,0,0)
 for pos in range(n):
  cnt,sm,_,_=dp[pos]
  if cnt==10**9:continue
  rem=s[pos:]
  for i in allowed:
   pb=piece_bytes[i];plen=len(pb)
   if not plen or plen>len(rem) or not rem.startswith(pb):continue
   nxt=pos+plen;nc=cnt+1;ns=sm+i;cur=dp[nxt]
   if nc<cur[0] or (nc==cur[0] and ns<cur[1]):dp[nxt]=(nc,ns,pos,i)
 if dp[n][0]==10**9:return None
 out=[];cur=n
 while cur>0:
  _,_,prev,i=dp[cur];out.append(i)
  if prev>=cur:return None
  cur=prev
 out.reverse();return out

def encode_phrase(pieces,allowed,phrase):
 out=[]
 for w in phrase.split():
  x=encode_word(pieces,allowed,w)
  if x is None:return None
  out+=x
 return out or None

def decode_text(pieces,ids):
 return ''.join(pieces[i] for i in ids).replace('▁',' ').strip()

def clean_token(raw):
 s=raw.lstrip('@#([{"\'«“—–-')
 return s.rstrip(''.join(chr(i) for i in range(0,32))+" .,!?…:;»\"')]}—–-")

def upstream_harness(pieces,allowed,phrases):
 tmp=Path(tempfile.mkdtemp(prefix='tiny-tokenizer-upstream-'))
 src=CTX.read_text()
 sha_before=hashlib.sha256(CTX.read_bytes()).hexdigest()
 patched=src.replace('//!','//')
 patched=patched.replace('struct BpeEncoder','pub struct BpeEncoder')
 patched=patched.replace('    fn new(','    pub fn new(')
 patched=patched.replace('    fn encode_word(','    pub fn encode_word(')
 patched=patched.replace('    fn encode_phrase(','    pub fn encode_phrase(')
 (tmp/'context_patched.rs').write_text(patched)
 main=r'''include!("context_patched.rs");
extern crate alloc;
mod text { pub const EOU_TOKEN: u32 = 12; }
use std::io::Read;
fn unhex(s:&str)->Vec<u8>{(0..s.len()/2).map(|i|u8::from_str_radix(&s[2*i..2*i+2],16).unwrap()).collect()}
fn main(){
 let mut input=String::new();std::io::stdin().read_to_string(&mut input).unwrap();
 let mut lines=input.lines();
 let n:usize=lines.next().unwrap().parse().unwrap();
 let mut pieces=Vec::new();
 for _ in 0..n{pieces.push(String::from_utf8(unhex(lines.next().unwrap())).unwrap());}
 let m:usize=lines.next().unwrap().parse().unwrap();
 let mut allowed=Vec::new();
 for _ in 0..m{allowed.push(lines.next().unwrap().parse::<u32>().unwrap());}
 let enc=BpeEncoder::new(&pieces,&allowed);
 for line in lines{
   if line.is_empty(){continue}
   let phrase=String::from_utf8(unhex(line)).unwrap();
   match enc.encode_phrase(&phrase){Some(ids)=>println!("{}",ids.iter().map(|x|x.to_string()).collect::<Vec<_>>().join(",")),None=>println!("FAIL")}
 }
}
'''
 (tmp/'main.rs').write_text(main)
 cp=subprocess.run(['rustc','--edition=2021','-O',str(tmp/'main.rs'),'-o',str(tmp/'tokharness')],capture_output=True,text=True)
 if cp.returncode:raise RuntimeError(cp.stderr)
 inp=[str(len(pieces))]+[p.encode().hex() for p in pieces]+[str(len(allowed))]+[str(i) for i in allowed]+[p.encode().hex() for p in phrases]
 cp=subprocess.run([str(tmp/'tokharness')],input='\n'.join(inp)+'\n',capture_output=True,text=True)
 if cp.returncode:raise RuntimeError(cp.stderr)
 return cp.stdout.strip().splitlines(),{'tmp':str(tmp),'context_sha256':sha_before,'patched_sha256':hashlib.sha256((tmp/'context_patched.rs').read_bytes()).hexdigest(),'patch':'doc comments //! -> //; BpeEncoder/new/encode_word/encode_phrase visibility only'}

def main():
 inv,pieces=load();allowed=russian_allowed(pieces,inv['settings'])
 fixtures=['назад','вперед','направо','налево','вверх','вниз','иди','стой','ноль','один','два','три','четыре','пять','шесть','семь','восемь','девять','десять','да','нет','хорошо','плохо','время','привет','ёжик','елка','ёлка','агент','компьютер','распознавание речи','отправь сообщение агенту','devin','github','api','cpu','tinyasr','123','42 900','привет мир','сейчас записывай']
 py=[];rows=[]
 for ph in fixtures:
  ids=encode_phrase(pieces,allowed,ph)
  py.append('FAIL' if ids is None else ','.join(map(str,ids)))
  rows.append({'phrase':ph,'ids':ids,'pieces':[pieces[i] for i in ids] if ids else [],'roundtrip':decode_text(pieces,ids) if ids else None,'roundtrip_exact':decode_text(pieces,ids)==ph if ids else False,'encodable':ids is not None})
 rust,prov=upstream_harness(pieces,allowed,fixtures)
 mismatches=[]
 for i,(a,b) in enumerate(zip(py,rust)):
  if a!=b:mismatches.append({'index':i,'phrase':fixtures[i],'python':a,'upstream_rust':b})
 # Corpus coverage: exact licensed texts already used in benchmark artifacts.
 msc_texts=sorted({json.loads(x)['text'] for x in open(ROOT/'research/rules-blood/data/msc-ru-manifest.jsonl')})
 fleurs_refs=[]
 fp=ROOT/'benchmark/results/fleurs-validation-beam4-results.jsonl'
 if fp.exists():
  fleurs_refs=sorted({json.loads(x)['ref'] for x in open(fp) if json.loads(x).get('lang')=='ru'})
 def words_from(texts):
  out=set()
  for t in texts:
   for w in re.findall(r"[0-9A-Za-zА-Яа-яЁёҐґІіЇїЄє'-]+",t):out.add(w.lower())
  return sorted(out)
 def coverage(texts):
  ws=words_from(texts);good=[];bad=[]
  for w in ws:
   ids=encode_word(pieces,allowed,w)
   (good if ids else bad).append({'word':w,'pieces':len(ids) if ids else None,'ids':ids})
  return {'unique_words':len(ws),'encodable_words':len(good),'coverage':len(good)/len(ws) if ws else None,'uncovered':bad[:100],'mean_pieces_encoded':sum(x['pieces'] for x in good)/len(good) if good else None,'single_piece_words':sum(1 for x in good if x['pieces']==1)}
 art={
  'artifact':'tinyasr-tokenizer-roundtrip-validation-v1',
  'inventory_sha256':hashlib.sha256(INV.read_bytes()).hexdigest(),
  'upstream_source':'vendor/tinyasr/src/context.rs exact DP minimum pieces then lowest id sum; isolated compile-only visibility patch',
  'upstream_harness':prov,
  'russian_allowed':{'count':len(allowed),'min':min(allowed),'max':max(allowed),'language_filter':'shared+English/first block+Russian block, excluding blank/EOU/specials and Ukrainian-owned letters'},
  'fixtures':rows,
  'fixture_count':len(rows),'fixture_encodable':sum(r['encodable'] for r in rows),'fixture_roundtrip_exact':sum(bool(r['roundtrip_exact']) for r in rows),
  'python_vs_upstream_mismatches':mismatches,
  'corpus_coverage':{
   'msc_35_command_texts':coverage(msc_texts),
   'fleurs_ru_validation_references':coverage(fleurs_refs),
  },
  'notes':[ 'Roundtrip here means exact orthographic reconstruction after concatenating subword pieces and replacing U+2581 with spaces; it is not speech recognition.', 'Raw sentence punctuation/case handling is application-level; coverage is measured on alphanumeric word tokens lowercased.', 'No training frequencies are stored in TZF; low-id tie-break is the upstream frequency proxy comment, not a measured frequency table.' ]
 }
 OUT.write_text(json.dumps(art,ensure_ascii=False,indent=2,sort_keys=True))
 print(json.dumps({'out':str(OUT),'sha256':hashlib.sha256(OUT.read_bytes()).hexdigest(),'mismatches':len(mismatches),'fixture_encodable':art['fixture_encodable'],'fixture_total':len(rows),'roundtrip_exact':art['fixture_roundtrip_exact'],'msc_coverage':art['corpus_coverage']['msc_35_command_texts']['coverage'],'fleurs_coverage':art['corpus_coverage']['fleurs_ru_validation_references']['coverage']},ensure_ascii=False))
if __name__=='__main__':main()
