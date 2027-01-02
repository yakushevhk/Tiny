#!/usr/bin/env python3
"""Tokenize text exactly like tinyasr training/context setup for en-ru-uk."""
import os,sys,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
os.environ.setdefault('V5_LANGS','en,ru,uk');os.environ.setdefault('V5_TOK_SIZE','1024');os.environ.setdefault('V5_MIXED_SPLIT','1')
sys.path.insert(0,str(root/'reference/train/support'))
import v5tok

def main():
 lang='ru'
 args=sys.argv[1:]
 if args and args[0] in ('en','ru','uk'):lang=args.pop(0)
 text=' '.join(args) if args else sys.stdin.read().strip()
 tok=v5tok.Tokenizer(str(root/'reference/tokenizer'))
 ids=tok.encode(text,lang)
 print(json.dumps(dict(text=text,lang=lang,ids=ids,pieces=[tok.pieces[i] for i in ids],decoded=tok.decode(ids)),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
