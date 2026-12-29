#!/usr/bin/env python3
"""Create deterministic long-form stress audio by concatenating the tiny CC0 synthetic fixture."""
import argparse, subprocess
from pathlib import Path

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--source',default='fixtures/piper-ru-digits.opus'); ap.add_argument('--out',default='/tmp/tiny-long-30min.opus'); ap.add_argument('--minutes',type=float,default=30.0); a=ap.parse_args()
 src=Path(a.source).resolve(); out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
 probe=subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','default=nw=1:nk=1',str(src)],check=True,capture_output=True,text=True)
 dur=float(probe.stdout.strip()); n=max(1,int((a.minutes*60+dur-0.1)//dur))
 lst=out.with_suffix('.concat.txt'); lst.write_text((f"file '{src}'\n")*n)
 subprocess.run(['ffmpeg','-y','-v','error','-f','concat','-safe','0','-i',str(lst),'-c','copy',str(out)],check=True)
 print({'out':str(out),'copies':n,'approx_seconds':n*dur})
if __name__=='__main__': main()
