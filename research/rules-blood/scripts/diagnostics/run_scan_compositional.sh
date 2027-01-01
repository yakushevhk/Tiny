#!/bin/bash
set -u
rows="0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 78 79 80 81 82 83 84 85"
n=0;wave=0
for i in $rows;do
 [ -s /tmp/lattice-compositionalc-$i.pkl ]&&continue
 (SELIDX=$i OUTTAG=compositionalc BEAMTAG=fix01lowidx SCANLM=/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz FULLVOCAB=1 TOPFREQ=1000 VASCALE=0.05 FORCEBACKOFF=exact ONEMODE=right BOUNDBACK=1 BROADK=5 TARGETK=500 VRESTART=0 FULLSPAN=1 ALLTARGETS=1 DUREXPLICIT=1 DURMAXR=12 DURROBUST=1 DURROBUSTCOEF=0.5 MORPHAUG=1 MORPHCAP=12 MORPHSEEDS=160 IWFILLER=1 NPEELS=3 NOUT=3 NOUTSHORT=10 NPEELSHORT=12 NUMBA_NUM_THREADS=2 PYTHONUNBUFFERED=1 timeout 900 python3 /tmp/eval_lattice_fullspan.py >/tmp/scancompositionalc-$i.out 2>/tmp/scancompositionalc-$i.err;echo compositionalc-$i) &
 n=$((n+1))
 if [ $((n%4)) -eq 0 ];then wave=$((wave+1));echo wave$wave;wait;fi
done
wait
echo done-compositional
