#!/bin/bash
rows="0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 78 79 80 81 82 83 84 85"
p=0
for i in $rows;do
 [ -f /tmp/lattice-fullspandur-$i.pkl ] && continue
 (SELIDX=$i OUTTAG=fullspandur BEAMTAG=fix01lowidx SCANLM=/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz FULLVOCAB=1 VASCALE=0.05 FORCEBACKOFF=exact ONEMODE=right BROADK=5 TARGETK=500 VRESTART=0 FULLSPAN=1 ALLTARGETS=1 DUREXPLICIT=1 DURMAXR=24 NUMBA_NUM_THREADS=2 PYTHONUNBUFFERED=1 timeout 600 python3 /tmp/eval_lattice_fullspan.py >/tmp/scanfullspandur-$i.out 2>/tmp/scanfullspandur-$i.err;echo scanfullspandur-$i) &
 p=$((p+1));if [ $((p%3)) -eq 0 ];then wait;fi
done
wait
echo DONE
