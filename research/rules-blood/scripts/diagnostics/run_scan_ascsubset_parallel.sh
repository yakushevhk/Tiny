#!/bin/bash
rows="0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 78 79 80 81 82 83 84 85 86 87"
runone(){ i=$1;[ -f /tmp/lattice-ascfinal-$i.pkl ]&&return 0;FORCEBACKOFF=one NUMBA_NUM_THREADS=2 VASCALE=0.05 FULLVOCAB=1 BEAMTAG=asc01lowidx OUTTAG=ascfinal BROADK=5 TARGETK=500 SELIDX=$i python3 /tmp/eval_lattice_duration_verifier_broad.py >/tmp/scanascfinal-$i.out 2>/tmp/scanascfinal-$i.err;echo scanascfinal-$i; }
export -f runone
n=0
for i in $rows;do runone $i & n=$((n+1));if [ $((n%4)) -eq 0 ];then wait;fi;done
wait
echo ASCFINAL-DONE
