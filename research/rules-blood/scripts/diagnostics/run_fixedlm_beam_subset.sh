#!/bin/bash
rows="0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 78 79 80 81 82 83 84 85"
p=0
for i in $rows;do
 [ -f /tmp/beamfix01low-$i.out ] && continue
 (TRIMREL=1e-9 ASCALE=0.1 LM=/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz MODEL=/tmp/triphone-gaussian-blanksplit22-16-adapttrain.pkl PMF=/tmp/fleurs-phone-backoff-blanksplit22-mix16.pkl FILLER=/tmp/fleurs-lowenergy-filler-robust22-kmeans16.pkl TARGETCTX=0 PHONELOOP=1 PHONECTX=1 WIP=2 FP=0 LMS=3 SKIP=0 ADVPEN=0.5 FRAMEPEN=0 BEP=2 PBEP=2 NPOS=78 NNEG=10 LIMIT=88 SELIDX=$i TAG=fix01lowidx$i PYTHONUNBUFFERED=1 timeout 600 python3 /tmp/eval_continuous_beam_fast.py >/tmp/beamfix01low-$i.out 2>/tmp/beamfix01low-$i.err;echo beamfix-$i) &
 p=$((p+1));if [ $((p%4)) -eq 0 ];then wait;fi
done
wait
echo DONE
