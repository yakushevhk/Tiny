#!/bin/bash
# Rows 1/3 predate pseudo-localized short-word scanning; regenerate them after the
# controlled batch so all compositionalc rows use the same scanner implementation.
while kill -0 1788847 2>/dev/null;do sleep 20;done
for i in 1 3;do
 [ -f /tmp/lattice-compositionalc-$i.pkl ] && mv /tmp/lattice-compositionalc-$i.pkl /tmp/lattice-compositionalc-$i.prepseudo.pkl
done
for i in 1 3;do
 (SELIDX=$i OUTTAG=compositionalc BEAMTAG=fix01lowidx SCANLM=/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz FULLVOCAB=1 TOPFREQ=1000 VASCALE=0.05 FORCEBACKOFF=exact ONEMODE=right BOUNDBACK=1 BROADK=5 TARGETK=500 VRESTART=0 FULLSPAN=1 ALLTARGETS=1 DUREXPLICIT=1 DURMAXR=12 DURROBUST=1 DURROBUSTCOEF=0.5 MORPHAUG=1 MORPHCAP=12 MORPHSEEDS=160 IWFILLER=1 NPEELS=3 NOUT=3 NOUTSHORT=10 NPEELSHORT=12 NUMBA_NUM_THREADS=2 PYTHONUNBUFFERED=1 timeout 900 python3 /tmp/eval_lattice_fullspan.py >/tmp/scancompositionalc-$i.out 2>/tmp/scancompositionalc-$i.err;echo compositionalc-$i-rerun) &
done
wait
echo rerun13-done
