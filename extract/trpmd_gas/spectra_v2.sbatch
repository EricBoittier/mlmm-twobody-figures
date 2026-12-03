#!/bin/bash
# Spectra of the gas TRPMD/classical runs (dipoles on the GPU). Output: $SCRATCH/trpmd_gas/spec_<group>.npz + logs.
HERE=${SLURM_SUBMIT_DIR:-$(pwd)}; cd $HERE; BUNDLE=$(dirname $HERE); source $BUNDLE/env.sh
S=$SCRATCH/trpmd_gas; cd $S
for g in v2_trpmd_H_P32 v2_trpmd_D_P32 v2_cl_H_P1 v2_cl_D_P1; do
  echo "== $g"; $PY $HERE/spectra.py spec_$g.npz ${g}_s* --discard-ps 5 --maxlag-ps 2 2>&1 | grep -v -i warning
done
echo "=== equipartition (5 ps windows)"
for r in v2_*; do $PY $HERE/eqp.py $r/eqp.npz --vel $r/sim.vc.xyz --pos $r/sim.pos_*.xyz --dt-fs 2 --win-ps 5 --fixcom 2>&1 | grep -E "sim.vc|second half" & done; wait
