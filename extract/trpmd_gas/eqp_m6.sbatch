#!/bin/bash
# Equipartition of the M6 liquid reruns (308 DCM; velocities + positions every 20 fs). cl: physical velocities; pg6: centroid.
HERE=${SLURM_SUBMIT_DIR:-$(pwd)}; source $(dirname $HERE)/env.sh >/dev/null 2>&1; R=$SCRATCH/runs
for r in eqp_cl_A eqp_cl_B; do echo "=== $r"; $PY $HERE/eqp.py $R/$r/eqp.npz --vel $(ls $R/$r/sim.v*.xyz | head -1) --pos $(ls $R/$r/sim.x_*.xyz $R/$r/sim.x.xyz 2>/dev/null | head -1) --dt-fs 20 --win-ps 1 --fixcom & done
r=eqp_pg6_A; echo "=== $r"; $PY $HERE/eqp.py $R/$r/eqp.npz --vel $R/$r/sim.vc.xyz --pos $R/$r/sim.xcf.xyz --dt-fs 20 --win-ps 1 --fixcom &
wait
