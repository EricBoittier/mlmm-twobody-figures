#!/bin/bash
# One gas-monomer TRPMD/classical run. usage: run_trpmd_gas.sh TAG SEED ISO(H|D) P   env: STEPS (default 200000), DT (fs, 0.25), TS (traj stride, 8), DEV (cpu|gpu, cpu)
# Restartable: rerun continues from sim.restart.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); BUNDLE=$(dirname $HERE); source $BUNDLE/env.sh
TAG=$1 SEED=$2 ISO=$3 P=$4; STEPS=${STEPS:-200000} DT=${DT:-0.25} TS=${TS:-8} DEV=${DEV:-cpu}
if [ "$DEV" = cpu ]; then export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=; fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
R=$SCRATCH/trpmd_gas/$TAG; mkdir -p $R; cd $R; SOCK=tg-$TAG-$$
[ -f start.xyz ] || cp $BUNDLE/inputs/starts/gas_$ISO.xyz start.xyz
if [ -f sim.restart ]; then OLD=$(grep -o "<address>[^<]*</address>" sim.restart | head -1 | sed 's/<[^>]*>//g' | tr -d ' '); sed "s#$OLD#$SOCK#g" sim.restart > RESTART; START=RESTART
else sed -e "s#@SOCKET@#$SOCK#g" -e "s#@SEED@#$SEED#" -e "s#@P@#$P#g" -e "s#@STEPS@#$STEPS#" -e "s#@DT@#$DT#" -e "s#@TS@#$TS#g" $HERE/${TEMPLATE:-gas_trpmd.xml} > input.xml; START=input.xml; fi
echo "trpmd_gas tag=$TAG seed=$SEED iso=$ISO P=$P dt=$DT steps=$STEPS dev=$DEV host=$(hostname) slurm=${SLURM_JOB_ID:-} ck_sha=$(sha256sum $CK|cut -c1-12) start=$START $(date)" | tee -a info.txt
t0=$(date +%s)
$PY $BUNDLE/src/i-pi/bin/i-pi $START > ipi.log 2>&1 & IPID=$!
sleep 8
$PY $BUNDLE/src/i-pi/drivers/py/driver.py -m custom -P $BUNDLE/scripts/mono_gas_pes.py -u -a $SOCK -o "ckpt=$CK" > client.log 2>&1 & CLI=$!
rc=0; while kill -0 $IPID 2>/dev/null; do sleep 15
  if ! kill -0 $CLI 2>/dev/null && ! grep -q "Exiting cleanly\|SIMULATION: Exiting" ipi.log; then echo "WATCHDOG: client died $(date)" | tee -a info.txt; tail -3 client.log; kill $IPID; rc=1; break; fi; done
[ $rc = 0 ] && { wait $IPID; rc=$?; }; sleep 2; kill $CLI 2>/dev/null
N=$(grep -v '^#' sim.out | tail -1 | awk '{print int($1)}'); W=$(( $(date +%s)-t0 ))
echo "i-pi exit $rc steps=$N wall=${W}s -> $(python3 -c "print(f'{$N/max($W,1):.1f} steps/s, {1e3*max($W,1)/max($N,1):.1f} ms/step (incl. startup)')") $(date)" | tee -a info.txt
