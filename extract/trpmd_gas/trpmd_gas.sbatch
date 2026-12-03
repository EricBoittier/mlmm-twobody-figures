#!/bin/bash
# Runs every line of a run list (TAG SEED ISO P) in parallel on one node (one GPU allocated; DEV=cpu runs the monomers on CPU cores).
# usage: sbatch [opts] trpmd_gas.sbatch LIST     (LIST: runs.tsv or smoke.tsv)
HERE=${SLURM_SUBMIT_DIR:-$(pwd)}; cd $HERE
LIST=${1:-runs.tsv}
while read TAG SEED ISO P DEVX; do [ -z "$TAG" ] || [[ "$TAG" == \#* ]] && continue
  DEV=${DEVX:-${DEV:-cpu}} bash ./run_trpmd_gas.sh $TAG $SEED $ISO $P > logs/$TAG.log 2>&1 &
done < $LIST
wait; echo "all done $(date)"
