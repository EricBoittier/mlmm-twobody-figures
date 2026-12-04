#!/bin/bash
#SBATCH -J liqspec -A cosmo -p rtx6000 --gres=gpu:1 -c 8 --mem=40G -t 01:00:00
# Spectra of the liquid TRPMD runs (one run per task). usage: sbatch [--array=0-3] liqspec.sbatch [extra args]
HERE=${SLURM_SUBMIT_DIR:-$(pwd)}; cd $HERE; BUNDLE=$(dirname $HERE); source $BUNDLE/env.sh
R=$SCRATCH/runs; RUNS=(trliq_A_H trliq_B_H trliq_A_D trliq_B_D); r=${RUNS[${SLURM_ARRAY_TASK_ID:-0}]}
mkdir -p $SCRATCH/liqspec
$PY $HERE/liqspec.py $SCRATCH/liqspec/spec_${r}${TAG}.npz $R/$r "$@" 2>&1 | grep -v -i warning
