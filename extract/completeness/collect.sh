#!/bin/bash
# env (or untracked extract/completeness/.env): MM_RUNS (run root), SCI_HOST/SCI_USER (cluster ssh alias/user), MM_MS (figstyle location)
HERE=$(cd "$(dirname "$0")" && pwd); [ -f "$HERE/.env" ] && . "$HERE/.env"; export MM_RUNS SCI_HOST SCI_USER MM_MS
# Pull all runs of the main-figure completeness campaign into data/ and run the analyses.  Safe to re-run (rsync).  Run from anywhere:
#   bash $MM_RUNS/analysis/main_figs_completeness/collect.sh
set -u
A=$MM_RUNS/analysis/main_figs_completeness; D=$A/data/pm1; mkdir -p $D
# (1) JAX-MD +-1 molecule NpT (sciCORE), keep h5/run.log/info/manifests only (no geometry dumps)
for r in $(ssh $SCI_HOST 'ls ~/pm1_2026-11-19/runs/prod 2>/dev/null'); do
  rsync -a --include='*/' --include='info.txt' --include='run.log' --include='pbc_npt_jaxmd_npt.h5' --exclude='*' $SCI_HOST:pm1_2026-11-19/runs/prod/$r/ $D/jax_${r}/
done
# (2) N1 DCM N=439 control (3 x 1 ns, lambda_eps=1.0), same files
for r in 1 2 3; do rsync -a --include='*/' --include='info.txt' --include='run.log' --include='pbc_npt_jaxmd_npt.h5' --exclude='*' $SCI_HOST:dcmnet_esp/n1n4/runs/prod/dcm_eps1.000_r$r/ $D/n1_dcm439_r$r/; done
# (3) CGenFF CHARMM +-1 (local, pc-studix)
for d in $A/cgenff/runs/*/; do b=$(basename $d); m=${b%%_s*}; s=${b##*_s}; mkdir -p $D/cgenff_${m}_s$s; [ -f $d/run.out ] && cp -u $d/run.out $D/cgenff_${m}_s$s/; done
# (4) analysis (series/summary/pairs csv + SI figure)
python3 $A/scripts/analyse_pm1.py
# (5) K_ow frames 5-9 from sciCORE into the local chain tree, then the multiframe analysis (frames 0-9)
CH=$MM_RUNS/training/octanol/freeenergy/mlmm_chain/ft3sol_100
rsync -a --include='*_f00[5-9]/' --include='*_f00[5-9]/**' --exclude='*' --exclude='*.dcd' $SCI_HOST:octanol_runs/pcs_kow_frames59/runs/ft3sol_100/ $CH/
echo "K_ow: now run  cd $MM_RUNS/training/octanol/freeenergy && python3 analyse_kow_multiframe.py --frames 0-9   (see script header; then re-export figdata/mwo_kow_lj/kowlj_ab_chains_*.csv for the reproducer)"
