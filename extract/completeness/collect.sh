#!/bin/bash
# Pull all runs of the main-figure completeness campaign into data/ and run the analyses.  Safe to re-run (rsync).  Run from anywhere:
#   bash ~/metatomic-runs/analysis/main_figs_completeness_2026-11-18/collect.sh
set -u
A=~/metatomic-runs/analysis/main_figs_completeness_2026-11-18; D=$A/data/pm1; mkdir -p $D
# (1) JAX-MD +-1 molecule NpT (sciCORE), keep h5/run.log/info/manifests only (no geometry dumps)
for r in $(ssh scicore 'ls ~/pm1_2026-11-19/runs/prod 2>/dev/null'); do
  rsync -a --include='*/' --include='info.txt' --include='run.log' --include='pbc_npt_jaxmd_npt.h5' --exclude='*' scicore:pm1_2026-11-19/runs/prod/$r/ $D/jax_${r}/
done
# (2) N1 DCM N=439 control (3 x 1 ns, lambda_eps=1.0), same files
for r in 1 2 3; do rsync -a --include='*/' --include='info.txt' --include='run.log' --include='pbc_npt_jaxmd_npt.h5' --exclude='*' scicore:dcmnet_esp/n1n4/runs/prod/dcm_eps1.000_r$r/ $D/n1_dcm439_r$r/; done
# (3) CGenFF CHARMM +-1 (local, pc-studix)
for d in $A/cgenff/runs/*/; do b=$(basename $d); m=${b%%_s*}; s=${b##*_s}; mkdir -p $D/cgenff_${m}_s$s; [ -f $d/run.out ] && cp -u $d/run.out $D/cgenff_${m}_s$s/; done
# (4) analysis (series/summary/pairs csv + SI figure)
python3 $A/scripts/analyse_pm1.py
# (5) K_ow frames 5-9 from sciCORE into the local chain tree, then the multiframe analysis (frames 0-9)
CH=~/metatomic-runs/training/octanol/freeenergy/mlmm_chain/ft3sol_100
rsync -a --include='*_f00[5-9]/' --include='*_f00[5-9]/**' --exclude='*' --exclude='*.dcd' scicore:octanol_runs/pcs_kow_frames59/runs/ft3sol_100/ $CH/
echo "K_ow: now run  cd ~/metatomic-runs/training/octanol/freeenergy && python3 analyse_kow_multiframe.py --frames 0-9   (see script header; then re-export figdata/mwo_kow_lj/kowlj_ab_chains_*.csv for the reproducer)"
