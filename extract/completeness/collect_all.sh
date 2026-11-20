#!/bin/bash
# env (or untracked extract/completeness/.env): MM_RUNS (run root), SCI_HOST/SCI_USER (cluster ssh alias/user), MM_MS (figstyle location)
HERE=$(cd "$(dirname "$0")" && pwd); [ -f "$HERE/.env" ] && . "$HERE/.env"; export MM_RUNS SCI_HOST SCI_USER MM_MS
# Rebuild every completeness-campaign dataset (idempotent; safe on partial data).  Outputs: results/ (tables, SI figure) and results/repro_data/ (files in the reproducer's data/ layout).
#   bash $MM_RUNS/analysis/main_figs_completeness/collect_all.sh [--kow]
A=$MM_RUNS/analysis/main_figs_completeness
bash $A/collect.sh                       # sciCORE JAX-MD (+-1, N1 DCM:439, fill aco:379 r3 r4) + local CGenFF  ->  data/pm1, results/pm1_{series,summary,pairs}.csv, figSI_pm1_consistency.pdf
python3 $A/scripts/collect_density.py    # Fig 1a / 3a candidate density tables (pyCHARMM all replicas, JAX-MD replicas) + density_coverage.csv (which replicas span >= 500 ps)
python3 $A/scripts/rdf_npt.py            # NpT RDFs from the JAX-MD replicas (window t >= 100 ps)  -> repro_data/analysis/figure_uq_audit/data/rdf_blocks_jaxnpt.npz
[ "${1:-}" = "--kow" ] && bash $A/collect_kow.sh   # Fig 6/7 K_ow frames (slow: rsync + MBAR over all chains)
echo "--- progress (squeue)"; squeue -u $USER -h -o "%i %j %T %M" | grep -E "cgdcm|cg_(dcm|aco)|kow_chain|27415[5-8]"; ssh $SCI_HOST 'squeue -u $SCI_USER -h -o "%i %j %T %M" | grep -E "pm1_|fill_aco|n1_|n4_|kowW|kowO"'
