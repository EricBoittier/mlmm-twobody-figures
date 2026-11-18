#!/bin/bash
# env (or untracked extract/completeness/.env): MM_RUNS (run root), SCI_HOST/SCI_USER (cluster ssh alias/user), MM_MS (figstyle location)
HERE=$(cd "$(dirname "$0")" && pwd); [ -f "$HERE/.env" ] && . "$HERE/.env"; export MM_RUNS SCI_HOST SCI_USER MM_MS
# Fig. 6/7 K_ow ML/MM/MM free-energy chains: frames 0-4 local (pc-studix 273901-04, ETA 21-22 Nov), frames 5-9 sciCORE (33268529-32).
# Re-runnable; rebuilds the reproducer inputs of Fig. 7 (make_fig07_simple.py reads frames_complete from the json: n frames, SE over frames, both legs; no other edit needed)
# 1. pull sciCORE chains (frames 5-9) into the local chain tree; 2. analyse frames 0-9 (only frames with ALL FOUR chains complete enter frames_complete);
# 3. copy json + csv to results/repro_data (reproducer layout) ; 4. print the Fig. 7 numbers.
set -u
A=$MM_RUNS/analysis/main_figs_completeness; F=$MM_RUNS/training/octanol/freeenergy; CH=$F/mlmm_chain/ft3sol_100
RD=$A/results/repro_data
rsync -a --include='*_f00[5-9]/' --include='*_f00[5-9]/**' --exclude='*' --exclude='*.dcd' $SCI_HOST:octanol_runs/pcs_kow_frames59/runs/ft3sol_100/ $CH/ --exclude='*.dcd'
(cd $F && python3 analyse_kow_multiframe.py --frames 0-9)
mkdir -p $RD/training/octanol/freeenergy/mlmm_chain/ft3sol_100 $RD/figdata/mwo_kow_lj
cp $CH/kow_results_multiframe.json $RD/training/octanol/freeenergy/mlmm_chain/ft3sol_100/
python3 $A/scripts/export_kow_csv.py $CH/kow_results_multiframe.json $RD/figdata/mwo_kow_lj/kowlj_ab_chains_frame0.csv
python3 - <<'PY'
import json,os
d=json.load(open(os.path.join(os.environ["MM_RUNS"], "training/octanol/freeenergy/mlmm_chain/ft3sol_100/kow_results_multiframe.json")))
a=d["aggregate"]; print("complete frames",d["frames_complete"],"logKow",a["logKow"],"dG_water",a["dG_water"],"dG_wetoct",a["dG_wetoct"],"(hard-coded in Fig.6 panel e text: dG_w -6.00, dG_o -4.57, logKow -1.07)"); print("partial",d["frames_partial"])
PY
echo "copy results/repro_data/* over <reproducer>/data/ then: python scripts/make_fig07_simple.py (Fig. 7).  NB Fig. 6 panel f carries the hard-coded text 'frame 0: -1.07' (make_fig06...:176)"
