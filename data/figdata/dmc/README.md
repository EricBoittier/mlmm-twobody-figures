# DMC convergence table (SI figure figS_dmc_convergence)
conv_table_final.csv = output of `python3 scripts/conv_table.py --md results/conv_table_final.md --csv results/conv_table_final.csv`
in training/acodcm_mp2/dmc/RESTART_2026-11-18/ (cluster-side), snapshot 19 Nov 2026. It reads checkpoints of unfinished runs too
(`done=False`; plotted as open markers). Repaired hole-transfer models, dt in au, f32 energies (earlier runs TF32 default; new runs highest).
D0 = De - (E0_dimer - 2 E0_mono)/349.755 cm-1 per kcal/mol; De ACO 5.6435, DCM 3.5621 kcal/mol; monomer E0 from 20k-walker runs.
Columns: E0 (cm-1), se (block SE), drift (first vs last quarter of production), N (nominal walkers), N_mean (mean active population).
Pending at snapshot: DCM dimer 100k/400k/1M (Slurm 274226/274230), dt scans (274227-29). Refresh the csv and rerun the script when they finish.
