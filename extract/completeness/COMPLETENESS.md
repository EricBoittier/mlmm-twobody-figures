# Main-figure completeness audit (agent 2, 19 Nov 2026 00:15; continues the stopped 18 Nov agent)

Scope: the nine figures of `figures/main/` in v0.tex (order of appearance): Fig 1 fig05_dcm, Fig 2 fig01_pbc_validation, Fig 3 fig06_acetone, Fig 4 fig09_dcmnet,
Fig 5 fig07_ir (being redesigned elsewhere: skipped), Fig 6 fig06_water_methanol_octanol, Fig 7 fig07_kow_lj, then fig02_data and fig03_engines (the SI-located
"main-dir" figures; the task calls them Fig 9 / engines). Matrix built from what the reproducer scripts actually LOAD (fresh clone, HEAD 0b0b40a),
not from MANIFEST.csv / README (both stale, see section 4). Nothing in the manuscript was edited.

Predecessor state found: `analysis/main_figs_completeness_2026-11-18/` held (C) fully built (box builder, sciCORE chain scripts, CGenFF runs, analyse_pm1.py) but NO COMPLETENESS.md
and no collectors for the figure panels. Its jobs (recorded, NOT duplicated): sciCORE `pm1_dcm_1..6` 33297977-82 and `pm1_aco_1..4` 33297983-86 (JAX-MD +-1 molecule, 500 ps,
H200 6 h links, MPS-packed), local CGenFF CHARMM `cg_{dcm,aco}{N-1,N,N+1}_s{1,2}` 274282-274293 (12 jobs, CPU `short`, 8 MPI, ~1.1 ns each, running, fastest ~25 ps/min).
Bug fixed in its analyser: `f["atomic_numbers"]` is an h5 ATTRIBUTE (`f.attrs`), the script skipped every JAX replica ("KeyError"), so every JAX row would have been empty.

## 1. Panel matrix (status = what the figure draws now; "covers" = job that completes it)

Legend: OK complete/adequate; SHORT; SINGLE (1 replica/trajectory); PEND (jobs queued); GAP (nothing queued); STALE (text/README out of date).

| Fig | panel | data source (read by script) | status / problem | what completes it | covers (job ids) |
|---|---|---|---|---|---|
| 1 DCM | a NpT density | figdata/dcm_aco/dcm_a_density.csv: pyCHARMM ML/MM r150 150 ps, s2 300 ps, s5 183 ps (stopped); CGenFF c1 2200 ps, shown to 500 | SHORT x3 (none spans 500 ps; s5 stopped; windows differ), SINGLE CGenFF; density disputed between engines (CHARMM 1.26 drifting, JAX-MD ~1.33) | >=3 pyCHARMM replicas x 500 ps from the stored start (new seeds); JAX-MD N1 3 x 1 ns (other engine, separate table, not pooled) | FILLED-QUEUED: pyCHARMM 274323-25 (this agent, 500 ps), slice 274322; N1 33294376-78; tuned tail 33294379-80; CGenFF: +2 replicas (cg_dcm439_s1,s2 274290-91, 1.1 ns) |
| 1 | b RDFs + RMC | dcm_b_rdf.csv: NVT (1.3255 g/cm3, 308 mol, 225 frames 604-1500 ps) ML/MM and CGenFF; rdf_blocks_{ml,cg}.npz; data/expt_rdf/dcm_{cc,clcl,hcl}.csv (digitised RMC/NX, Pothoczki 2010) | SINGLE trajectory each; NVT not NpT; refs shipped (digitised) | NpT RDFs from the JAX-MD replicas (collector rdf_npt.py, 5-block SE) once N1 finishes | PEND: N1 33294376-78 |
| 1 | c B2(T) | dcm_c_B2.csv (virial_B2 B2_table, lam_eps 1.2010) | OK (bootstrap SE); lam_eps 1.201 here vs 1.151 in Fig 7d (author decision F7) | - | - |
| 1 | d snapshot | renders/dcm439_36A_box.png | OK (raster) | - | - |
| 2 PBC | a | schematic in code | n/a | - | - |
| 2 | b image invariance | pbc_b_image_invariance.csv | SINGLE frame/liquid, 9 operations (caption states n) | more frames: GPU minutes (optional, not queued) | - |
| 2 | c NVE drift | pbc_c_nve_drift.csv from dcm/aco_nve_long.npz | CHARMM 1 ns, 1 run/liquid; JAX-MD curve withdrawn (dt-unit bug) | fixed-code JAX replicas (fig03_engines/S14) | DCM 274155 COMPLETED (3.7 h, rc 0), 274156 FAILED at 4 min (rc 98: JAX-MD 'molecule extent 2.470 A exceeds 2.375 A' guard on start f1, runs/dcm_jax_f1_rep_dtfix/nvt.log), 274157 and 274158 RUNNING (so far 3 of the 4 requested DCM replicas can finish; f1 needs a different start frame or seed: not resubmitted by me, owner = conservation agent); ACETONE JAX NOT RESUBMITTED (274031-33 held-admin on FAILED 274154: user must scancel+resubmit, command in 4) |
| 2 | d dimer scan | pbc_d_dimer_scan_ref_ml.csv + pbc_d_dimer_scan_cgenff_hybrid.csv (now real; no dummy) | deterministic single dimer geometry | - | - |
| 3 ACO | a NpT density | aco_a_density.csv: pyCHARMM s3 300 ps, s4, s5 500 ps (two-log runs, code switch to c52a1 at 72 ps), CGenFF c1 2200 | s3 SHORT (300 ps); s4/s5 have a 72 ps code switch (documented in aco_npt_live/data.json 'switch') | JAX-MD acetone:379 x 4 replicas 500 ps (pm1 r1,r2 + FILL r3,r4); pyCHARMM acetone is NOT feasible (300 ps took 39.6 h) | PEND: pm1_aco_1..4 33297983-86 (r1,r2); FILL 33299611-13 (r3,r4); CGenFF +2: 274284-85 |
| 3 | b RDFs | rdf_blocks_{ml,cg}.npz (ML/MM 225 frames NVT 266 mol, CGenFF 900 frames, 1 traj each, 5 blocks) | SINGLE traj; NVT 266-molecule 32 A box (not the 379-molecule NpT liquid) | NpT RDFs from JAX-MD acetone replicas (rdf_npt.py) | PEND (same jobs as 3a) |
| 3 | c B2(T) | aco_c_B2.csv | OK | - | - |
| 3 | d render | renders/aco379_36A_box.png | OK | - | - |
| 4 DCMnet | a render, b ESP RMSE, c dESP map (1 dimer), d,e,f histograms/shells | analysis/dcmnet_rescore/data, esp_polarization/data (PBE0/def2-TZVP, 120 acetone conformers, sciCORE 33243802/45) | OK for what is claimed (n=120; bootstrap bands); (c) single dimer (caption states) | liquid-phase learned charges are a separate study (not a Fig 4 panel) | learned-charges prod 33297589-720, 33297920-71 (not collected here) |
| 5 IR | all | - | SKIPPED (redesign elsewhere) | - | - |
| 6 mwo | a schedule, d/e schematics | mwo_a_schedule_v2.csv; schemes in code | OK; the scheme text carries HARD-CODED frame-0 numbers (dG_w -6.00, dG_o -4.57, logKow -1.07, make_fig06...:170-176) | edit when more frames land (collect_kow.sh prints the new numbers) | - |
| 6 | b dG_solv | mwo_b_dGsolv_dHvap.csv (ML/MM 1 chain; classical 3 replicas) | SINGLE ML/MM chain; ML/MM dHvap/rho rows user-supplied | Kow frames (below) are the methanol->octanol chains, not these | - |
| 6 | c slab mixing A(t) | mwo_c_mixing_At.csv: classical 3 runs; ML/MM original 7 (5 crashed), guard 3 (3 crashed) | GAP: ML/MM mixing statistics poor (n_alive>=3 band; original to 610 ps, guard to 237 ps) | new stable ML/MM slab runs (cost unknown, NOT estimated/queued: needs decision) | none |
| 6 | f overlap matrix | mwo_f_overlap_water_fwd.csv (1 chain, frame 0) | OK (diagnostic) | - | - |
| 6 | (README claims "K_ow frames 1-4 DUMMY") | fig6() does not read kowlj_ab_chains_frames1to4_dummy.csv (only the superseded fig7() in the same file does) | STALE README/MANIFEST: Fig 6 itself has no dummy data | fix README row (done in the reproducer commit, section 5) | - |
| 7 Kow | a render | octanol_kow_inset_meoh.png | OK | - | - |
| 7 | b,c dG_solv(methanol) water / wet octanol, logKow | kow_results_multiframe.json (frames_complete=[0]) read by make_fig07_simple.py; classical replicas csv | SINGLE frame (frame 0 only), SE over frames undefined; the script is data-driven: n frames / SE over frames switch on when frames_complete grows (no DUMMY anywhere) | frames 1-4 local, 5-9 sciCORE; then `collect_kow.sh` (rsync + analyse_kow_multiframe --frames 0-9 + csv/json export) | PEND: local 273901-02 (running 28 h), 273903_1-2 running, 273903_[3-4], 273904_1-2 running, 273904_[3-4] pending (ETA 21-22 Nov); sciCORE kowW 33268529 (+f59c 33268531), kowO 33268530 (+33268532) |
| 7 | d dHvap(T) DCM | kowlj_d_dcm_dHvap_T.csv (lam 1.1513, "excluded-run volume"; clean 1.201 variant exists as ..._rho1.260.csv) | STALE vs production lam_eps 1.201; no SE on fitted curve | clean-volume NpT isobaric dHvap = tuned-tail NpT (N4) + N1 | PEND: n4 33294379-80, n1 33294376-78 |
| 7 | e B2 vs lam_eps | kowlj_e_B2_vs_lambda_eps.csv | OK (endpoints only; the dummy lam scan file is not read by any script) | - | - |
| 8 data (fig02_data) | a-f | training npz (kind, r_com), parity npz, renders | OK (all 54,960/55,600 samples; 1 model, no seed ensemble) | seed ensemble = GPU-days, not costed | - |
| 9 engines (fig03_engines) | a force parity | engine_parity sp_*.npz (20 frames) | OK | - | - |
| 9 | b pressure | numbers TYPED INTO the script (per-frame pressures not saved) | GAP (hard-coded) | JAX-MD fd64 vs CHARMM per-frame pressure on stored frames (CPU/GPU minutes) | none |
| 9 | c NVE | dcm_nve_long.npz (CHARMM 1 ns only) | JAX-MD curve withdrawn | as Fig 2c | 274155-58 (DCM); acetone: user resubmit |
| 9 | d speed | numbers typed into the script | STALE vs new fd64 path (E2 stack, speed_2026-11-18) | speed agent's timings | none queued by me |

## 2. Prioritised gap list (what is still not "filled in")

1. DCM ML/MM NpT replicas short (150/300/183 ps) and density disputed between engines. FILL: 3 x pyCHARMM 500 ps from the stored start (this agent); JAX-MD N1 (queued).
2. Acetone ML/MM replica s3 is 300 ps; s4/s5 have a code switch. FILL: JAX-MD acetone:379 r1-r4 x 500 ps (pm1 r1,r2 + fill r3,r4). pyCHARMM acetone repeat is infeasible (0.18 ns/day).
3. K_ow chains: frame 0 only in Fig 7 (and frame-0 numbers hard-coded in Fig 6 scheme). Running (ETA 21-22 Nov local, sciCORE per Slurm); collector ready.
4. RDFs (Figs 1b, 3b) are single NVT trajectories. Collector rdf_npt.py builds NpT RDFs from the JAX replicas; deciding whether to replace the NVT curves is the author's.
5. Acetone JAX-MD conservation replicas (Fig 2c / 9c): not resubmitted; DCM replica 274156 (f1) failed on the molecule-extent guard. User must `scancel` + resubmit (section 4). DCM JAX replicas are running.
6. Fig 7d clean-volume dHvap (tuned-tail NpT 33294379-80, n4_prodBC is PENDING on MaxGRESPerAccount).
7. Fig 6c ML/MM slab-mixing statistics (crashed runs) and Fig 9b/9d typed-in numbers: nothing queued, no cost estimate; need a user decision.
8. CGenFF has one NpT replica in Figs 1a/3a: +2 replicas per liquid will exist from 274290-91 / 274284-85 (1.1 ns), usable as extra CGenFF replicas.

## 3. Jobs (ids, host, estimate, ETA). Budget ledger in H200-hour-equivalents

| job | what | host | estimate | ETA / state at 00:15 |
|---|---|---|---|---|
| 274322 cgdcm_slice3 | pyCHARMM DCM:439 NpT 3 ps timing slice + call-1 guard (seed 901) | pc-studix 4090/3090Ti/3090/2080Ti via watch_specs | 15 min | HELD for watcher (released when a GPU is free) |
| 274323/24/25 cgdcm500_s6/7/8 | pyCHARMM DCM:439 NpT 500 ps, seeds 66/77/88, start val_starts/dcm_npt36_last.crd, launcher mp2_md_val_seed.sh (same recipe as accepted s2/s5), in-job guards: call-1 virial trace -1392.20+-1, projected wall <= 44 h | pc-studix (no 5090, no gpu01/05/07-12) | measured 21 ps/h (300 ps/14 h, old replica) -> ~24 h each = ~72 consumer-GPU-h = ~20 H200-eq (assuming H200 ~3.5x a 3080/2080Ti; time from slice) | HELD; ETA +1 to +2.5 days after release |
| 33299611-13 fill_aco379_1..3 (SUPERSEDED, unminimised protocol: user should scancel, section 4) | JAX-MD acetone:379 r3,r4, 500 ps, pm1 protocol (fd64, E0 stack, MPS 2 procs), 3 afterany links of h200-6hours | sciCORE h200 | <= 3 x 5.9 = 17.7 H200-h cap; expected 8-12 | PENDING (Priority) |
| (predecessor) 33297977-82, 33297983-86 | +-1 JAX-MD | sciCORE h200 | <= 6 x 5.9 + 4 x 5.9 = 59 H200-h cap | 33297977 and 33297983 RUNNING since 23:14/23:25; rest on Dependency |
| (predecessor) 274282-93 | CGenFF +-1 | pc-studix CPU short | CPU only | running; DCM at 700 ps of 1100 at 00:00 |
| (other agents, not touched) | Kow 273901-04, 33268529-32; N1 33294376-80; DCM JAX 274155 done, 274156 FAILED, 274157-58 running; learned charges 33297589-971; DMC 274226-30 | | | |

New H200-eq requested by THIS agent: <= 18 (sciCORE cap) + ~20 (CHARMM, to be re-timed by slice 274322) = ~38, inside the 80. Counting the predecessor's pm1 chains (<= 59) the campaign cap is ~97;
the real use will be lower (chains stop when 500 ps is reached). If the slice shows the CHARMM jobs need > 44 h each the in-job rate guard stops them (rc 6) and nothing is wasted beyond ~1 h.
RATE CONCERN (not yet resolved): the first pm1 records show 0.15-0.2 ns/day per process at 6-way MPS during the initial box shrink (repeated pair-list refit = recompilation, +1 molecule starts at P_meas +-1e4 atm). If the
steady rate stays < ~0.9 ns/day the 4 (acetone) or 6 (DCM) links will NOT reach 500 ps; the collector then reports the true t_end (density_coverage.csv, pm1_summary t_end_ps_min). Add links with the command in section 4.

## 4. Commands for the user

Cancel / resubmit (I cannot scancel):
```
# acetone JAX conservation replicas (held on FAILED 274154), from the 19 Nov record
cd /mmhome/boittier/home/metatomic-runs/analysis/conservation_fp64 && scancel 274031 274032 274033 && for k in 0 1 2; do sbatch --parsable --constraint="RTX3090|RTX3090Ti|RTX4090|RTX5090" --exclude=gpu10,gpu11 --mem=28G -t 1-00:00:00 -J cons_jax_aco_$k -o logs/rep_jax_aco_f$k.%j.log scripts/rep_sbatch.sh jax aco $k 15 40 rep_dtfix; done
# only if the CHARMM slice shows < 15 ps/h on every eligible GPU: cancel the 500 ps jobs (they self-stop at projected > 44 h anyway)
scancel 274323 274324 274325
# superseded unminimised acetone fill (same replica names r3,r4 as nothing else now, but useless protocol):
ssh scicore 'scancel 33299611 33299612 33299613'
```
Extend the pm1 chains if the monitored rate says 500 ps is not reached (run after the last link ends; each adds 5.9 h of 6 processes):
```
ssh scicore 'cd ~/pm1_2026-11-19 && sbatch -p h200 --qos h200-6hours -t 5:55:00 -J pm1_dcm_7 --dependency=afterany:33297982 --export=ALL,GROUP=dcm,TOTAL_PS=500,SEG_PS=50,STOP_AFTER_S=19500 -o logs/dcm_%j.out pack_pm1.sbatch'
ssh scicore 'cd ~/pm1_2026-11-19 && sbatch -p h200 --qos h200-6hours -t 5:55:00 -J pm1_aco_5 --dependency=afterany:33297986 --export=ALL,GROUP=aco,TOTAL_PS=500,SEG_PS=50,STOP_AFTER_S=19500 -o logs/aco_%j.out pack_pm1.sbatch'
```
(chain_pm1.sh skips finished segments, so a repeat link resumes where the previous stopped.)
Release held GPU jobs manually if the watcher is slow: `scontrol release 274322` (slice) then `274323 274324 274325`.

## 5. Collectors (all idempotent; outputs in results/repro_data/ mirror the reproducer's data/ layout; copy over data/ then run the figure script)

`bash ~/metatomic-runs/analysis/main_figs_completeness_2026-11-18/collect_all.sh [--kow]`:
- `collect.sh` (predecessor + fixed analyser): sciCORE JAX-MD (N1 DCM:439 x3, pm1 +-1, fill aco379 r3,r4) + local CGenFF -> data/pm1, results/pm1_{series,summary,pairs}.csv, figSI_pm1_consistency.pdf (SI table/figure, palette figstyle.ROLE).
- `scripts/collect_density.py` -> repro_data/figdata/dcm_aco/{dcm,aco}_a_density_charmm_all.csv (pyCHARMM, tag mlmm, includes the new 500 ps repeats) and `{dcm,aco}_a_density_jaxmd.csv` (tag jaxmd, NOT pooled: the figure script pools every "mlmm" row, so the engines stay in separate files); results/density_coverage.csv (t_end, spans>=500 ps, window and last-100-ps means). Verified: reproduces the shipped r150/s2/s5 and aco series (last-100-ps means 1.2492/1.2748/1.2604 and 0.8210/0.8190/0.8197).
- `scripts/rdf_npt.py` -> repro_data/analysis/figure_uq_audit/data/rdf_blocks_jaxnpt.npz (5-block SE; DCM C-C, Cl-Cl, H-Cl, COM; ACO C(O)-C(O), O-O, O-H(methyl), COM; same 0.1 A grid as rdf_blocks_{ml,cg}.npz). Tested on 100 frames of N1 (DCM first maxima C-C 4.55, Cl-Cl 3.85 A).
- `collect_kow.sh` -> repro_data/training/octanol/freeenergy/mlmm_chain/ft3sol_100/kow_results_multiframe.json + repro_data/figdata/mwo_kow_lj/kowlj_ab_chains_frame0.csv (all complete frames; export verified byte-identical to the shipped frame-0 table). Fig 7 then redraws with n frames; Fig 6's scheme text must be edited by hand with the printed dG_w, dG_o, logKow.
Reproducer commit (EricBoittier/mlmm-twobody-figures): collectors under `extract/completeness/`, README Fig 6 row corrected (no dummy data in Fig 6; Fig 7 data-driven).

## 6. +-1 molecule consistency (C): status
Boxes: DCM 438 (drop last molecule), 440 (insert a copy at the largest void, orientation maximising min distance: 3.06 A), acetone 378 / 380 (2.33 A), same 36.3/35.5 A boxes; JAX-MD 500 ps x 3 (DCM) / x 2 (ACO) per N plus N1 (439, 3 x 1 ns) and acetone-379 x 4; CGenFF CHARMM 2 x 1.1 ns per N. Pre-registered criterion |z| <= 2 on the density, E_pot/molecule, P (CGenFF finished-so-far: DCM 440 vs 439 density z=+3.1 and E_pot z=-3.4 on 630 ps of 2 replicas: PRELIMINARY, replicas still running, window t >= 100 ps, SE autocorrelation-corrected; to be re-evaluated at the end of the runs); RDF first maxima from JAX replicas only (CGenFF DCDs are on disk in cgenff/runs/*/prod.dcd; not analysed). Start-up transient: all +-1 JAX starts re-box 0.82 -> 0.86 (acetone) within 3 ps (P_meas of the unrelaxed insert spikes to +-1e4 atm for the first ps); first 100 ps excluded.
Final table/figure: `results/pm1_summary.csv`, `pm1_pairs.csv`, `figSI_pm1_consistency.pdf` after `collect_all.sh`.

## 7. Caveats
- Engine choice: the new pyCHARMM repeats keep the accepted-replica code (mmml-val-rewrap, c52a1, float32 ML); JAX-MD fills use the fixed code, fd64 (JAX_ENABLE_X64, highest precision).
- The CHARMM repeats are INDEPENDENT velocity draws from the SAME stored start, not new starting structures: they test drift/stationarity but share the start.
- MANIFEST.csv / README of the reproducer are stale in places (dummy files for frames 1-4, 'dcmnet b dummy', 'pbc d dummy' no longer read by any script; aco_b_rdf.csv row says ML only but the figure uses rdf_blocks_{ml,cg}).

## 8. LATE FINDINGS (19 Nov 00:45; these change what the queued jobs will deliver)
1. ACETONE JAX-MD NpT STARTS ARE UNSTABLE WITHOUT MINIMISATION. pm1 production (zero minimisation, as in the N1 flags): aco380_r2 died at 0.1 ps ("Molecule 369 has dissociated"), aco380_r1 at 4.1 ps (T 356 K), aco379_r2 at 5.1 ps (T 352 K, rho 0.945, P_meas +3e4 atm). Their chains print "seg 0 failed" and exit; aco378_r1,r2, aco379_r1 are still alive but have written no record since 23:48 (recompilation after each "pair list refit: box shrank"). So the +-1 acetone comparison currently has 0 alive N=380 replicas and 1 of 2 at N=379. REMEDY submitted (this agent): `npt_pm1m.sh`/`chain_pm1m.sh`/`pack_fillm.sbatch` = same flags + 200 FIRE steps on the FIRST segment only. Slice 33300132 (4 ps, 4 replicas, h200-30min) and production chain 33300133-35 (h200-6hours x3): aco379 and aco380, 2 replicas each, 500 ps, written to runs/prod/aco{379,380}_r5,_r6 (renamed in chain_pm1m.sh so they cannot collide with 33299611-13). If minimisation does not cure it the replicas die in minutes (cheap) and acetone-380 / second acetone-379 replica remain unavailable: then the +1 acetone box needs the NVT-first start of ACETONE_JAX_START.md (5 ps NHC NVT then NpT). DCM +-1 starts (438: 3.06 A insertion gap for 440) ran 3 ps cleanly in the slice and the first segments are running.
2. DCM DENSITY IN JAX-MD (N1, 439 molecules, lambda_eps 1.0, 3 replicas) IS NOT STATIONARY AND RISES PAST 1.40: replica densities every 10 ps: r1 1.326, 1.306, 1.315, 1.306, 1.337, 1.325, 1.344, 1.362, 1.374, 1.360, 1.389 (100 ps), 1.406, 1.419 (120 ps); r2 ... 1.395 (100), 1.398, 1.436 (120); r3 ... 1.362 (100), 1.364, 1.359 (120). Experiment 1.316. The earlier "JAX-MD ~1.33" came from the first ~45 ps. The CHARMM replicas drift DOWN (1.29 -> 1.25) and N1 drifts UP: the disputed density is not settled by either engine at 100-300 ps; the 1 ns N1 and the 500 ps pyCHARMM repeats are the right data to decide, nothing new to submit (do not duplicate; the i-PI and P(rho) runs of other agents are the independent tests).
3. SEGMENT HANDOFF CHECKED (N1 seg000 -> seg001, 100 ps): velocities are kept (handoff "Velocities in handoff True"; T 304/294/304 K at the end of seg000, 306/290/304 K at the start of seg001; density continuous 1.3888 -> 1.3887). The T=0 / discarded-velocity bug is the NVT->NVE path of the conservation code, not the NpT --continue-velocities chain on sciCORE.
4. FIXED in analyse_pm1.py: P and RDF windows now use t >= 100 ps like density/E_pot (before, P fell back to all rows and the RDF dropped only the first fifth of the segments, so start-up spikes of +-1e4 atm entered the +-1 comparison); reading `f["atomic_numbers"]` (attribute) fixed.
5. FIXED: K_ow rsync now restricted to *_f00[5-9]/ (sciCORE tree checked: only f005-f008 exist, no name collisions with the local f000-f004 chains); CHARMM jobs 274322-25 now carry Features=RTX4090|RTX3090Ti|RTX3090|RTX2080Ti (they had none).
6. "Fig 6 DUMMY": verified by text extraction (`gs -sDEVICE=txtwrite`) that none of the nine PDFs in ~/6af46c5b96bf2904683cc45b/figures/main contains the word DUMMY (manuscript commit cb56c08 state); the "K_ow frames 1-4 DUMMY" statement in the task brief and the reproducer README was already stale: the K_ow figure (Fig 7) simply draws frame 0 only. README corrected in the reproducer.
7. Early JAX-MD acetone densities (0.84-0.89 within the first 3-5 ps, P_meas +1e4 atm spikes) are above CHARMM's 0.82: the Fig 3a JAX fill is conditional on the engines agreeing once the replicas are stationary; I keep the engines in separate files (collect_density.py) and do not pool them.
8. pm1 reach is unresolved: the DCM chain logs/h5 had not advanced since 23:47 at 00:08 (log buffered; h5 mtime stale for dcm438_r1 / dcm440_r2); check `ssh scicore "ls -la --time-style=+%T ~/pm1_2026-11-19/runs/prod/*/seg*/pbc_npt_jaxmd_npt.h5"` at the next look. If a replica's h5 does not grow for 30 min while the job is RUNNING, the process is stuck in recompilation and the chain (which restarts an unfinished segment from scratch) will never finish a 50 ps segment: then re-submit with SEG_PS=25.
