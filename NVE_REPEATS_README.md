# 1 ns NVE repeats for Fig. 1(b) top (fig:pbc) — status 20 Nov 2026, ~15:45

Run directory: `/mmhome/boittier/home/metatomic-runs/analysis/nve_1ns_repeats/` (scripts/, starts/, runs/, logs/,
`jobs_submitted.txt` = full job ledger incl. failures, `manifest.json` = the production runs that count).
Nothing committed; v0.tex untouched.

## Target
3 runs per liquid = the existing 1 ns run (r0, `pbc_c_nve_drift.csv`) + 2 repeats, all CHARMM/MLpot, same model and code.

## Engine / recipe (every repeat)
CHARMM/MLpot, code tree `mmml-livebox` b1d23f655 (the tree of the original runs, clean), checkpoint
`training/acodcm/{dcm,aco}_omol_l_A_v2_best.json`, CHARMM `charmm_npr256_virial`, default environment (no
JAX_ENABLE_X64/MMML_ML_DTYPE/MATMUL env vars: x64 switched on in-process, ML float32), MMML_MLPOT_STRAIN_VIRIAL=1,
dt 0.5 fs, same md-system flags as `training/acodcm/long_nve.sh` (ACO with `--mm-switch-width 4.5` as its original).
NOT the JAX-MD fast path. Differences from r0: start structure (below) and Boltzmann velocities at 300 K (r0: minimized
box, 545 K). Launchers: `scripts/nve_rep_v2.sh` (ACO r1/r2), `nve_rep.sh` (DCM r1), `nve_rep_v4.sh` (DCM s1248; v4 = v2 +
seed argument, otherwise identical).

## Production jobs (manifest.json)
| liquid | run | job | GPU | start (all distinct) | ms/step | ETA (wall) |
|---|---|---|---|---|---|---|
| DCM | r0 | (Sep) | – | model_petmin.crd, 545 K | – | done |
| DCM | r1 | 274618 | gpu09 5090 | NVT frame t = 604 ps, seed 201 | 42 | ~21 Nov 13:30 |
| DCM | s1248 | 274647 | gpu08 5090 | NVT frame t = 1248 ps + rigid PBC translation, seed 223 | ~42 | ~21 Nov 15:00 |
| acetone | r0 | (Sep) | – | model_petmin.crd, 545 K | – | done |
| acetone | r1 | 274623 | gpu08 5090 | NVT frame t = 400 ps, seed 211 | 128 | ~23 Nov 14:00 |
| acetone | r2 | 274626 | gpu04 3090 Ti | NVT frame t = 952 ps, seed 212 | 277 | ~27 Nov 01:00 (6.4 d of the 8 d limit; no restart) |

Rates from DYNA step counts over 831 s on 20 Nov. DCM frames are from `acodcm_store/traj/dcm_nvt_long.npz`, acetone from
`aco_nvt_long.npz` (via conservation_fp64/starts/aco_wrap_f{4,7}.crd; f4/f7 were never run there).

### Evidence that the starts differ
All starts are frames of ONE equilibrated 32 Å NVT trajectory per liquid (same model, box, N), not separately packed
systems; they are ≥ 300 ps apart (DCM 604/1248 ps; acetone 400/952 ps) and their atom-wise minimum-image RMSDs are at the
fully decorrelated limit (≈ L/2): DCM r1–s1248 15.9 Å, r0 start vs r1 15.9 Å and vs s1248 15.9 Å; acetone r1–r2 15.8 Å, vs r0 16.2/16.2 Å
(`starts/meta.json`, recompute with `scripts/make_starts.py` / `search_shift.py`). Each has its own velocity seed. No
running job reuses a start with new velocities. None of the frames is used by the bottom-panel replicas
(conservation_fp64: DCM 700/900→1452/1100/1300, acetone 300/500/700).

## What went wrong and how it was fixed (disclose)
1. gpu09 2nd RTX 5090 fails JAX init (rc 75: 274614/15/19/24, 274621/22 first attempt) → excluded (gpu10/11 also excluded).
2. ACO slice 274617 rc 2: launcher lacked `--mm-switch-width 4.5` → v2 launcher.
3. **DCM starts r2 (t = 1352 ps, 274620), r2b (1400 ps, 274625) and r3 (1500 ps, screen 274627) aborted ~150–200 NVE steps
   in (rc 86: "Molecule extent 2.38–2.41 Å > 2.375 Å", the MM pair-list guard).** Cause found: at setup the engine
   (md_handoff.rewrap_charmm_pbc_molecules, livebox b1d23f655) COM-wraps the box and then rigidly shifts every
   boundary-straddling molecule inward by up to ~1.5 Å (DCM) / ~2.1 Å (acetone), i.e. not a lattice vector. On an
   equilibrated liquid frame this moves 55–75 molecules and creates contacts of 1.0–1.4 Å (the log's "Pre-MLpot geometry gate"
   value), which the pre-dynamics FIRE repair then relaxes. `scripts/predict_nudge.py` reproduces every gate line exactly.
   Every DCM start whose post-nudge worst H–Cl contact was ≤ 1.40 Å died (r2 1.356, r2b 1.326, r3 1.401, and conservation frame 1);
   the r0 start (model_petmin) is barely touched (0.13 Å).
4. Pre-declared selection rule (`scripts/search_shift.py`, written before the new slices): for each candidate frame, 300 seeded
   random rigid translations (exact under PBC) → keep the one maximising the post-nudge worst contact; eligible if ≥ 1.60 Å;
   frames in order 1052, 1248, 1172 ps; accept the first eligible frame whose 1 ps slice completes with the engine's post-repair
   force gate passing. Results: s1052 eligible (1.965 Å) but gate 2.01 eV/Å (fail by 0.01; slice 274630); **s1248 eligible
   (1.861 Å), gate pass (0.98 eV/Å), slice 274632 → production 274647**. (s604 = r1's frame re-translated: 1.899 Å, gate
   2.00 eV/Å, slice 274631; not used.) This is selection on the stability panel and must be disclosed (SI paragraph below).
5. Runs that were NOT replaced (decision for the user):
   * DCM r1 (274618): post-nudge contact 1.083 Å (H–H) fails the 1.60 Å rule, but its repair converged (13.3 → 0.97 eV/Å, gate
     passed), T = 299 K, running stably. Kept (started 1 h before the cause was known). Re-running it from s604 would cost ~23 GPU-h.
   * Acetone r1/r2: no rigid translation gives an eligible acetone start (best of 300: 400 ps 1.107, 952 ps 1.169, 200 ps 1.132,
     852 ps 1.191 Å, `starts/search_aco.json`), so the bounded search failed; the running starts were kept. Their nudged starts
     (contacts 1.066 / 1.042 Å) are only partly repaired (FIRE 10.5 → 10.1 eV/Å for r1; 11.0 → 3.5 for r2; gate failed, run
     continues only because of `--allow-high-grms`, as in the original recipe), so the released strain heats them: mean T
     318 K (r1, first 9 ps) and 305 K (r2, 2 ps) vs 282.4 K for acetone r0 and ~299 K for DCM r1. Drift is compared at different
     temperatures. Options: (a) keep and state T per run; (b) a heat (Bussi 300 K) stage before NVE, as the conservation
     replicas, for all repeats; (c) a fixed engine tree (conservation tree rewraps by exact lattice vectors) — would change the
     engine of the panel, not recommended.

## Figure
`scripts/make_figs_pbc_charges_ir.py` fig2 top: every time it runs it calls `scripts/nve_repeats_to_csv.py`'s `sync()`, which
rewrites `data/figdata/pbc_charges_ir/pbc_c_nve_drift_rep_<mol>_<rk>.csv` from the live run.log of each manifest run (only
manifest runs, so failed/screen runs can never appear; partial runs are written with `complete=0`). Runs shorter than 0.1 ns are
not plotted yet. n = 1 per liquid: the original plot. n ≥ 2: thin line per run (each referenced to its own fit intercept), bold mean,
±1 SD and ±SE bands (`figstyle.repeats_band`; mean/bands only where ≥ 2 runs cover t), black line = mean slope with a ±SE band,
legend "liquid: mean ± SE [per-run slopes, r0 first]" in 10⁻⁴ kcal mol⁻¹ ns⁻¹; title "1 ns, CHARMM/MLpot, 3 runs each" (engine of
every trace; with mixed engines the engine goes on each liquid's line; with unequal n, n goes on each line). While runs are
incomplete their traces stop short of 1 ns and the script prints `NVE 1 ns panel: PARTIAL`; the final figure must not be made
until all runs are complete. Tested with synthetic CSVs (n = 3 complete, n = 3 partial, n = 2/1): text-overlap check [] in all.
Current output (20 Nov 15:45): repeats < 0.1 ns → panel still shows r0 only; overlap check [].
Label change at line ~235 ("solute ML (orange) … blue-green") kept as requested.

## How to finalise
1. `squeue -u boittier | grep nve1ns`; when a job ends check `runs/<name>/.done` says `rc=0` and run.log has "NVE complete".
   If acetone r2 (274626) dies or runs out of time, there is no restart: resubmit on a 5090 (`scripts/nve_rep_v2_sbatch.sh aco r2 …`
   from a new start — not the same start).
2. `cd ~/mlmm-twobody-figures && python3 scripts/make_figs_pbc_charges_ir.py --only fig2` (no PARTIAL line; overlap []);
   read the printed per-run and mean ± SE slopes and per-run T into the caption/SI text below.
3. Rebuild v0.pdf per the push rule.

## Proposed caption text, fig:pbc (b) top (replace "Top: the 1~ns … (moving-block bootstrap).")
Top: 1~ns CHARMM/MLpot NVE runs, three per liquid (DCM solid, acetone dashed) from independent starts, each referenced to the
intercept of its own linear fit for $t\geq0.05$~ns (hatched, excluded); thin lines, runs; bold line, mean; light band, $\pm$1 SD
between runs; dark band, $\pm$SE of the mean; black line, mean slope with a $\pm$SE band; numbers, mean $\pm$ SE of the per-run
slopes with the per-run slopes in brackets.

## Proposed SI paragraph text, "Main-text Figure~\ref{fig:pbc}" (b), replacing "one CHARMM/MLpot run per liquid … (moving-block bootstrap SE)."
(b) DCM 308, acetone 266 molecules; three CHARMM/MLpot runs per liquid in the default environment, in which JAX x64 is enabled
in-process and single points agree with float64 to $\le5.5\times10^{-7}$~\kcal\ per molecule; 0.5~fs steps. The first run per
liquid started from a minimized box with 545~K Boltzmann velocities; the two repeats started from frames of the 1~ns 32~\AA\ NVT
production trajectory at least 300~ps apart (DCM 604 and 1248~ps, acetone 400 and 952~ps; atom-wise minimum-image RMSD between
starts 15.8--16.5~\AA, i.e. uncorrelated) with 300~K Boltzmann velocities and their own seeds. At set-up the engine shifts
molecules that straddle the cell boundary rigidly inward; on liquid frames this creates contacts of 1.0--1.4~\AA, which are relaxed
by the pre-dynamics repair minimization. Three DCM frames (1352, 1400, 1500~ps) whose shifted geometry left H$\cdots$Cl contacts
$\le1.40$~\AA\ aborted within 0.1~ps (molecular extent above the pair-list margin); the second DCM repeat was therefore taken from
the first frame, in a pre-declared order, for which a rigid translation of the whole box (exact under periodic boundaries) keeps
all contacts $\ge1.6$~\AA\ and the post-repair force check passes. No such translation exists for the acetone frames, whose
repaired starts release strain energy, so that the acetone repeats equilibrate at [T1] and [T2]~K (first run 282~K, DCM
[T]~K). Linear fits for $t\ge0.05$~ns give per-run slopes of [a, b, c] (DCM) and [d, e, f] (acetone), mean $\pm$ SE over runs
[x $\pm$ y] and [u $\pm$ v] $\times10^{-4}$ kcal\,mol$^{-1}$\,ns$^{-1}$ per molecule; the moving-block bootstrap SE of the single
runs is [..]. All other NVE runs, precisions and replicas are in SI Figures~\ref{si:fig:cons} and~\ref{si:fig:cons2}.
(Also update main text l.470: "(one run per liquid; …)" → three runs, mean ± SE.)
