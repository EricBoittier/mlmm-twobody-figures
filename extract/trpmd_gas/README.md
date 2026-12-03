# Provenance of data/figdata/trpmd_gas (not run by reproduce_all.py)

Gas-phase C–H/C–D stretch spectra of the DCM monomer by TRPMD and classical MD with i-PI, and the equipartition checks, run on Lyra (SCITAS, RTX PRO 6000) on 3 Dec 2026 from the M6 bundle (i-PI `next` ff5f6cf, mmml f67e18c, PhysNet checkpoint `dcm_prod_final_s2_best.json`, sha256 3e57b09ef2cf…).

| step | file | what |
|---|---|---|
| 1 | `gas_trpmd_v2.xml`, `run_trpmd_gas.sh`, `trpmd_gas.sbatch`, `runs_v2_{H,D}.tsv` | 16 runs: per isotopologue 6 × TRPMD P = 32 and 2 × classical P = 1; 300 K, dt 0.25 fs, 50 ps; local Langevin on the centroid (`pile_l`, τ 1 ps; internal modes λ = 0.5). Socket client `mono_gas_pes.py` (float64). |
| 2 | `spectra.py` (`spectra_v2.sbatch`) | bead-averaged E3x `mp2clean` dipole → IR; centroid velocities → velocity spectra; first 5 ps discarded |
| 3 | `eqp.py` | per-molecule kinetic energy split into COM translation, rigid rotation and vibration |
| 4 | `model_harmonic.py` | model harmonic frequencies |
| 5 | `eqp_cl_A.xml`, `eqp_pg6_A.xml`, `eqp_m6.sbatch` | 50 ps (classical) / 20 ps (PIGLET) reruns of the M6 liquid runs with velocity output, for the liquid equipartition check |
| 6 | `build_figdata.py` | cuts the arrays the figure reads into data/figdata/trpmd_gas |

`gas_trpmd.xml` is the superseded v1 input (global SVR on the centroid, `pile_g`): kept only because Fig. S-equipartition (a) shows its runs as the discarded case.
