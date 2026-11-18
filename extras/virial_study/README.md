# Virial / pressure data package (18 Nov 2026)
Atomic vs molecular (unweighted-centroid) strain virial per energy term on 20 stored frames per liquid (acetone `aco`, DCM `dcm`). NpT engines (CHARMM CPT, JAX-MD) use the ATOMIC virial.
- `per_frame_terms.csv`: tidy table, one row per (liquid, frame, term): atomic/molecular E, dE/ds, finite-difference dE/ds, pressure (atm), dP = mol - atomic.
- `table.csv`: per-term means +- SE; `results.json`: everything incl. fd checks; `check_tail_vs_ref.json`: frozen-frame Ewald-tail reference (frames 60/70).
- `explore.py`: matplotlib explorer (`python explore.py`, or `--save` for PNGs). `virial_terms.png`: the agent's figure.
- `VIRIAL_NOTES.md` (code study: definitions, where each engine takes the virial), `numerics_README.md` (method and caveats).
Headline (atm): tail correction acetone atomic +102.4 +- 6.5, molecular +150.1 +- 6.9; DCM +8.8 +- 0.7 in both. Kinetic terms and Ewald convergence (alpha, kmax) were not checked; the density shift also needs a covariance term not computed.

Sign convention (the two tables differ): `dP` in `table.csv`, `results.json` and `virial_terms.png` is P_atomic - P_molecular (acetone tail: -47.6 atm). `dP_atm` in `per_frame_terms.csv` (and `explore_dP.png`) is P_molecular - P_atomic (acetone frame 4, Ewald: -927.3 atm). The headline pressures are the same in both. `virial_numerics.py` is cluster-only reference (set MMML_PERF and TRAJ_STORE); it is outside the reproduces-from-saved-data claim.
