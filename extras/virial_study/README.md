# Virial / pressure data package (18 Nov 2026)
Atomic vs molecular (unweighted-centroid) strain virial per energy term on 20 stored frames per liquid (acetone `aco`, DCM `dcm`). NpT engines (CHARMM CPT, JAX-MD) use the ATOMIC virial.
- `per_frame_terms.csv`: tidy table, one row per (liquid, frame, term): atomic/molecular E, dE/ds, finite-difference dE/ds, pressure (atm), dP = mol - atomic.
- `table.csv`: per-term means +- SE; `results.json`: everything incl. fd checks; `check_tail_vs_ref.json`: frozen-frame Ewald-tail reference (frames 60/70).
- `explore.py`: matplotlib explorer (`python explore.py`, or `--save` for PNGs). `virial_terms.png`: the agent's figure.
- `VIRIAL_NOTES.md` (code study: definitions, where each engine takes the virial), `numerics_README.md` (method and caveats).
Headline (atm): tail correction acetone atomic +102.4 +- 6.5, molecular +150.1 +- 6.9; DCM +8.8 +- 0.7 in both. Kinetic terms and Ewald convergence (alpha, kmax) were not checked; the density shift also needs a covariance term not computed.
