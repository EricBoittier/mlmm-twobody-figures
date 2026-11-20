# Fig. 1(a) engine curves (density vs t, DCM, 300 K, 1 atm, 439 molecules)
- `dcm_a_density.csv`: pyCHARMM+MLpot ML/MM replicas and CGenFF (unchanged).
- `dcm_a_density_jaxmd.csv`: JAX-MD N1 replicas r1-r3 (sciCORE `~/dcmnet_esp/n1n4/runs/prod/dcm_eps1.000_r*/seg*/pbc_npt_jaxmd_npt.h5`, copied 19 Nov 2026, 140-150 ps of each (refreshed), runs in progress; every 1 ps).
- `dcm_a_density_ipi.csv` (written by `analysis/ipi_npt_2026-11-18/scripts/export_ipi_density.py`: models ipi_cl, ipi_pg4 with replicas A/B = start states): i-PI (branch next) NpT replicas with the same hybrid ML/MM Hamiltonian, BZP barostat tau 1 ps, SVR thermostat tau 100 fs, dt 0.5 fs.
The script draws the i-PI/JAX-MD lines only when the CSVs exist; mean +- SE (larger of 10-block and Sokal-IAT SE) is quoted for t >= 100 ps once a run exceeds 150 ps.
