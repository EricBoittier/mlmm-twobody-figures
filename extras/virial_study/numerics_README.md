# Atomic vs molecular (centroid) strain pressure, per Hamiltonian term (ACO / DCM, 36 A NpT frames)

Files: `virial_numerics.py` (compute), `aggregate.py` (table/plot), `frames_{aco,dcm}_*.json` (per-frame raw: E, dE/ds by JAX jvp and by central FD, pressures),
`results.json` (summary, FD check, per-frame), `table.csv`, `virial_terms.png`. Everything x64 CPU JAX. No manuscript edits.

## Definitions
* Frames: `acodcm_store/traj/{aco,dcm}_npt_36A.npz`; 20 frames per liquid (aco frames 4,8,...,80 incl. 60; dcm 20 evenly spaced in 20..241); molecules unwrapped by MIC about central atom (aco C1, dcm C). V = L^3 of each frame.
* E(X,s): atomic strain `X -> s X, L -> sL`; molecular strain `X -> X+(s-1)c_mol, L -> sL` (c_mol = unweighted atom mean = production `monomer_coms`; rigid internal geometry).
  P = -(dE/ds)/(3V) * 68568.4 atm. dP = P_at - P_mol = intramolecular strain virial of that term. Mean +- SE over frames (frames treated as independent; SE not corrected for autocorrelation).
* Weights on molecule pairs (R = centroid MIC distance, `_sharpstep` as in calculator_utils): `taper` = 1 for R<6, 1-sharp(R,6,10.5,gamma 3) beyond (trunc_study convention, ML region exact); `prod` = mm_switch_scale complementary hand-off (on 6, width 4.5, ml width 1.5) x [R>=4.05 = mm_r_min]. Both depend on centroids, which scale in BOTH modes, so the w'(R) part of the derivative is identical in the two modes and cancels in dP; dP comes only from the atom-pair 1/r (or LJ) geometry.
* Terms: `coul_ewald` = cross-monomer Ewald (alpha 0.25, kmax 11; full Ewald minus bare intramolecular Coulomb, = trunc_v2); `coul_taper`; `tail_ewald_minus_taper` = coul_ewald - coul_taper (formed from the two stored derivatives); `coul_prodweight` (extra: Coulomb with the production weight incl. hand-off); `lj_prodweight` = CGenFF LJ, intermolecular atom pairs, E = sqrt(e_i e_j)[(rm/r)^12 - 2(rm/r)^6], rm = Rmin/2_i+Rmin/2_j, parameters parsed from `mmml-perf/mmml/data/charmm/par_all36_cgenff.prm` (types OG2D3 CG2O5 CG331 HGA3 / CG321 HGA2 CLGA1), mm_energy_forces.py form and production weight `prod`.

## Results (atm, mean +- SE, n=20 frames each; see table.csv)
| term | liquid | P_at | P_mol | dP = P_at-P_mol |
|---|---|---|---|---|
| Coulomb Ewald | ACO | -530 +- 8 | -1657 +- 25 | +1127 +- 18 |
| Coulomb taper | ACO | -632 +- 12 | -1807 +- 30 | +1175 +- 19 |
| tail (Ewald - taper) | ACO | +102.4 +- 6.5 | +150.1 +- 6.9 | -47.6 +- 2.4 |
| Coulomb prod weight | ACO | +830 +- 19 | +60 +- 18 | +770 +- 14 |
| LJ prod weight | ACO | -5.6 +- 16 | +668 +- 31 | -674 +- 19 |
| Coulomb Ewald | DCM | -65.2 +- 0.8 | -194.2 +- 2.5 | +129.0 +- 1.7 |
| Coulomb taper | DCM | -74.0 +- 1.2 | -203.0 +- 2.7 | +129.0 +- 1.6 |
| tail (Ewald - taper) | DCM | +8.8 +- 0.7 | +8.8 +- 0.7 | 0.0 +- 0.3 |
| Coulomb prod weight | DCM | +110 +- 2.5 | +89 +- 2.7 | +20.4 +- 1.0 |
| LJ prod weight | DCM | -279 +- 17 | -62 +- 22 | -217 +- 8 |

Single-frame cross-check against `check_tail_vs_ref.py` (aco frame 60): tail = +104.1675 atm (centroid) and +54.8009 atm (atomic), reproducing the quoted +104.17 / +54.8.
Per-term dP is not itself an error: the intramolecular strain virial of any one term is large (ACO Coulomb +1100 atm, LJ -670 atm) and is balanced in the full Hamiltonian by the other intramolecular terms (bonded, ML) and by the atomic-vs-centroid kinetic difference.

## Verification
* Every analytic derivative (jvp) was compared with a central difference in s (h=1e-5) on every frame, both modes, every term: max relative deviation <= 2.4e-8 (LJ), <= 9e-9 tail, <= 7e-10 Coulomb; max abs deviation <= 1.8e-5 atm (`results.json: fd_check`).
* The tail value reproduces check_tail_vs_ref numbers for frame 60 (independent dense implementation `ewald_tail.py` vs this pair-list implementation).
* NOT verified: Ewald convergence vs kmax/alpha (fixed alpha=0.25,kmax=11 as in trunc_v2; truncation e^-13.5 of the Gaussian at kmax); LJ parameters not cross-checked against a CHARMM energy, NBFIX/1-4 and `--periodic-charmm-vdw` (the run used CHARMM periodic VDW) not modelled: the LJ row is the JAX MM-tail LJ with production switching, not necessarily what the run's CHARMM VDW computed.

## Kinetic terms: not evaluated
No velocities are stored (npz hold pos/box only). Not computed from data. Analytic equilibrium identity: <P_at> = <P_mol> for the full Hamiltonian (internal virial theorem: sum_a <(x_a-c).grad_a H> = 3(Na-Nm) kT per frame set), i.e. atomic kinetic (Na kT/V) minus centroid kinetic (Nm kT/V) is balanced on average by the intramolecular virial of all potential terms. Equipartition size of that kinetic difference at 300 K (expectation, not measured; the actual run thermostat/constraints may differ): ACO ~3040 atm, DCM ~1470 atm (mean stored-frame V).

## What the two tail numbers mean
For dE = Ewald - taper (a perturbation of the control H0):
* P_at[dE] = -(1/3V) d dE/ds (atomic) and P_mol[dE] are two different explicit terms of the exact first-order pressure shift, not estimates of an "error". The exact first-order change is dP = -d<dE>_0/dV = -[<d_V dE>_X - beta cov(d_V H0|_X, dE)], with X = atomic or molecular scaling; both X give the same total, so <P_at[dE]> - <P_mol[dE]> = beta[cov(W_at[H0],dE) - cov(W_mol[H0],dE)] equals the response of the intramolecular geometry (distribution of H0's intramolecular virial) to the perturbation. A nonzero difference (ACO -47.6 atm) therefore says the tail energy correlates with intramolecular geometry (ACO polar, dipole-aligning), it is not a mistake in either derivative. DCM: difference 0.0+-0.3.
* Therefore neither +102 nor +150 atm (ACO) alone is "the pressure shift"; the covariance term (not computed here: needs many decorrelated frames and the full H0 virial including ML) completes it. In a real NpT run the dynamics supply the covariance automatically; the instantaneous pressure the run feels from the tail is the atomic one: CHARMM CPT uses the atomic virial and JAX-MD autodiff of E w.r.t. the box with scaled fractional coordinates is atomic scaling (P_at: ACO +102, DCM +8.8 atm), and the equilibrium <P> of the full perturbed system is the same under either (rigid-molecule centroid-based, +150 atm, would only be the right NVT shift if molecules were rigid).
