# Atomic vs molecular (centroid) strain virial of the ML/MM hybrid energy: term-by-term package (v2, 18 Nov 2026)

Everything needed to check, redraw and extend the study of how the pressure that the NpT engines feel (atomic strain) differs from a molecular
(centroid) strain, term by term, for the two production liquids (acetone `aco`, 379 molecules; DCM `dcm`, 439 molecules; 36 A NpT trajectories,
20 stored frames each). **This package supersedes the first version** (kept untouched, with relabelled columns, in `legacy_v1/`): v1 had no ML,
bonded, kinetic or per-pair/per-bin/w(R)-vs-1/r information, no raw frame files, a sign inconsistency and a wrong DCM taper width (see "What changed").
Nothing here touches the manuscript; the 23 manuscript figures of this repository are unchanged.

## 1. Definitions

* `s` is an isotropic strain parameter, `s = 1` at the stored frame, `V = L^3`, `P = -(dE/ds)/(3V) + P_kin`, 1 kcal/mol/A^3 = 68568.4 atm. `dE/ds` is in kcal/mol.
* **Atomic strain** (what CHARMM CPT with the strain-virial hook and JAX-MD feel): `x_i -> s x_i`, `L -> s L`.
* **Molecular (centroid) strain**: `x_i -> x_i + (s-1) c_m(i)`, `L -> s L`, with `c_m` the **unweighted** atom centroid of the whole (MIC-unwrapped) molecule,
  i.e. the reference point used by the production hand-off/taper switching; `u_i = x_i - c_m` stay fixed. Identity: `(dE/ds)_atomic - (dE/ds)_molecular = sum_i u_i . grad_i E = -sum_i u_i . F_i`.
* **Sign convention used everywhere in this package: `delta = molecular - atomic`.** `dP_mol_minus_at = P_mol - P_at`; `delta_dEds_mol_minus_at = dEds_mol - dEds_at`.
  Because `P = -(dE/ds)/(3V)`, the two have **opposite signs**. (v1 `table.csv` used `dP = P_at - P_mol`: multiply its `dP` by -1; e.g. acetone Coulomb with the production weight is
  `+769.7` there and `-769.7 atm` here; LJ `-673.5` there, `+673.5` here.)
* **Hybrid energy of the production runs** (code: mmml `perf/mlmm-jaxmd`, `setup_calculator` -> `spherical_cutoff_calculator`; `jax_mic` MM mode; hand-off 4.5-6.0 A with `ml_switch_width 1.5`,
  `mm_switch_on 6.0`, `mm_switch_width 4.5` (acetone) / `5.0` (DCM), `mm_r_min 4.05`):
  `E = sum_m E_ML(monomer m) + sum_{a<b} (1-h(R_ab)) [E_ML(ab) - E_ML(a) - E_ML(b)] + sum_{a<b} s(R_ab) sum_{i in a, j in b} v(r~_ij)`,
  with `R_ab` the unweighted centroid minimum-image distance, `h` the quintic hand-off (gamma 1), `s = h x taper x [R_ab >= 4.05]` (taper: quintic, gamma 3, 6 -> 10.5 / 11 A), `v` = CGenFF Coulomb (332.063711 qq/r) + LJ
  (`eps_ij [(Rmin_ij/r)^12 - 2 (Rmin_ij/r)^6]`), and `r~ = softplus(20 (r-0.6))/20 + 0.6` the production soft-core distance (a no-op above ~1.5 A, but included).
  **There is no CGenFF bonded term**: the ML monomer replaces the intramolecular terms (CHARMM BOND/ANGL/UREY/DIHE/IMPR/ELEC/IMNB/IMEL are exactly 0 in the engine-parity single points, and the production DYNA log shows
  VDW = ELEC = 0, USER = total). The short-range wall, MBD, flat-bottom and COM-restraint terms exist in the calculator; they are evaluated and are 0 on every frame.
* **w(R) vs 1/r split** (both strain modes): `dE/ds = sum_ab [ s'(R_ab) R_ab E_pair(a,b) ]  +  sum_ab s(R_ab) sum_ij (dv/ds)_ij`.
  First sum = weight/centroid-derivative part (called **weight part**, `dEds_wR`): identical in both modes because centroids scale in both (asserted, max difference 9e-13 kcal/mol).
  Second sum = pair-potential part: atomic `sum r v'(r)`, molecular `sum v'(r) (r_vec . R_vec)/r` (not `r v'`: only the centroid separation is scaled). For the ML two-body term the same split holds with `s -> (1-h)`, `E_pair = E_AB - E_A - E_B`.
  The ML monomer term has no weight; its molecular strain derivative is exactly 0.
* **Variants (what-if tails; NOT part of the production Hamiltonian)**: `coul_taper` = intermolecular CGenFF Coulomb with weight 1 for `R<6` and the taper beyond (the trunc-study convention; ML region exact);
  `coul_ewald` = cross-molecule Ewald (full - intramolecular bare - Gaussian self; alpha 0.25 /A, kmax 11); `tail = Ewald - taper` (what the Ewald tail adds). The tail is not pair-decomposable in k-space, so it is split as
  `tail = [sum_pairs (1-w_taper(R)) bare MIC Coulomb over ALL molecule pairs] + [periodic remainder = Ewald - sum_pairs bare MIC Coulomb]`; the first piece is binned in R, the remainder is one scalar.
* **Kinetic term.** The stored data (npz of DCD positions) contain **no velocities**. Atomic kinetic pressure is `2K_atoms/(3V) = N_atoms kT/V`; molecular (centroid) kinetic pressure is `N_mol kT/V`
  (estimator `sum_m P_m . cdot_m /(3V)` with `P_m = sum_i p_i`, `cdot_m = mean_i v_i`; same equilibrium value). The tables give the **equipartition** values at 300 K (assumes classical equipartition, thermostat at 300 K, `N` instead of `N-1` dof: O(1/N)).
  For the atomic estimator a **measured** value is also available from the production DYNA log (logged kinetic energy at the frame time; mean T 301.0 K acetone, 300.0 K DCM): 3412.9 atm (acetone), 1854.5 atm (DCM) vs equipartition 3402.5 / 1855.2.
  The centroid kinetic energy is not in any log. To get it, rerun the NpT segment around the frames with velocity output (`.res` restart files contain velocities only at segment ends, not at these frames).
* Frames: `{aco,dcm}_npt_36A.npz` of the data store; acetone frames 4, 8, ..., 80 (16 ps apart), DCM 20 frames evenly spaced in 20..241 (about 11 ps apart); molecules unwrapped by MIC about the central atom.
  The box shrinks along the stored run (acetone V = 52661 -> 44757 A^3 between the first and last frame, minimum 43955; DCM 51012 -> 47898, minimum 47410), i.e. the mandated frame set includes the density transient: the per-term means, SEs and `TOTAL P` pool a non-stationary stretch (frames are not an equilibrium ensemble of one state point; per-frame values are in `data/terms_per_frame.csv`).
  Mean +- SE over the 20 frames (treated as independent; autocorrelation not corrected). float64 everywhere (ML evaluated in float64; the production runs used float32 ML with a float64 box).

## 2. Results (mean +- SE over 20 frames; machine-readable: `data/decomposition_table.csv`, `data/key_numbers.json`)

Headline numbers for the two questions of the review (all `mol - at`):

* **How much sits in the tapered Coulomb**: acetone `dP = -1174.7 +- 18.7 atm` (`delta_dEds = +2337.9 +- 16.2 kcal/mol`); DCM `-129.5 +- 1.6 atm`. (Atomic `P_at` -632.3 / -67.6 atm, molecular `P_mol` -1807.0 / -197.0 atm.)
* **How much survives in the tail (Ewald - taper)**: acetone `dP = +47.6 +- 2.4 atm` (`P_at = +102.4 +- 6.5`, `P_mol = +150.1 +- 6.9`; reproduces the +54.8 / +104.2 atm of the frozen frame 60 and dE = 45.166 kcal/mol of `check_tail_vs_ref.json`); DCM `+0.4 +- 0.3 atm` (`P_at = +2.4 +- 0.7`, `P_mol = +2.8 +- 0.7`).
  Of this, the (1-w) bare-MIC pairwise piece carries everything (acetone `+47.9`), the periodic remainder is `-0.2 +- 0.4 atm`: the tail is a truncation effect, not a k-space effect.
  The tail's weight part (`-160.6 kcal/mol`, minus that of the taper) is identical in both modes, so the whole atomic-vs-molecular gap (`delta_dEds = -94.7 +- 4.5 kcal/mol`) is in the pair part.
* **Production-weight Coulomb and LJ gaps against each other**: acetone Coulomb `dP = -769.7 +- 13.9 atm`, LJ `dP = +673.5 +- 19.0 atm`; they cancel to `-96 atm` (net `delta_dEds = +191 kcal/mol`, `figure (a)`). DCM: Coulomb `-20.8 +- 1.0`, LJ `+211.4 +- 7.6`, net `+190.6 atm` (LJ dominates).
* **ML terms**: the ML monomer (intramolecular) term is the largest single atomic-strain contribution (acetone `P_at = -3298.8 +- 212.3 atm`, DCM `-1881.5 +- 133.2`) and is exactly 0 under molecular strain; the ML two-body term differs by `-90.8 +- 15.7` (acetone) and `-591.3 +- 7.1 atm` (DCM).
* **Weight terms**: the ML two-body weight part (acetone `-2697.8 atm`) and the MM weight parts (Coulomb `+1171.6`, LJ `+1236.3`) nearly cancel; the net hand-off/taper weight term is `-289.9 +- 16.5 atm` (acetone), `-134.9 +- 4.8 atm` (DCM), identical in both strain modes.

Full decomposition (`dEds`: kcal/mol; `P`: atm). `w(R)` = weight part; `1/r` = pair-potential part.

**acetone (379 molecules): dE/ds (kcal/mol), mean ± SE over 20 frames**

| term | atomic | molecular | delta = mol - at | w(R) weight part | 1/r pair part, atomic | 1/r pair part, molecular |
|---|---|---|---|---|---|---|
| ML monomer (intramolecular, replaces CGenFF bonded) | 6576.0 ± 418.1 | 0.0 ± 0.0 | -6576.0 ± 418.1 | 0.0 ± 0.0 | 6576.0 ± 418.1 | 0.0 ± 0.0 |
| ML two-body (dimer, hand-off weighted) | 2035.8 ± 62.5 | 2218.6 ± 78.5 | 182.8 ± 32.3 | 5368.5 ± 43.1 | -3332.7 ± 68.0 | -3149.9 ± 84.1 |
| MM Coulomb, production weight | -1652.9 ± 32.3 | -121.5 ± 35.1 | 1531.4 ± 14.8 | -2333.3 ± 32.8 | 680.4 ± 5.7 | 2211.8 ± 20.5 |
| MM LJ, production weight | 10.3 ± 31.7 | -1329.7 ± 59.2 | -1339.9 ± 31.8 | -2461.3 ± 20.5 | 2471.6 ± 29.8 | 1131.7 ± 56.6 |
| CGenFF bonded | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| wall, MBD, flat-bottom, COM restraint | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| **handoff/taper weight term** (ML 2-body + MM Coul + MM LJ w(R) parts) | 573.9 ± 29.9 | 573.9 ± 29.9 | 0.0 ± 0.0 | 573.9 ± 29.9 | 0 (by definition) | 0 (by definition) |
| **potential total** (sum of the six production rows) | 6969.2 ± 419.9 | 767.5 ± 73.9 | -6201.7 ± 432.3 | - | - | - |
| *what-if tail variants (not in the production Hamiltonian)* | | | | | | |
| Coulomb, tapered (ML region exact, w=1 for R<6) | 1258.0 ± 14.5 | 3595.9 ± 26.2 | 2337.9 ± 16.2 | 160.6 ± 12.8 | 1097.4 ± 6.3 | 3435.3 ± 22.2 |
| Coulomb, cross-molecule Ewald | 1054.8 ± 5.4 | 3298.0 ± 19.3 | 2243.2 ± 14.2 | 0.0 ± 0.0 | 1054.8 ± 5.4 | 3298.0 ± 19.3 |
| **tail = Ewald - tapered** | -203.2 ± 12.2 | -297.9 ± 12.3 | -94.7 ± 4.5 | -160.6 ± 12.8 | -42.6 ± 2.1 | -137.3 ± 6.5 |
|   tail piece: (1-w_taper) x bare MIC Coulomb, all pairs | -203.5 ± 12.3 | -298.7 ± 12.4 | -95.2 ± 4.4 | - | - | - |
|   tail piece: periodic remainder (Ewald - bare MIC, all pairs) | 0.2 ± 0.4 | 0.8 ± 1.1 | 0.5 ± 0.7 | - | - | - |

**acetone (379 molecules): pressure contribution P = -(dE/ds)/(3V) (atm), mean ± SE over 20 frames** (kinetic rows are P_kin)

| term | P atomic | P molecular | dP = P_mol - P_at | w(R) part | 1/r part, atomic | 1/r part, molecular |
|---|---|---|---|---|---|---|
| ML monomer (intramolecular, replaces CGenFF bonded) | -3298.8 ± 212.3 | 0.0 ± 0.0 | 3298.8 ± 212.3 | 0.0 ± 0.0 | -3298.8 ± 212.3 | 0.0 ± 0.0 |
| ML two-body (dimer, hand-off weighted) | -1020.4 ± 31.0 | -1111.2 ± 37.4 | -90.8 ± 15.7 | -2697.8 ± 45.0 | 1677.4 ± 46.1 | 1586.6 ± 52.7 |
| MM Coulomb, production weight | 829.6 ± 18.6 | 59.9 ± 17.6 | -769.7 ± 13.9 | 1171.6 ± 21.7 | -341.9 ± 5.8 | -1111.6 ± 19.7 |
| MM LJ, production weight | -5.6 ± 16.1 | 667.9 ± 31.2 | 673.5 ± 19.0 | 1236.3 ± 19.3 | -1242.0 ± 23.4 | -568.4 ± 29.4 |
| CGenFF bonded | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| wall, MBD, flat-bottom, COM restraint | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| **handoff/taper weight term** (ML 2-body + MM Coul + MM LJ w(R) parts) | -289.9 ± 16.5 | -289.9 ± 16.5 | 0.0 ± 0.0 | -289.9 ± 16.5 | 0 (by definition) | 0 (by definition) |
| **potential total** (sum of the six production rows) | -3495.1 ± 213.1 | -383.3 ± 36.6 | 3111.8 ± 219.8 | - | - | - |
| kinetic, equipartition at 300 K (NOT measured): atomic N_atoms kT/V, molecular N_mol kT/V | 3402.5 ± 36.3 | 340.3 ± 3.6 | -3062.3 ± 32.6 | - | - | - |
| kinetic, atomic, from the logged DYNA kinetic energy (measured; molecular not available) | 3412.9 ± 39.5 | n/a | n/a | - | - | - |
| **TOTAL P = potential virial + equipartition kinetic** | -92.6 ± 212.3 | -43.1 ± 37.2 | 49.6 ± 218.1 | - | - | - |
| *what-if tail variants (not in the production Hamiltonian)* | | | | | | |
| Coulomb, tapered (ML region exact, w=1 for R<6) | -632.3 ± 12.1 | -1807.0 ± 29.6 | -1174.7 ± 18.7 | -81.0 ± 6.7 | -551.3 ± 8.2 | -1726.0 ± 26.8 |
| Coulomb, cross-molecule Ewald | -529.9 ± 7.7 | -1657.0 ± 25.2 | -1127.1 ± 17.5 | 0.0 ± 0.0 | -529.9 ± 7.7 | -1657.0 ± 25.2 |
| **tail = Ewald - tapered** | 102.4 ± 6.5 | 150.1 ± 6.9 | 47.6 ± 2.4 | 81.0 ± 6.7 | 21.4 ± 1.1 | 69.1 ± 3.5 |
|   tail piece: (1-w_taper) x bare MIC Coulomb, all pairs | 102.5 ± 6.6 | 150.4 ± 7.0 | 47.9 ± 2.3 | - | - | - |
|   tail piece: periodic remainder (Ewald - bare MIC, all pairs) | -0.1 ± 0.2 | -0.3 ± 0.5 | -0.2 ± 0.4 | - | - | - |

**DCM (439 molecules): dE/ds (kcal/mol), mean ± SE over 20 frames**

| term | atomic | molecular | delta = mol - at | w(R) weight part | 1/r pair part, atomic | 1/r pair part, molecular |
|---|---|---|---|---|---|---|
| ML monomer (intramolecular, replaces CGenFF bonded) | 3980.7 ± 283.2 | 0.0 ± 0.0 | -3980.7 ± 283.2 | 0.0 ± 0.0 | 3980.7 ± 283.2 | 0.0 ± 0.0 |
| ML two-body (dimer, hand-off weighted) | -90.0 ± 49.2 | 1161.3 ± 57.0 | 1251.4 ± 15.1 | 3685.8 ± 32.6 | -3775.8 ± 38.9 | -2524.5 ± 47.6 |
| MM Coulomb, production weight | -245.9 ± 5.5 | -201.8 ± 5.9 | 44.1 ± 2.2 | -263.5 ± 5.6 | 17.6 ± 0.9 | 61.6 ± 3.1 |
| MM LJ, production weight | 646.1 ± 35.7 | 198.9 ± 47.9 | -447.2 ± 16.1 | -3137.0 ± 26.5 | 3783.1 ± 24.7 | 3335.9 ± 39.3 |
| CGenFF bonded | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| wall, MBD, flat-bottom, COM restraint | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| **handoff/taper weight term** (ML 2-body + MM Coul + MM LJ w(R) parts) | 285.4 ± 10.0 | 285.4 ± 10.0 | 0.0 ± 0.0 | 285.4 ± 10.0 | 0 (by definition) | 0 (by definition) |
| **potential total** (sum of the six production rows) | 4290.9 ± 273.4 | 1158.4 ± 71.0 | -3132.5 ± 291.9 | - | - | - |
| *what-if tail variants (not in the production Hamiltonian)* | | | | | | |
| Coulomb, tapered (ML region exact, w=1 for R<6) | 143.0 ± 2.2 | 416.9 ± 4.9 | 273.9 ± 3.1 | 4.8 ± 1.5 | 138.2 ± 1.3 | 412.1 ± 4.4 |
| Coulomb, cross-molecule Ewald | 137.9 ± 1.4 | 410.9 ± 4.6 | 273.0 ± 3.2 | 0.0 ± 0.0 | 137.9 ± 1.4 | 410.9 ± 4.6 |
| **tail = Ewald - tapered** | -5.1 ± 1.4 | -6.0 ± 1.4 | -0.9 ± 0.7 | -4.8 ± 1.5 | -0.3 ± 0.3 | -1.2 ± 1.0 |
|   tail piece: (1-w_taper) x bare MIC Coulomb, all pairs | -5.4 ± 1.4 | -7.0 ± 1.4 | -1.6 ± 0.6 | - | - | - |
|   tail piece: periodic remainder (Ewald - bare MIC, all pairs) | 0.3 ± 0.1 | 1.0 ± 0.2 | 0.7 ± 0.2 | - | - | - |

**DCM (439 molecules): pressure contribution P = -(dE/ds)/(3V) (atm), mean ± SE over 20 frames** (kinetic rows are P_kin)

| term | P atomic | P molecular | dP = P_mol - P_at | w(R) part | 1/r part, atomic | 1/r part, molecular |
|---|---|---|---|---|---|---|
| ML monomer (intramolecular, replaces CGenFF bonded) | -1881.5 ± 133.2 | 0.0 ± 0.0 | 1881.5 ± 133.2 | 0.0 ± 0.0 | -1881.5 ± 133.2 | 0.0 ± 0.0 |
| ML two-body (dimer, hand-off weighted) | 42.7 ± 23.4 | -548.6 ± 27.0 | -591.3 ± 7.1 | -1742.2 ± 18.4 | 1785.0 ± 21.9 | 1193.7 ± 24.6 |
| MM Coulomb, production weight | 116.2 ± 2.7 | 95.4 ± 2.8 | -20.8 ± 1.0 | 124.5 ± 2.7 | -8.3 ± 0.4 | -29.2 ± 1.5 |
| MM LJ, production weight | -305.3 ± 16.7 | -93.9 ± 22.4 | 211.4 ± 7.6 | 1482.8 ± 15.0 | -1788.1 ± 14.8 | -1576.7 ± 20.1 |
| CGenFF bonded | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| wall, MBD, flat-bottom, COM restraint | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| **handoff/taper weight term** (ML 2-body + MM Coul + MM LJ w(R) parts) | -134.9 ± 4.8 | -134.9 ± 4.8 | 0.0 ± 0.0 | -134.9 ± 4.8 | 0 (by definition) | 0 (by definition) |
| **potential total** (sum of the six production rows) | -2027.9 ± 128.5 | -547.2 ± 33.5 | 1480.7 ± 137.2 | - | - | - |
| kinetic, equipartition at 300 K (NOT measured): atomic N_atoms kT/V, molecular N_mol kT/V | 1855.2 ± 6.5 | 371.0 ± 1.3 | -1484.2 ± 5.2 | - | - | - |
| kinetic, atomic, from the logged DYNA kinetic energy (measured; molecular not available) | 1854.5 ± 6.7 | n/a | n/a | - | - | - |
| **TOTAL P = potential virial + equipartition kinetic** | -172.7 ± 128.2 | -176.1 ± 33.6 | -3.4 ± 136.8 | - | - | - |
| *what-if tail variants (not in the production Hamiltonian)* | | | | | | |
| Coulomb, tapered (ML region exact, w=1 for R<6) | -67.6 ± 1.1 | -197.0 ± 2.6 | -129.5 ± 1.6 | -2.3 ± 0.7 | -65.3 ± 0.7 | -194.8 ± 2.3 |
| Coulomb, cross-molecule Ewald | -65.2 ± 0.8 | -194.2 ± 2.5 | -129.0 ± 1.7 | 0.0 ± 0.0 | -65.2 ± 0.8 | -194.2 ± 2.5 |
| **tail = Ewald - tapered** | 2.4 ± 0.7 | 2.8 ± 0.7 | 0.4 ± 0.3 | 2.3 ± 0.7 | 0.1 ± 0.2 | 0.6 ± 0.5 |
|   tail piece: (1-w_taper) x bare MIC Coulomb, all pairs | 2.6 ± 0.7 | 3.3 ± 0.7 | 0.7 ± 0.3 | - | - | - |
|   tail piece: periodic remainder (Ewald - bare MIC, all pairs) | -0.2 ± 0.0 | -0.5 ± 0.1 | -0.3 ± 0.1 | - | - | - |

Totals and the equilibrium identity: `P_total = P_kin(equipartition) + potential virial`. Acetone: atomic `-92.6 +- 212.3`, molecular `-43.1 +- 37.2 atm`; DCM: atomic `-172.7 +- 128.2`, molecular `-176.1 +- 33.6 atm`.
The two estimators agree within error for both liquids, as the internal virial theorem requires: the potential-virial difference `sum(dP_mol-at)` is `3111.8 +- 219.8` (acetone) and `1480.7 +- 137.2 atm` (DCM) against the kinetic difference `N_atoms kT/V - N_mol kT/V = 3062.3` and `1484.2 atm`.
(This is a stringent, independent check of every term including the ML ones.)

## 3. Closure and validation (`data/closure.json`; max over the 20 frames, both liquids)

**Closure** (sum of terms = total) is the first, second and third rows plus the force-route and (at - mol) identities; the jvp-vs-finite-difference row is a separate check of the autodiff itself (its residual is finite-difference noise, not a closure failure).


| test | result |
|---|---|
| sum of the term derivatives (ML monomer + ML two-body + MM + wall + MBD + flat-bottom + COM-restraint) vs the `jax.jvp` of the full `energy` of the production calculator, atomic and molecular | relative 2.6e-16 (abs 1.8e-12 kcal/mol) |
| the same with the MM term replaced by the stand-alone pair kernel (Coulomb + LJ, production weights; this is what the splits use) | relative 1.0e-8 (acetone, atomic), 3.5e-7 (acetone, molecular; abs 6.9e-5 kcal/mol), 6.7e-9 / 6.4e-9 (DCM) |
| stand-alone MM kernel vs production `mm_E`, energy | max abs 2.0e-5 kcal/mol (acetone), 1.4e-5 (DCM); derivative relative <= 4.3e-8 (acetone), 1.6e-7 (DCM) |
| *(separate check, not closure)* `jax.jvp` vs central finite difference of the full energy in `s` (h = 1e-5), both modes | max abs 5.6e-4 kcal/mol = 2.9e-4 atm; relative <= 3.5e-7 (atomic), 2.2e-6 (molecular acetone; abs 1.2e-4 kcal/mol, small denominator) |
| explicit-force route used by the engines, `-sum F.x` (atomic) and `-sum F.c_m` (molecular) vs positions-only `jvp`, per term (ML monomer, ML two-body, MM, total) | <= 3.1e-11 kcal/mol |
| `(dE/ds)_at - (dE/ds)_mol = -sum_i u_i . F_i` per term (explicit forces) | <= 1.9e-11 kcal/mol |
| ML monomer term under molecular strain | exactly 0 |
| weight part identical in both modes | 9.1e-13 kcal/mol |
| ML two-body weight part from the cutoff-scale difference (`s(R; on, w) -> s(lambda R)`, lambda = 1 +- 1e-4 vs 5e-4) | steps agree to 1.7e-6 relative (the MM weights are fixed at calculator-build time, so their weight part comes from the stand-alone kernel, whose analytic parts sum to the validated total) |
| bins: sum of per-pair/per-bin values vs the frame total (asserted in the compute script, 1e-7 relative) | passed for all frames |
| active ML dimers per frame vs the sparse-list cap (acetone 4005) | max 1507 (acetone), 1789 (DCM) |
| **recomputed energy, force RMS and `-dE/ds_atomic` vs the production DYNA log (`USER`, `GRMS`, `-3 x VIRI`) at the same time stamp** (`data/logged_virial_crosscheck.csv`) | **acetone: energy max 2e-4 kcal/mol, GRMS 0.0026 kcal/mol/A (float32 vs float64), virial max 0.012 kcal/mol (of 4400-11300), 20/20 frames. DCM: energy 3e-4 and GRMS 0.0037 agree on 19/20 frames, but the virial does NOT (+331 +- 96 kcal/mol SD, median 323); frame 206 is a different state (energy off by 43 kcal/mol, GRMS 0.28): its 3108 kcal/mol offset is not a virial effect. See open questions** |

Residual that is *not* closed: with the logged kinetic energy, the recomputed acetone pressure differs from the logged `PRESSI` by a constant `-20.4 +- 1.0 atm` (CHARMM kinetic convention; cause not investigated).

## 4. Files

| path | content |
|---|---|
| `virial_hybrid.py` | compute script (layer 1: production calculator, jvp in both modes, FD, force route, cutoff-scale weight part; layer 2: pair-resolved kernel, Ewald). Cluster paths are environment variables: `MMML_PERF`, `TRAJ_STORE`, `MMML_BOXES`, `MMML_CKPT_DIR`, `CHARMM_HOME`/`CHARMM_LIB_DIR`, `VIRIAL_OUT` |
| `aggregate_v2.py` | frame files -> tables/closure; `plot_virial.py` | tables -> figures (numpy + matplotlib only, reads only `data/`) |
| `data/frames/L1_{aco,dcm}_frameNNN.json` | **raw per-frame results**, production calculator (layer 1) |
| `data/frames/L2_{aco,dcm}_frameNNN.json`, `bins_*.npz` | raw per-frame pair-kernel scalars and 0.5 A bins (layer 2) |
| `data/decomposition_table.csv` | term x liquid means and SE (the table above) |
| `data/terms_per_frame.csv` | the same per frame |
| `data/bins_R.csv`, `data/bins_r.csv` | per-bin means, SE and cumulative sums |
| `data/pairs_{aco,dcm}.npz` | per molecule pair (all frames) |
| `data/logged_virial_crosscheck.csv`, `data/closure.json`, `data/key_numbers.json` | cross-check with the production DYNA log; closure numbers; headline numbers |
| `figures/virial_{a,b,b2,c,d,e}_*.{pdf,png}` | the figures |
| `VIRIAL_NOTES.md`, `check_tail_vs_ref.json` | code study of how both engines take the virial (with an addendum), and the frozen-frame tail reference |
| `legacy_v1/` | first version (superseded): its frames, `table.csv`/`results.json` with explicitly named `dP_at_minus_mol` and `dP_mol_minus_at` |

### Data dictionary

`data/terms_per_frame.csv` (one row per liquid x frame x term) and `data/decomposition_table.csv` (means; every numeric column has an `SE_` twin = standard error of the mean over 20 frames):

| column | meaning | unit |
|---|---|---|
| `liquid`, `frame`, `L_A`, `V_A3` | `aco`/`dcm`; index into `*_npt_36A.npz`; cubic box edge; volume | A, A^3 |
| `group` | `production` (in the Hamiltonian the engines run), `variant_tail` (what-if), `kinetic`, `total` | |
| `term` | `ml_internal`, `ml_twobody`, `mm_coulomb`, `mm_lj`, `cgenff_bonded` (0: absent), `wall_mbd_restraints` (0: inactive), `handoff_taper_weight_total`, `potential_total`, `coul_taper`, `coul_ewald`, `tail_ewald_minus_taper`, `tail_truncated_part`, `tail_remainder`, `kinetic_equipartition`, `kinetic_atomic_from_log_Ekin`, `pressure_total` | |
| `dEds_at_kcal`, `dEds_mol_kcal` | `dE/ds` under atomic / molecular strain | kcal/mol |
| `delta_dEds_mol_minus_at_kcal` | `dEds_mol - dEds_at` | kcal/mol |
| `dEds_wR_kcal` | weight part `sum s'(R) R E_pair`, same in both modes | kcal/mol |
| `dEds_pair_at_kcal`, `dEds_pair_mol_kcal` | pair-potential part, atomic / molecular (`dEds_wR + dEds_pair = dEds`) | kcal/mol |
| `P_at_atm`, `P_mol_atm` | `-dEds/(3V)` (kinetic rows: `P_kin`) | atm |
| `dP_mol_minus_at_atm` | `P_mol - P_at` | atm |
| `P_wR_atm`, `P_pair_at_atm`, `P_pair_mol_atm` | the same split in pressure units | atm |

`data/bins_R.csv`: `liquid, term (coul_taper, coul_prod, lj_prod, coul_bare_allpairs, tail_truncated_part), mode (at|mol), quantity (dEds_total, dEds_w, dEds_pair: per molecule pair, summed in the bin; E: pair energy in the bin), R_lo_A, R_hi_A` (centroid distance, 0.5 A bins to 33 A),
`mean_kcal, SE_kcal` (mean over frames of the per-frame bin sum; kcal/mol), `cum_mean_kcal` (cumulative from 0), `P_atm_from_mean` (`-mean/(3 <V>)`). `data/bins_r.csv`: the same for the **pair part only** binned in atom-atom distance `r_lo_A, r_hi_A` (0.5 A bins to 34 A; `quantity dEds_pair_part` or `E`);
atomic and molecular differ here because the pair part differs. (`coul_prod`/`lj_prod` = MM Coulomb/LJ with the production weight; `coul_bare_allpairs` = bare MIC Coulomb of all pairs, which with `coul_taper` gives `tail_truncated_part = bare - taper`; the weight part of an atom pair is not attributable and lives in the R bins.)

`data/pairs_{aco,dcm}.npz`: per molecule pair (a<b, centroid MIC distance below 11.0 A for acetone, 11.5 A for DCM) pooled over all frames: `frame, i, j` (int16), `R` (A, float32), and for `coul_prod`, `lj_prod`, `coul_taper`:
`<term>.E` (weighted pair energy, kcal/mol), `<term>.at.w` (weight part of that pair, kcal/mol; same in both modes), `<term>.at.pair`, `<term>.mol.pair` (pair parts, kcal/mol). Values are float32 with the 10 lowest mantissa bits zeroed (relative precision 1.2e-4; sums over a frame therefore agree with the frame totals to ~1e-4) to keep the file small.

`data/frames/L1_*.json` (production calculator, kcal/mol): keys `L1.<field>.<mode>.dEds` (jvp in s), `...dEds_pos` / `...dEds_box` (positions-only / box-only tangent; box part mode independent), `...dEds_fd` (central difference), `fields = energy, ml_internal, ml_twobody, mm_total, wall, mbd, flat_bottom, com_restraint`,
`L1.<field>.wpart_lambdaFD[_h5e-4]` (cutoff-scale derivative; only the ML two-body entry is a weight part: the MM entry is 0 because MM weights are baked in), `L1.E0_kcal` (energies of the fields), `L1.F.<term>.sum_xF_neg|sum_cF_neg|sum_uF_neg` (explicit-force route), `L1.n_active_dimers`.
`data/frames/L2_*.json`: `L2.<term>.<mode>.{E,dEds,dEds_wR,dEds_pair}` for `coul_prod, lj_prod, coul_taper, coul_bare_allpairs, coul_ewald` and the derived `tail_*`. `bins_*.npz`: per-frame bin arrays (`<term>.<mode>.R.{total,w,pair,E}`, `<term>.<mode>.r.{pair,E}`, edges `R_edges`, `r_edges`).
`data/logged_virial_crosscheck.csv`: per frame, `dEds_at_recomputed_kcal`, `minus3VIRI_log_kcal` (CHARMM's logged internal virial per component times -3), `diff_kcal`, logged `T`, `Ekin`, `PRESSI`, the atomic kinetic pressure from the logged kinetic energy, the recomputed pressure with it and the difference to `PRESSI`.

## 5. Figures (all drawn from `data/` by `python extras/virial_study/plot_virial.py`, also run by `reproduce_all.py`; `--to-package` refreshes `figures/`)

* (a) `virial_a_delta_terms`: `delta(dE/ds)` mol - at for the tapered Coulomb, the tail (with the zoom on its two pieces) and the production-weight Coulomb, LJ and their net, both liquids; right axis = equivalent `dP` (opposite sign).
* (b) `virial_b_distance_resolved_R`: per 0.5 A bin and cumulative contributions vs the centroid distance for atomic vs molecular, hand-off (4.5-6 A) shaded, taper end 10.5 / 11 A marked; `virial_b2_distance_resolved_atom_r`: pair part vs atom-atom distance (the hand-off and taper markers are centroid distances, drawn for orientation).
* (c) `virial_c_wR_vs_pair`: weight part vs pair part (atomic and molecular) per term. (d) `virial_d_pressure_budget`: pressure budget with kinetic and total, production terms separated from the what-if tail variants; the atomic bars (black outline) are what the engines feel.
* (e) `virial_e_per_pair`: the gap of each molecule pair vs its centroid distance.

Reproduce the data (cluster only; the published numbers were computed directly on a shared workstation, 4 processes x 6 threads, not through a batch queue): `source` an environment with the variables above, then `python virial_hybrid.py aco` and `... dcm` (about 1.5 / 1 min per frame on 6 cores of a shared workstation; run layers separately with `--layers 1` / `--layers 2` and re-run on a crash: finished frames are skipped), then `python aggregate_v2.py --frames-dir <out> --pairs-dir <out> --out data` (set `TRAJ_STORE`/`THERMO_STORE` for the DYNA cross-check).
A libOpenCL stub may be needed to import pyCHARMM on nodes without OpenCL (only the PSF is read; no dynamics is run).

## 6. What is NOT included, and why

* **Measured centroid kinetic term / any velocity-based number**: no velocities are stored (DCD positions only). Equipartition values and the logged atomic kinetic energy are given instead; centroid values need a velocity-writing rerun.
* **CGenFF bonded**: not part of this Hamiltonian (ML monomer replaces it); shown as an explicit zero row.
* **Covariance (physical) shift of the pressure under the Ewald tail**: the frozen-frame `dP` of a what-if tail is not the NpT density effect (first-order response also needs `-beta Cov(P_0, dE)` over many decorrelated frames; the NpT engines feel the atomic estimator).
* **Ewald convergence in (alpha, kmax)** was not re-tested (alpha 0.25, kmax 11 reproduce the older reference to 1e-5 kcal/mol); no LRC beyond the cutoff; no polarisation term (not in this Hamiltonian).
* **A per-pair ML two-body split**: the production calculator does not expose per-dimer ML energies; only the totals and the weight/pair split (cutoff-scale difference) are given for the ML term.
* **Autocorrelation-corrected errors**; **float32 production precision**: ML here is float64, the production CHARMM/MLpot run used float32 ML (acetone reproduces the logged virial to 0.012 kcal/mol).
* The raw 3790x3 / 2195x3 per-frame coordinates (`*_npt_36A.npz`) are not in this repository (size); frame indices and the exact frame lists are given above.

## 7. Open questions

1. **DCM: the logged virial of the production NpT run does not match a float64 recomputation, although energy and forces do.** On 19 of the 20 DCM frames the recomputed energy equals the logged `USER` to 3e-4 kcal/mol and the force RMS equals `GRMS` to 0.0037 kcal/mol/A (acetone: 2e-4 and 0.0026), so the frames and the Hamiltonian are those of the run; only the logged virial differs: `-3 VIRI_logged` is lower than the recomputed `dE/ds_atomic` by `+331 kcal/mol` on average (SD 96, median 323; acetone: -0.003, SD 0.006). The logged pressure is therefore higher by about 164 atm: on these 19 frames the logged `PRESSI` averages `+34 +- 129 atm` (consistent with the 1 atm target) while the recomputed atomic total (with the logged kinetic energy) averages `-130 +- 128 atm` (and the lower-variance molecular estimator on all 20 frames `-176 +- 34`). Frame 206 is a different state from the logged one (energy off by 43 kcal/mol, GRMS 0.28; a frame-time identity problem of the store at that frame; its virial offset of 3108 kcal/mol is not informative and is excluded from the statistics above, but the frame is kept in all tables). The offset is the size of the documented bad-virial case of the call-1 check (DCM known-bad -1062.06 vs good -1392.2 kcal/mol in `training/acodcm_mp2/val_starts/call1_reference.json`; CPU float64 recompute -1391.1: bias +329 kcal/mol) and does not correlate with the box-only tangent or any single term, so the barostat of the DCM 36 A run most likely saw a biased virial (the forces are exonerated); the mechanism was not established here. If so, the DCM density of that run is affected; check before the DCM pressure numbers are used in the paper.
2. Constant `-20.4 atm` offset between the recomputed acetone pressure (with the logged kinetic energy) and CHARMM's `PRESSI`: a kinetic-term convention of CHARMM?
3. Centroid kinetic energy: wanted for an exact molecular budget (needs velocities).

## 8. What changed relative to v1

* DCM rows of v1 used a taper width of 4.5 A (cutoff 10.5) for the tapered Coulomb and the production weight; production uses 5.0 A (11 A). Recomputed here (acetone unaffected; v1 acetone numbers reproduced: Coulomb prod `-769.7`, LJ `+673.5`, tail `+47.6` in mol - at convention).
* Sign: one convention (`mol - at`) everywhere; v1 `table.csv` was `at - mol`, v1 `per_frame_terms.csv` was `mol - at`.
* New: ML monomer and two-body terms, bonded (zero), wall/MBD/restraints (zero), kinetic, w(R) vs 1/r split, per-pair / per-bin tables, closure tests, raw frame files, DYNA-log cross-check, Coulomb constant 332.063711 and the soft-core distance of the production code, LJ cross-checked against the production `mm_E`.
