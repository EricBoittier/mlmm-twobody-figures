# Virial / pressure in the ACO/DCM ML/MM engines (pyCHARMM MLpot vs JAX-MD)

Read-only code study, 18 Nov 2026. Nothing in the manuscript or repos was modified.
Tags: [V] verified by reading the cited code/source; [I] inferred/derived (not run); [?] not verified.
Paths: P = ~/mmml-perf/mmml/interfaces/pycharmmInterface (branch perf/mlmm-jaxmd); R = ~/mmml-perf/mmml/cli/run;
C = ~/mmml-perf/setup/charmm/source (patched CHARMM source + doc/; ~/mmml-acodcm/setup/charmm has the same doc/);
JX = ~/mmml/.venv/lib/python3.13/site-packages/jax_md. ~/karml-test/karml was NOT diffed against mmml-perf [?].

## 0. Bottom line
1. Both engines feed their barostat the ATOMIC affine strain derivative: x_i -> (1+e)x_i, h -> (1+e)h, P = (2K_atoms - dE/de)/(3V). Neither uses a molecular
   (centroid / rigid-COM) virial. [V] CHARMM: C/dynamc/prssre.F90 PRSINT l.428-687, VIRAL l.840-901; JAX-MD: R/jaxmd_runner.py l.1023-1192, JX/quantity.py l.202-235, JX/simulate.py l.886-899.
2. CHARMM sees the ML + MM-tail energy only as forces on primary atoms, so its VIRAL (sum x_i F_i) lacks the lattice term. mmml adds it from a cell gradient of the
   same JAX energy (strain_virial.py) via the patched `mlpot_set_virial` hook. Hence CHARMM+MLpot and JAX-MD use the same definition for the ML + tail energy. [V]
3. The Ewald-tail "+104 atm (centroid strain) vs +55 atm (atomic strain)" is an estimator difference on a frozen frame (section 3.2), not an engine bug. The
   engines use the atomic number (+55). README confirms: acetone_ewald_npt/README.md "Validation done", check_tail_vs_ref.json frames 60/70: 104.17 vs 54.80 and 152.19 vs 111.26 atm [V].
4. NOT confirmed from the task brief: (a) analysis/acetone_ewald_npt/call1_reference.json does not exist (dir holds README.md, check_tail_vs_ref.json,
   ewald_tail.py, run_variant.sh, submit_production.sh, empty runs/); (b) "-1910.56" appears in no json/log/md/py/sh I could grep; (c) the code has NO automatic comparison
   with a CPU reference: it only prints the correction trace and dP at call 1 and every 1000th call (P/mlpot/hybrid_mlpot.py l.1176-1183). submit_production.sh l.2 says
   production waits for "the call-1 virial checks". So the paper's "every NpT start was checked" is an external procedure whose artefact I could not find [?].
5. Old note "molpair MM is NVT/NVE only" is outdated: `--jaxmd-molpair-mm` supports NVT/NVE/NpT (orthorhombic) (R/jaxmd_runner.py l.1496, 1868) [V].

## 1. Definitions
1.1 Atomic virial, CHARMM: VIRAL (prssre.F90 l.865-897) W_ab = -sum_i x_ia dE/dx_ib over primary AND image atoms (energy.F90 l.2447: loop 1..NATOMT), so periodic
    pair forces carry the lattice shift. P_int = (VPART + VIRI)/V with VPART = sum m v v/2 over all atoms (PRSINT l.560-640, 121-139): atomic kinetic term. VIRSHK
    (l.749-835) adds the SHAKE constraint virial. CPT keyword `pint pconst` (pycharmmCommands.py l.171, 212, 384): doc/pressure.info note 8 "internal virial, atoms
    instantaneously scaled homogeneously" = atomic scaling. The piston acts on the tensor trace for an isotropic cell.
1.2 Strain virial (JAX-MD, and what strain_virial.py reproduces): W_ab = -dE/de_ab with positions and cell scaled together
    = sum_i F_ia x_ib - sum_c (dE/dh)_ac h_bc (strain_virial.py l.1-20). Differs from the primary-atom sum x F by the explicit-cell term -G h^T.
1.3 Molecular (centroid) virial: scale only molecular reference points c_m, keep u_i = x_i - c_m fixed. W_mol = W_atom - sum_i u_i (x) F_i^{tot}. mmml's "COM" is the
    UNWEIGHTED atomic centroid (P/calculator_utils.py l.89-110 docstring; mm_energy_forces.py l.2435), so "centroid strain" in the Ewald study = unweighted-centroid scaling,
    not a mass-COM rigid-body strain. Kinetic term: atomic uses all atoms' K; molecular uses centroid/COM K only.
    P_atom and P_mol have equal equilibrium averages when the Hamiltonian is the same and forces are exact -dE/dx, because <sum u_i.F_i^{tot}> + 2<K_int> = 0
    (virial theorem for internal degrees of freedom; includes bonded and constraint forces). Instantaneous values, and responses of the averages to a frozen-frame
    Hamiltonian perturbation, differ. [I, textbook]
1.4 Constraints: CHARMM atomic P with SHAKE requires VIRSHK. For the ACO/DCM ML runs md_system.py l.408 says "no classical SHAKE on this path" and run_variant.sh passes no
    SHAKE option; pycharmmCommands.py l.87 `shake bonh para ...` is a generic template (l.274 commented) [V for text; ?: whether the actual production run.log issues SHAKE].
    JAX-MD ACO/DCM is flexible (RATTLE only via --rigid-water; docs/hybrid-bonded-intra.md l.219: molecular virial exists as analysis helper `molecular_virial_decomposition`,
    md/constraints/rattle.py l.280, "not the production barostat path") [V].
1.5 Centroid-dependent switching. E_tail = sum_{a<b} s(R_ab) sum_{i in a, j in b} v(r~_ij), R_ab = |c_b - c_a - n h| (centroid MIC), s = handoff * taper
    (mm_energy_forces.py l.2666-2735; mm_molpair.py l.1-20). Force on atom i in a: s v' r^ + s'(R) (R^/N_a) E_pair(a,b): the w' term is shared equally by all atoms of a
    molecule (mass independent) and acts opposite on b. Its virial sum_i x_i.F_i = s' E_pair R^.(c_b - c_a) depends on centroids only, so it is IDENTICAL under atomic and
    centroid strain. The pair term v(r_ij), r_ij = R + (u_j - u_i), is what differs: atomic strain also stretches u. The difference is sum_i u_i (x) F_i^{pair}, large for
    polar molecules (acetone Coulomb) [I]. ML dimer switching uses the same centroid R and lattice shift (mmml_calculator.py l.794-806, 2998, 4809).
1.6 Minimum-image terms. Atom MIC mic_displacement = cart(dS - round(dS)) (pbc_utils_jax.py l.207-212): jnp.round has zero gradient, net d r/dh at fixed dR is -n, i.e. the image
    term is present [V by reading]. `_dimer_lattice_shift` (mmml_calculator.py l.794-806), `make_monomers_whole` (l.746-757) and molpair `shift = -stop_gradient(round(dcom@inv)) @ cell`
    (mm_molpair.py l.488-491) keep the cell dependence on purpose (comment: stop_gradient on the whole shift dropped the image-pair virial; water at 1 bar blew up).
    Stale helper: pbc_utils_jax.wrap_dimer_monomer_b (detach_shift=True, l.224-262) would drop it, but mmml_calculator does not call it (grep) [V].

## 2. Per code path
A = atomic affine scaling felt by the barostat.

| Term | pyCHARMM + MLpot (CPT / Langevin piston) | JAX-MD (npt_nose_hoover) |
|---|---|---|
| CGenFF bonded intramolecular | native CHARMM, in VIRAL (primary atoms only is exact for in-molecule bonds). A [V] | only if present in the JAX energy (hybrid-bonded-intra.md); same-Hamiltonian check needed [?]. Anything in energy_of_real is differentiated: A |
| ML monomer + dimer (PhysNet/PET student), centroid switch | JAX forward, forces to atoms. `forward_vir_fn` = value_and_grad wrt box at fixed positions (hybrid_mlpot.py l.463-479). Correction = -(G h^T)^T + dx^T F (strain_virial.py l.101-120); pushed by mlpot_set_virial (C/api/api_func.F90 l.463-480); added in energy.F90 l.2459 right after VIRAL. Analytic autodiff, no finite difference. A | same energy_of_real in `make_npt_energy_fn` (R l.1023-1192); virial mode `fd` (central diff, h 1e-3 f32), `fd64` (default for f32 state under x64: f64 diff, h 1e-5), or `analytic` (VJP positions + forward-mode box). A |
| MM tail: CGenFF LJ + Coulomb, soft core, centroid weight s(R) | in the same JAX energy (`jax_mic`; CHARMM ELEC/VDW zeroed on ML atoms, hybrid_mlpot.py l.90-125 docstring). Autodiff => A incl. s'(R) and image term | same energy; molpair path (mm_molpair.py) also cell-differentiable. A |
| jax_pme / Ewald add-on (`periodic_mm_config`) | NpT REFUSED (hybrid_mlpot.py l.1129-1132): host pure_callback, no cell gradient | not tested under NpT [?] |
| Experimental Ewald tail (acetone_ewald_npt/ewald_tail.py, MMML_EWALD_TAIL=1 hook) | cell traced, so enters the same correction; A. README: 2-D hook inside real MLpot/CPT path "untested" | not wired [?] |
| Polarisation E_pol (mmml.md.polarization) | no hook | added in `_npt_energy_of_real` / force with box_eff (R l.2431-2455) so in strain virial; BUT make_pol_energy_fn docstring (md/polarization.py l.105-108) says "fixed box only (NVT/NVE), box ignored" vs runner comment l.2175-2177 "NpT adds term with box_eff". Check [?] |
| Kinetic term | atomic K, Hoover thermostat + Langevin piston (PGAMMA 5/ps, PMASS) | 2K/(3V), K all atoms; NHC barostat, ISOTROPIC scalar strain only (JX/simulate.py l.761-767) |
| Units | AKMA | dt * unit['time'] (R l.2290-2296); old 98x short-step bug fixed [V] |

Notes
 * c49 vs c52a1: MLpot energy lives in USER or MLPO/MLEL (mlpot_eterms.py l.1-15). `charmm_npr256_virial` build supplies the hook; `require_charmm_virial_hook` fails closed
   if the lib lacks it (strain_virial.py l.78-93) [V].
 * The correction is staged only while a CPT segment with pmass>0 runs, or MMML_MLPOT_STRAIN_VIRIAL=1 (strain_virial.py l.45-76, test l.51-62). NpT with spatial MLpot or no box raises
   (hybrid_mlpot.py l.1121-1128). pmass=0 segments use the bare central-atom sum (irrelevant at constant V) [V].
 * `rewrap` term: callback evaluates on a rewrapped copy; sum_i (x_eval - x_charmm)F_i makes the total the strain virial at CHARMM coordinates (tests/unit/test_mlpot_strain_virial.py l.34-48).
 * Existing tests: test_mlpot_strain_virial.py (algebra on toy numbers), test_npt_analytic_virial.py (analytic vs FD vs fd64, f64), test_charmm_ml_virial_identity.py +
   P/mlpot/virial_compare.py (toy MIC harmonic). None compares CHARMM and JAX-MD on the real ACO/DCM Hamiltonian. virial_compare.py docstring (l.1-12) still says CHARMM = sum x F
   and JAX = strain "disagree": predates strain_virial.py and is misleading now. scripts/validate_virial_vs_charmm.py: "written, unit tested, NEVER RUN" (docs/HANDOFF-npt-des-hybrid.md l.165, Aug).
 * R l.1056-1062 comment claims fd64 is "within ~3 atm of CHARMM's VIRI"; I found no data behind it [?].

## 3. Where definitions/implementations can differ; what it influences
3.1 For the ML + MM-tail energy the definition is the same (A). Residual engine differences [I unless noted]:
  a. Estimator of dE/de: CHARMM exact autodiff; JAX-MD central difference. Plain f32 fd has 0.1-2 katm noise per call (comment R l.1068-1072); fd64 ~ few atm. Zero-mean noise barely moves
     mean density but inflates apparent P fluctuations and can bias compressibility from <dV^2>.
  b. Precision: ML f32 with f64 box promotion in the CHARMM callback vs f32 state in JAX-MD (fd64 imitates the promotion).
  c. Barostat dynamics: stochastic Langevin piston vs deterministic NHC with tau = 10000 dt default (R l.2423-2424). Same <rho> in principle; relaxation time and volume-fluctuation
     spectrum differ, so compressibility from fluctuations is only comparable after >> tau_p sampling.
  d. DOF/kinetic term: CHARMM removes COM translation, JAX-MD K uses all 3N: O(1/N) of the kinetic pressure (~1 atm for N ~ 5000 atoms): negligible.
  e. Neighbour lists/skins do not change the energy by construction (mm_molpair.py l.12-17) apart from f32 summation order.
3.2 Frozen-frame tail shift is not the physical shift. <P>_1 - <P>_0 = <dP>_0 - beta Cov_0(P_0, dE) + ..., and both P_atom and P_mol are unbiased -dF/dV
    estimators, so the total agrees; the covariance term compensates the +104 vs +55 gap [I]. For the NpT density effect of the Ewald tail use the atomic estimator (+55 atm
    on frame 60) and say so; do not use +104 as "what the barostat sees". Order of magnitude of the density effect: kappa_T(acetone) ~ 1e-4 atm^-1 x 55 atm ~ 0.5% (verify kappa_T) [I].
3.3 Absolute offsets: the historical bug (central-atom sum x F) read 0.7-1.7 katm too high from the ML term alone on 32 A boxes (strain_virial.py l.5-9 [V as comment]) and
    other earlier bugs (cotangent None => P = 2K/3V; perturbation as p^(1/3) => P_kin + P_vir/3; npt-campaign-status-2026-08-02.md l.40-55). All fixed in the perf branch; MMML_NPT_VIRIAL_SELFCHECK=1 (R l.1224, 3250) is the in-situ guard on the JAX side. These dwarf the definition issues above.
3.4 Densities / compressibility / dHvap (isobaric): density responds to dP via kappa_T (3.2); <E_liq> shifts by (dE/drho) delta rho, small compared with dHvap uncertainty for dP of tens of atm
    (should be estimated from data; [?]). Compressibility from <dV^2>/(kT<V>) inherits (a),(c). dHvap from H = <E> + P<V> at the barostat P=1 atm only depends on the virial
    definition through density.
3.5 Cutoff/finite size: tail ends at R_off = mm_switch_on + width = 10.5 A with list radius + 2*extent < L/2 (mm_energy_forces.py l.296-356, 530-545). No long-range-correction pressure for
    LJ/Coulomb beyond 10.5 A in either engine (CHARMM LRVDW block exists, energy.F90 ~l.2462, but VDW is zeroed on ML atoms) [?: confirm not active]. Same bias in both engines, but affects absolute density.
    Energy conservation is unaffected by any virial choice (forces are exact gradients); only barostat coupling is.

## 4. Flags
F1 virial_compare.py / test_charmm_ml_virial_identity.py docstrings obsolete (see section 2 notes).
F2 polarization docstring vs runner (box dependence under NpT).
F3 "COM" = unweighted centroid everywhere (names `com`, `monomer_coms_segment`); mass-weighted COM would give different s'(R) force distribution but the same equilibrium thermodynamics.
F4 Call-1 reference not found / no in-code comparison (section 0.4).
F5 jax-md barostat is isotropic-scalar only; CHARMM isotropic cell uses trace as well. Fine for cubic, but shear stress is neither enforced nor reported.
F6 `_live_box` (hybrid_mlpot.py l.490-496) takes the box from owner-level state; if it lags the piston by a step the correction uses the old h. Not tested [?].

## 5. Cheap tests (analysis only)
T1 Same-frame engine parity on stored frames (aco_npt_36A / dcm_npt_36A npz, ~10 frames, f64 CPU): CHARMM callback with MMML_MLPOT_STRAIN_VIRIAL=1 (`_last_strain_virial_kcal`,
   hybrid_mlpot.py l.1174) + `PRESsure INSTantaneous` trace vs jaxmd `barostat_dU_deps` (R l.1195) in analytic, fd64, fd. Target agreement ~1 atm. This also produces the "call-1 reference" artefact.
T2 Term-by-term atomic vs centroid strain: dE/de for ML monomer, ML dimer, MM LJ, MM Coulomb, Ewald tail with (A) x,h scaled and (M) x = (1+e)c + u. Intramolecular terms give 0 under M; the
   gap P_atom - P_mol = sum u.F^{inter}/3V by term. Expect the 104 vs 55 type gap only in Coulomb.
T3 Equilibrium identity: on ~500 frames of an existing NpT run compute <P_atom>, <P_mol> (with full forces, atomic/centroid KE). Equal within error => forces consistent with the energy (catches s'(R) errors).
T4 Strain finite difference in f64: E(1+-1e-4) vs analytic correction + sum x F on 5 frames incl. a molecule split across the face and centroid pairs near 4.5/6.0/10.5 A.
T5 Paired 200-ps NpT, same start/checkpoint/switch (6.0/4.5), fd64 JAX-MD vs pyCHARMM: <rho>, <P_inst> (should be 1 atm), std(V). Density gap > ~0.3% => look at barostat (3.1c), precision (3.1b), then LRC.
T6 JAX-MD noise: std of fd, fd64, analytic P over repeated evaluations on one ACO 379 frame.
T7 LJ long-range-correction estimate beyond 10.5 A from CGenFF epsilon/sigma and g=1, vs kappa_T density sensitivity.
T8 NVT shift: <P_atom> for ctl vs ewt tail variants in short NVT runs, to measure the covariance term in 3.2 directly.

## 6. Unresolved
 - Existence/provenance of call1_reference.json and -1910.56 (is it a CPU evaluation of the virial_correction_kcal trace in kcal/mol at call 1?).
 - Does the production ACO/DCM pyCHARMM run use SHAKE? Check an actual run.log.
 - Which intramolecular terms are in the JAX-MD Hamiltonian vs CHARMM (needed for T1 to be same-H).
 - ~/karml-test/karml not diffed; polarisation box dependence under NpT; whether any LRC is active in CHARMM.

## Author answers to the open questions (18 Nov 2026, evening; from the user, not verified in code)
- SHAKE: not used for the ML/MM production runs; the option exists in principle (generic template in pycharmmCommands.py) but should not be active.
- Long-range (beyond-cutoff) correction in CHARMM: none should be active; none is intended in the JAX path either.
- Polarisation energy under NpT: probably depends on the box (the dense MIC Thole term is built with the live box); not checked in code.
- Intramolecular CGenFF terms: the JAX-MD energy carries ELEC and VdW; a strict engine parity check was done earlier (see analysis/engine_parity: max |dE|/N <= 3e-8 kcal/mol, max |dF| <= 9e-7 kcal/mol/A, float64). That check covers energies and forces; whether it also covered the strain virial / pressure is NOT recorded here (ask the author).
- Still unanswered: the source of the 'call-1 strain-virial reference' (-1910.56 kcal/mol) cited by the Ewald-tail agent (no such file found); the live-box lag in _live_box.

## Addendum 18 Nov (late), after the term-by-term numerics v2 (see README.md of this directory)
* **Call-1 reference exists**: `training/acodcm_mp2/val_starts/call1_reference.json` (not under `acetone_ewald_npt/`). It holds the verified call-1 strain-virial correction traces (kcal/mol) for the NpT starts: acetone good -1910.56 (known bad -1218.59), DCM good -1392.2 (known bad -1062.06), tolerance 1.0; "good = a fresh CPU/float64 recompute". Section 0.4 (a), (b) and flag F4 above are therefore superseded (the file and the -1910.56 do exist). Whether those starts can be tied to the stored 36 A frames was not tested.
* **T1 / T2 / T3 partly done**: for the 20 stored frames per liquid the float64 `dE/ds` of the full hybrid energy was decomposed by term for atomic and molecular strain (T2), the internal-virial-theorem identity (T3) holds within error for both liquids, and the recomputed atomic `dE/ds` was compared with `-3 x VIRI` of the production DYNA log: acetone agrees to 0.012 kcal/mol on 20/20 frames; DCM energy and force RMS agree on 19/20 frames but the logged virial is lower by 331 +- 96 kcal/mol (SD), frame 206 being a different state (open question in README.md).
* **v1 numerics bug**: the old script used a taper width of 4.5 A for DCM (production: 5.0 A, taper to 11 A); the DCM rows of the v1 table are superseded.
* Hybrid energy: bonded CGenFF terms are absent (exactly 0 in CHARMM in the engine-parity single points), the short-range wall, MBD, flat-bottom and COM-restraint terms evaluate to 0 on all 40 frames.
