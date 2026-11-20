#!/usr/bin/env python
"""Atomic vs molecular (centroid) strain derivative of the full ML/MM hybrid energy, term by term, on stored NpT frames.

usage:  virial_hybrid.py <aco|dcm> [--frames 4,8,...] [--out DIR] [--no-ewald] [--no-forces]
Environment (no cluster paths are hard-coded):
  MMML_PERF      checkout of the mmml code (branch perf/mlmm-jaxmd): contains mmml/ and its CGenFF parameter file
  TRAJ_STORE     directory with {aco,dcm}_npt_36A.npz (keys pos, box, names, types, resid, charges)
  MMML_BOXES     directory with {aco379,dcm439}_36A/model.{psf,crd}  (production topology)
  MMML_CKPT_DIR  directory with {aco,dcm}_omol_l_A_v2_best.json      (PhysNet student checkpoints)
  CHARMM_HOME / CHARMM_LIB_DIR  pyCHARMM build (only used to read the PSF / set up the calculator; no dynamics is run)
Everything runs in float64 on CPU (JAX_ENABLE_X64=1, MMML_ML_DTYPE=float64).

Definitions (s = isotropic strain parameter, s = 1 at the stored frame, V = L^3):
  atomic    strain: x_i -> s x_i,                      L -> s L
  molecular strain: x_i -> x_i + (s-1) c_m(i),          L -> s L     (c_m = UNWEIGHTED atom centroid of the whole molecule, as in the production switching;
                                                                      u_i = x_i - c_m fixed)
  P = -(dE/ds)/(3V) (+ kinetic);  dE/ds in kcal/mol,  P in atm (1 kcal/mol/A^3 = 68568.4 atm).
Layer 1 (production calculator, mmml_calculator.setup_calculator -> spherical_cutoff_calculator): forward-mode jvp in s of every energy field
  (energy, ML monomer 'internal_E', ML two-body 'ml_2b_E', MM 'mm_E' (Coulomb+LJ), wall, MBD, flat-bottom, COM restraint) in both modes,
  the weight part of the ML two-body term by a central difference in the cutoff scale lambda (s(R; on, w) -> s(R; on/lambda, w/lambda) = s(lambda R)),
  central finite differences of the total energy in s, and the explicit-force route (-sum F.dx/ds) used by the engines.
Layer 2 (standalone pair-resolved kernel, validated against Layer 1's mm_E): Coulomb / LJ with the production weight, tapered Coulomb,
  Ewald (cross-molecule), per-atom-pair and per-molecule-pair tangents split into weight part (s'(R) R E_pair) and pair part (s(R) sum r v'),
  binned in atom-atom distance r and in centroid distance R_ab.
"""
import os, sys, json, time, argparse
os.environ.setdefault("JAX_PLATFORMS", "cpu"); os.environ["JAX_ENABLE_X64"] = "1"; os.environ.setdefault("MMML_ML_DTYPE", "float64")
from pathlib import Path
import numpy as np

MMML_PERF = os.environ["MMML_PERF"]; sys.path.insert(0, MMML_PERF)
TRAJ_STORE = Path(os.environ["TRAJ_STORE"]); BOXES = Path(os.environ["MMML_BOXES"]); CKPT_DIR = Path(os.environ["MMML_CKPT_DIR"])
PRM = Path(MMML_PERF) / "mmml/data/charmm/par_all36_cgenff.prm"
EV2KCAL = 23.060547830619026
ATM = 68568.4                       # kcal/mol/A^3 -> atm
KC = 332.063711                     # Coulomb constant of mm_energy_forces.py (kcal A / mol / e^2)
ON, MLW, RMIN = 6.0, 1.5, 4.05      # mm_switch_on, ml_switch_width, mm_r_min
NMOL = {"aco": 379, "dcm": 439}; MMW = {"aco": 4.5, "dcm": 5.0}   # production mm_switch_width per liquid (taper ends at 10.5 / 11.0 A)
ALPHA, KMAX = 0.25, 11
OUTDIR = os.environ.get("VIRIAL_OUT", "virial_out")
R_EDGES = np.arange(0.0, 33.0 + 1e-9, 0.5)     # centroid-distance bins (A); the MIC centroid distance can reach sqrt(3)L/2
r_EDGES = np.arange(0.0, 34.0 + 1e-9, 0.5)     # atom-atom distance bins (A)


# ---------------------------------------------------------------- weights (same functions as calculator_utils / mm_energy_forces)
def make_weights(width):
    import jax.numpy as jnp
    def sharp(r, x0, x1, g):
        s = jnp.clip((r - x0) / (x1 - x0), 0.0, 1.0) ** g
        return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))
    def w_taper(R):                  # trunc-study taper: 1 inside the hand-off (ML region exact), 1-sharp(R,6,6+w,3) beyond
        return jnp.where(R < ON, 1.0, 1.0 - sharp(R, ON, ON + width, 3.0)) * (R < ON + width)
    def w_prod(R):                   # production MM weight: hand-off x taper x (R >= mm_r_min)
        return sharp(R, ON - MLW, ON, 1.0) * (1.0 - sharp(R, ON, ON + width, 3.0)) * (R >= RMIN)
    return sharp, w_taper, w_prod


def read_lj(types):
    d = {}; sec = False
    for ln in open(PRM):
        if ln.startswith("NONBONDED"): sec = True; continue
        if sec and ln.startswith(("HBOND", "END", "NBFIX")): break
        if sec and ln.strip() and not ln.startswith(("!", "*", "cutnb", " ")):
            p = ln.split("!")[0].split()
            if len(p) >= 4 and p[0] in types and p[0] not in d: d[p[0]] = (abs(float(p[2])), float(p[3]))   # eps, rmin/2
    assert set(d) == set(types), (set(types) - set(d))
    return d


def load_frame(mol, f):
    d = np.load(TRAJ_STORE / f"{mol}_npt_36A.npz")
    resid = d["resid"]; nm = len(np.unique(resid)); na = len(resid) // nm
    names = d["names"][:na]; c0 = list(names).index("C1" if mol == "aco" else "C")
    L = float(d["box"][f][0]); X = d["pos"][f].astype(float).reshape(nm, na, 3)
    X = X - L * np.round((X - X[:, c0:c0 + 1, :]) / L)       # whole molecules (MIC about the central atom)
    masses = d["masses"][:na].astype(float)
    return X, d["charges"][:na].astype(float), d["types"][:na], L, nm, na, masses, int(d["box"].shape[0])


def frame_list(mol, nfr):
    return list(range(4, 81, 4)) if mol == "aco" else [int(x) for x in np.linspace(20, nfr - 1, 20)]


# ---------------------------------------------------------------- Layer 1: production calculator
def build_calculator(mol):
    nmol = NMOL[mol]; res = mol.upper()
    box_dir = BOXES / f"{mol}{nmol}_36A"; ckpt = CKPT_DIR / f"{mol}_omol_l_A_v2_best.json"
    out_dir = Path(os.environ.get("VIRIAL_TMP", "virial_tmp")) / f"setup_{mol}"; out_dir.mkdir(parents=True, exist_ok=True)
    argv = ["--backend", "pycharmm", "--ml-potential-mode", "physnet", "--mlpot-pbc", "--from-psf", str(box_dir / "model.psf"), "--from-crd", str(box_dir / "model.crd"),
            "--skip-cluster-build", "--box-size", "36", "--composition", f"{res}:{nmol}", "--no-mc-density-equalize", "--density-prep-mode", "off",
            "--no-calculator-pre-minimize", "--no-monomer-physnet-mini", "--no-charmm-pre-minimize", "--no-pre-minimize", "--dynamics-overlap-action", "off",
            "--no-dynamics-monomer-health", "--charmm-image-mlpot-min-distance", "0", "--temperature", "300", "--checkpoint", str(ckpt), "--no-echeck", "--allow-high-grms",
            "--setup", "pbc_npt", "--md-stages", "equi", "--mm-switch-on", str(ON), "--mm-switch-width", str(MMW[mol]), "--ml-switch-width", str(MLW),
            "--output-dir", str(out_dir), "--job-name", "virial_v2"]
    from mmml.cli.run.md_system import build_parser
    args = build_parser().parse_args(argv)
    import mmml.interfaces.pycharmmInterface.import_pycharmm  # noqa: F401
    from mmml.interfaces.pycharmmInterface.mlpot.pbc_env import setup_charmm_environment
    from mmml.interfaces.pycharmmInterface.mlpot.setup import get_charmm_positions_array
    from mmml.interfaces.pycharmmInterface.mlpot.staged_workflow import _load_or_build_cluster
    from mmml.interfaces.pycharmmInterface.utils import get_Z_from_psf
    from mmml.interfaces.pycharmmInterface.cutoffs import CutoffParameters
    from mmml.interfaces.pycharmmInterface.mmml_calculator import setup_calculator
    _load_or_build_cluster(args)
    setup_charmm_environment(use_pbc=True, cubic_box_side_A=36.0, workflow_args=args)
    r_start = np.asarray(get_charmm_positions_array(), dtype=np.float64); z = np.asarray(get_Z_from_psf(), dtype=int)
    atoms_per = [z.size // nmol] * nmol
    cutoff = CutoffParameters(ml_switch_width=args.ml_switch_width, mm_switch_on=args.mm_switch_on, mm_switch_width=args.mm_switch_width)
    factory = setup_calculator(ATOMS_PER_MONOMER=atoms_per, N_MONOMERS=nmol, ml_switch_width=args.ml_switch_width, mm_switch_on=args.mm_switch_on,
                               mm_switch_width=args.mm_switch_width, doML=True, doMM=True, doML_dimer=True, debug=False, model_restart_path=ckpt,
                               MAX_ATOMS_PER_SYSTEM=max(atoms_per) * 2, cell=36.0, verbose=False, ml_potential_mode="physnet")
    calc, scc, get_update_fn = factory(atomic_numbers=z, atomic_positions=r_start, n_monomers=nmol, cutoff_params=cutoff, doML=True, doMM=True, doML_dimer=True,
                                       backprop=False, debug=False, energy_conversion_factor=1.0, force_conversion_factor=1.0, verbose=False)
    return z, nmol, cutoff, scc, get_update_fn


FIELDS = ["energy", "ml_internal", "ml_twobody", "mm_total", "wall", "mbd", "flat_bottom", "com_restraint"]


def layer1(mol, frames, do_forces=True):
    import jax, jax.numpy as jnp
    from mmml.interfaces.pycharmmInterface.mm_energy_forces import refresh_mm_pairs
    from mmml.interfaces.pycharmmInterface.cutoffs import CutoffParameters
    z, nmol, cutoff, scc, get_update_fn = build_calculator(mol)
    zj = jnp.asarray(z, dtype=jnp.int32)

    def fields(Xs, boxL, pidx, pmask, cut):
        o = scc(atomic_numbers=zj, positions=Xs, n_monomers=nmol, cutoff_params=cut, doML=True, doMM=True, doML_dimer=True,
                mm_pair_idx=pidx, mm_pair_mask=pmask, box=jnp.full((3,), boxL))
        g = lambda n: jnp.asarray(getattr(o, n), dtype=jnp.float64).reshape(-1)[0]
        return jnp.stack([g("energy"), g("internal_E"), g("ml_2b_E"), g("mm_E"), g("wall_E"), g("mbd_E"), g("flat_bottom_E"), g("com_restraint_E")]), o

    def strained(X, cm, sp, mode):
        return X * sp if mode == "at" else X + (sp - 1.0) * cm[:, None, :].repeat(X.shape[1], 1)

    def tang_fn(mode):
        @jax.jit
        def f(X, cm, L0, pidx, pmask, tp, tb):
            def g(sp, sb):
                return fields(strained(X, cm, sp, mode).reshape(-1, 3), L0 * sb, pidx, pmask, cutoff)[0]
            return jax.jvp(g, (1.0, 1.0), (tp, tb))
        return f
    tang = {m: tang_fn(m) for m in ("at", "mol")}

    @jax.jit
    def val_force(X, L0, pidx, pmask):
        v, o = fields(X.reshape(-1, 3), L0, pidx, pmask, cutoff)
        return v, jnp.asarray(o.forces), jnp.asarray(o.internal_F), jnp.asarray(o.ml_2b_F), jnp.asarray(o.mm_F), jnp.asarray(o.ml_n_active_dimers)

    def lam_cut(lam):
        return CutoffParameters(ml_switch_width=MLW / lam, mm_switch_on=ON / lam, mm_switch_width=MMW[mol] / lam)

    def val_only(X, L0, pidx, pmask, lam):
        return np.asarray(fields(X.reshape(-1, 3), L0, pidx, pmask, lam_cut(lam))[0])

    res = []
    for f in frames:
        if (Path(OUTDIR) / f"L1_{mol}_frame{f:03d}.json").exists(): continue      # resume after a crash
        t0 = time.time()
        X, q, types, L, nm, na, masses, nfr = load_frame(mol, f)
        Xf = X.reshape(-1, 3); box = np.array([L, L, L])
        ud = get_update_fn(Xf, cutoff, box=box); pidx, pmask = refresh_mm_pairs(ud, Xf, box, positions_are_cartesian=True)
        cm = X.mean(1); Xj = jnp.asarray(X); cmj = jnp.asarray(cm)
        rec = dict(mol=mol, frame=f, L=L, V=L ** 3, n_mol=nm, n_atoms=nm * na)
        out = {}
        for mode in ("at", "mol"):
            for name, (tp, tb) in dict(total=(1.0, 1.0), pos=(1.0, 0.0), box=(0.0, 1.0)).items():
                if mode == "mol" and name == "box": continue      # box-only tangent is mode independent
                v, t = tang[mode](Xj, cmj, L, pidx, pmask, tp, tb)
                out[(mode, name)] = np.asarray(t) * EV2KCAL
                if name == "total" and mode == "at": rec["E0_kcal"] = (np.asarray(v) * EV2KCAL).tolist()
        for fld_i, fld in enumerate(FIELDS):
            for mode in ("at", "mol"):
                rec[f"L1.{fld}.{mode}.dEds"] = float(out[(mode, "total")][fld_i])
                rec[f"L1.{fld}.{mode}.dEds_pos"] = float(out[(mode, "pos")][fld_i])
                rec[f"L1.{fld}.{mode}.dEds_box"] = float(out[("at", "box")][fld_i])
        rec["L1.E0_kcal"] = rec.pop("E0_kcal")
        # finite differences of the total energy (and fields) in s, both modes
        h = 1e-5
        for mode in ("at", "mol"):
            ep = np.asarray(fields(strained(Xj, cmj, 1 + h, mode).reshape(-1, 3), L * (1 + h), pidx, pmask, cutoff)[0]) * EV2KCAL
            em = np.asarray(fields(strained(Xj, cmj, 1 - h, mode).reshape(-1, 3), L * (1 - h), pidx, pmask, cutoff)[0]) * EV2KCAL
            for fld_i, fld in enumerate(FIELDS): rec[f"L1.{fld}.{mode}.dEds_fd"] = float((ep[fld_i] - em[fld_i]) / (2 * h))
        # weight part of the ML two-body term and of the MM tail (cutoff-scale derivative at fixed geometry)
        for hl, suf in ((1e-4, ""), (5e-4, "_h5e-4")):
            vp = val_only(Xj, L, pidx, pmask, 1 + hl) * EV2KCAL; vm = val_only(Xj, L, pidx, pmask, 1 - hl) * EV2KCAL
            for fld_i, fld in enumerate(FIELDS): rec[f"L1.{fld}.wpart_lambdaFD{suf}"] = float((vp[fld_i] - vm[fld_i]) / (2 * hl))
        # explicit forces route + per-term identity (at - mol) = -sum u.F
        if do_forces:
            v, F, Fi, F2, Fm, nact = val_force(Xj, L, pidx, pmask)
            u = X - cm[:, None, :]
            xx = X.reshape(-1, 3); ccm = np.repeat(cm, na, axis=0)
            for key, Fa in (("total", F), ("ml_internal", Fi), ("ml_twobody", F2), ("mm_total", Fm)):
                Fa = np.asarray(Fa, dtype=float) * EV2KCAL
                rec[f"L1.F.{key}.sum_xF_neg"] = float(-(Fa * xx).sum())                  # = dE/ds|_pos for atomic strain
                rec[f"L1.F.{key}.sum_cF_neg"] = float(-(Fa * ccm).sum())                 # = dE/ds|_pos for molecular strain
                rec[f"L1.F.{key}.sum_uF_neg"] = float(-(Fa * u.reshape(-1, 3)).sum())    # = (at - mol) position tangent
            rec["L1.n_active_dimers"] = int(nact)
            rec["L1.n_atoms_force_rms"] = float(np.sqrt((np.asarray(F) ** 2).mean()))
        rec["t_layer1_s"] = time.time() - t0
        json.dump(rec, open(Path(OUTDIR) / f"L1_{mol}_frame{f:03d}.json", "w"), indent=1)
        res.append(rec)
        print(f"[L1 {mol} {f}] t={rec['t_layer1_s']:.0f}s  dEds_at={rec['L1.energy.at.dEds']:.4f} mol={rec['L1.energy.mol.dEds']:.4f} (kcal/mol)", flush=True)
    return res


# ---------------------------------------------------------------- Layer 2: pair-resolved kernel
def pair_index(X, L, rmax=None):
    c = X.mean(1); i, j = np.triu_indices(len(c), 1); d = c[i] - c[j]; d -= L * np.round(d / L)
    if rmax is None: return i, j
    k = np.linalg.norm(d, axis=1) < rmax; return i[k], j[k]


def layer2(mol, frames, do_ewald=True):
    import jax, jax.numpy as jnp
    from jax.scipy.special import erfc
    sharp, w_taper, w_prod = make_weights(MMW[mol])
    w_bare = lambda R: jnp.ones_like(R)
    res = []
    for f in frames:
        if (Path(OUTDIR) / f"L2_{mol}_frame{f:03d}.json").exists(): continue      # resume after a crash
        t0 = time.time()
        X, q, types, L, nm, na, masses, nfr = load_frame(mol, f); V = L ** 3
        lj = read_lj(set(types)); eps = np.array([lj[t][0] for t in types]); rh = np.array([lj[t][1] for t in types])
        qj = jnp.asarray(q); Xj = jnp.asarray(X)
        rm = jnp.asarray(rh[:, None] + rh[None, :]); ep = jnp.asarray(np.sqrt(eps[:, None] * eps[None, :]))
        qq = jnp.asarray(q[:, None] * q[None, :])
        iu, ju = pair_index(X, L, None)          # ALL molecule pairs (needed for the bare-Coulomb / Ewald remainder bookkeeping)
        Rall = np.linalg.norm((lambda d: d - L * np.round(d / L))(X.mean(1)[iu] - X.mean(1)[ju]), axis=1)
        sel = Rall < ON + MMW[mol] + 0.5         # pairs that can carry production weight / taper
        iu_n, ju_n = iu[sel], ju[sel]
        rec = dict(mol=mol, frame=f, L=L, V=V, n_pairs_all=int(len(iu)), n_pairs_cut=int(sel.sum()))

        def geom(s, mode, iu_, ju_):
            P = Xj * s if mode == "at" else Xj + (s - 1.0) * Xj.mean(1, keepdims=True)
            Ls = L * s; com = P.mean(1)
            d = com[iu_] - com[ju_]; sh = Ls * jnp.round(d / Ls)
            R = jnp.linalg.norm(d - sh, axis=-1)
            rr = jnp.linalg.norm(P[iu_][:, :, None, :] - (P[ju_] + sh[:, None, :])[:, None, :, :], axis=-1)
            rr = jax.nn.softplus(20.0 * (rr - 0.6)) / 20.0 + 0.6     # production soft-core distance (mm_energy_forces.calculate_mm_pair_energies)
            return R, rr

        def pair_v(s, mode, iu_, ju_):
            R, rr = geom(s, mode, iu_, ju_)
            vc = KC * qq[None] / rr                                   # (npair, na, na) Coulomb, kcal/mol
            x6 = (rm[None] / rr) ** 6
            vl = ep[None] * (x6 * x6 - 2.0 * x6)                      # LJ
            return R, vc.sum((1, 2)), vl.sum((1, 2)), vc, vl

        out = {}
        for sel_name, (iu_, ju_) in dict(cut=(iu_n, ju_n), all=(iu, ju)).items():
            for mode in ("at", "mol"):
                (R, Vc, Vl, vc, vl), (Rd, Vcd, Vld, vcd, vld) = jax.jvp(lambda s: pair_v(s, mode, iu_, ju_), (1.0,), (1.0,))
                out[(sel_name, mode)] = [np.asarray(a) for a in (R, Vc, Vl, vc, vl, Rd, Vcd, Vld, vcd, vld)]
        # ---- weights and their R-tangents (tangent of R is R*Rdot/R: Rd from the jvp above, identical in both modes)
        def wt(fn, R, Rd):
            w, wd = jax.jvp(fn, (jnp.asarray(R),), (jnp.asarray(Rd),)); return np.asarray(w), np.asarray(wd)
        terms = {}
        # entries: term -> (selection, weight fn, which pair potential 'c'/'l')
        spec = {"coul_prod": ("cut", w_prod, "c"), "lj_prod": ("cut", w_prod, "l"), "coul_taper": ("cut", w_taper, "c"),
                "coul_bare_allpairs": ("all", w_bare, "c")}
        bins = {}; pp = {}
        for name, (sn, wfn, kind) in spec.items():
            for mode in ("at", "mol"):
                R, Vc, Vl, vc, vl, Rd, Vcd, Vld, vcd, vld = out[(sn, mode)]
                w, wd = wt(wfn, R, Rd)
                V_, Vd_ = (Vc, Vcd) if kind == "c" else (Vl, Vld)
                v_, vd_ = (vc, vcd) if kind == "c" else (vl, vld)
                E = float((w * V_).sum()); wpart = wd * V_; ppart = w * Vd_          # per molecule pair
                rec[f"L2.{name}.{mode}.E"] = E
                rec[f"L2.{name}.{mode}.dEds"] = float((wpart + ppart).sum())
                rec[f"L2.{name}.{mode}.dEds_wR"] = float(wpart.sum())                # s'(R) R E_pair part
                rec[f"L2.{name}.{mode}.dEds_pair"] = float(ppart.sum())              # s(R) sum r v'(r) part (mode specific)
                if sn == "cut" and name != "coul_bare_allpairs":                       # per molecule pair (a<b) table for the package
                    pp["R"] = R.astype(np.float32); pp[f"{name}.{mode}.w"] = wpart.astype(np.float32); pp[f"{name}.{mode}.pair"] = ppart.astype(np.float32)
                    if mode == "at": pp[f"{name}.E"] = (w * V_).astype(np.float32)
                # binned: by centroid distance R (full pair contribution, w part, pair part) and by atom-atom distance (pair part per atom pair)
                kR = np.clip(np.digitize(R, R_EDGES) - 1, 0, len(R_EDGES) - 2)
                nb = len(R_EDGES) - 1
                bins[f"{name}.{mode}.R.total"] = np.bincount(kR, wpart + ppart, nb); bins[f"{name}.{mode}.R.w"] = np.bincount(kR, wpart, nb)
                bins[f"{name}.{mode}.R.pair"] = np.bincount(kR, ppart, nb)
                bins[f"{name}.{mode}.R.E"] = np.bincount(kR, w * V_, nb)
                # atom-atom distances (unscaled geometry at s=1): recompute rr at s=1 for binning
                if mode == "at":
                    _, rr1 = geom(1.0, "at", *((iu_n, ju_n) if sn == "cut" else (iu, ju)))
                    rr1 = np.asarray(rr1)
                kr = np.clip(np.digitize(rr1.reshape(-1), r_EDGES) - 1, 0, len(r_EDGES) - 2)
                contrib = (w[:, None, None] * vd_).reshape(-1)                            # pair part per atom pair
                bins[f"{name}.{mode}.r.pair"] = np.bincount(kr, contrib, len(r_EDGES) - 1)
                bins[f"{name}.{mode}.r.E"] = np.bincount(kr, (w[:, None, None] * v_).reshape(-1), len(r_EDGES) - 1)
                assert abs(bins[f"{name}.{mode}.r.pair"].sum() - ppart.sum()) < 1e-7 * (1 + abs(ppart.sum())), (name, mode)
                assert abs(bins[f"{name}.{mode}.R.total"].sum() - (wpart + ppart).sum()) < 1e-7 * (1 + abs((wpart + ppart).sum()))
        for t in spec:   # weight part must be identical in both modes
            a, b = rec[f"L2.{t}.at.dEds_wR"], rec[f"L2.{t}.mol.dEds_wR"]
            assert abs(a - b) < 1e-8 * (1 + abs(a)), (t, a, b)
        # ---- Ewald (cross-molecule, full - intramolecular bare - Gaussian self), dense
        if do_ewald:
            ns = np.arange(-KMAX, KMAX + 1); g = np.stack(np.meshgrid(ns, ns, ns, indexing="ij"), -1).reshape(-1, 3)
            g = jnp.array(g[(g ** 2).sum(1) > 0], dtype=float)
            qa = jnp.tile(qj, nm)
            def ewald(s, mode):
                P = (Xj * s if mode == "at" else Xj + (s - 1.0) * Xj.mean(1, keepdims=True)).reshape(-1, 3); Ls = L * s; N = P.shape[0]
                d = P[:, None, :] - P[None, :, :]; d = d - Ls * jnp.round(d / Ls); r = jnp.sqrt((d ** 2).sum(-1) + jnp.eye(N) * 1e9)
                Er = 0.5 * (qa[:, None] * qa[None, :] * erfc(ALPHA * r) / r).sum() * KC
                k = 2 * jnp.pi * g / Ls; k2 = (k ** 2).sum(1); S = (qa[:, None] * jnp.exp(1j * (P @ k.T))).sum(0)
                Ek = (2 * jnp.pi / Ls ** 3 * KC) * (jnp.exp(-k2 / (4 * ALPHA ** 2)) / k2 * jnp.abs(S) ** 2).sum()
                Es = ALPHA / jnp.sqrt(jnp.pi) * (qa ** 2).sum() * KC
                Xm = P.reshape(nm, na, 3); di = Xm[:, :, None, :] - Xm[:, None, :, :]; ri = jnp.sqrt((di ** 2).sum(-1) + jnp.eye(na))
                Ei = 0.5 * (qq[None] / ri * (1 - jnp.eye(na))[None]).sum() * KC
                return Er + Ek - Es - Ei, Er, Ek
            for mode in ("at", "mol"):
                (E, Er, Ek), (Ed, Erd, Ekd) = jax.jvp(lambda s: ewald(s, mode), (1.0,), (1.0,))
                rec[f"L2.coul_ewald.{mode}.E"] = float(E); rec[f"L2.coul_ewald.{mode}.dEds"] = float(Ed)
                rec[f"L2.coul_ewald.{mode}.dEds_wR"] = 0.0; rec[f"L2.coul_ewald.{mode}.dEds_pair"] = float(Ed)
        # derived: tail = Ewald - taper ; (1-w_taper) x bare binned; periodic remainder = Ewald - bare MIC over all pairs
        for mode in ("at", "mol"):
            for key in ("E", "dEds"):
                rec[f"L2.tail_ewald_minus_taper.{mode}.{key}"] = rec.get(f"L2.coul_ewald.{mode}.{key}", np.nan) - rec[f"L2.coul_taper.{mode}.{key}"]
                rec[f"L2.tail_remainder.{mode}.{key}"] = rec.get(f"L2.coul_ewald.{mode}.{key}", np.nan) - rec[f"L2.coul_bare_allpairs.{mode}.{key}"]
                rec[f"L2.tail_truncated_part.{mode}.{key}"] = rec[f"L2.coul_bare_allpairs.{mode}.{key}"] - rec[f"L2.coul_taper.{mode}.{key}"]   # = sum (1-w) bare
            rec[f"L2.tail_ewald_minus_taper.{mode}.dEds_wR"] = -rec[f"L2.coul_taper.{mode}.dEds_wR"]
            rec[f"L2.tail_ewald_minus_taper.{mode}.dEds_pair"] = rec.get(f"L2.coul_ewald.{mode}.dEds", np.nan) - rec[f"L2.coul_taper.{mode}.dEds_pair"]
            for part in ("total", "w", "pair"):    # bins of (1-w) x bare Coulomb (truncated part) by R; the periodic remainder is one scalar
                bins[f"tail_truncated_part.{mode}.R.{part}"] = bins[f"coul_bare_allpairs.{mode}.R.{part}"] - bins[f"coul_taper.{mode}.R.{part}"]
            bins[f"tail_truncated_part.{mode}.R.E"] = bins[f"coul_bare_allpairs.{mode}.R.E"] - bins[f"coul_taper.{mode}.R.E"]
        rec["t_layer2_s"] = time.time() - t0
        json.dump(rec, open(Path(OUTDIR) / f"L2_{mol}_frame{f:03d}.json", "w"), indent=1)
        np.savez_compressed(Path(OUTDIR) / f"bins_{mol}_frame{f:03d}.npz", R_edges=R_EDGES, r_edges=r_EDGES, **bins)
        np.savez_compressed(Path(OUTDIR) / f"pairs_{mol}_frame{f:03d}.npz", i=iu_n.astype(np.int16), j=ju_n.astype(np.int16), **pp)
        jax.clear_caches()     # per-frame array shapes differ: keep the number of live XLA executables (memory maps) bounded
        print(f"[L2 {mol} {f}] t={rec['t_layer2_s']:.0f}s coul_prod at/mol dEds = {rec['L2.coul_prod.at.dEds']:.3f}/{rec['L2.coul_prod.mol.dEds']:.3f}", flush=True)
        res.append((rec, bins))
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mol", choices=["aco", "dcm"]); ap.add_argument("--frames", default=None)
    ap.add_argument("--out", default=os.environ.get("VIRIAL_OUT", "virial_out")); ap.add_argument("--no-ewald", action="store_true")
    ap.add_argument("--no-forces", action="store_true"); ap.add_argument("--layers", default="12")
    a = ap.parse_args()
    nfr = int(np.load(TRAJ_STORE / f"{a.mol}_npt_36A.npz")["box"].shape[0])
    frames = [int(x) for x in a.frames.split(",")] if a.frames else frame_list(a.mol, nfr)
    global OUTDIR; OUTDIR = a.out; Path(a.out).mkdir(parents=True, exist_ok=True)
    if "1" in a.layers: layer1(a.mol, frames, not a.no_forces)
    if "2" in a.layers: layer2(a.mol, frames, not a.no_ewald)


if __name__ == "__main__":
    main()
