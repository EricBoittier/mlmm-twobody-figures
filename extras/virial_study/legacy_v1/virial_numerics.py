"""Atomic vs molecular (centroid) strain pressure for ML/MM Hamiltonian terms on stored ACO/DCM NpT frames.
usage: virial_numerics.py <aco|dcm> [nframes] [frame ...]   (CPU, x64)
E(X,s,mode): mode 'at'  -> every atom coordinate and the box scaled by s (X -> s X, L -> s L)
             mode 'mol' -> molecule centroids (unweighted mean of atom positions, as production monomer_coms) and box scaled,
                           internal geometry rigid (X -> X + (s-1) c_mol)
P = -(dE/ds)/(3V) * ATM, V = L^3 of the frame.  dE/ds by forward-mode AD (jvp) and checked by central FD in s (h=1e-5).
"""
import os, sys, json, time
os.environ["JAX_PLATFORMS"] = "cpu"; os.environ["JAX_ENABLE_X64"] = "1"
import numpy as np, jax, jax.numpy as jnp
from jax.scipy.special import erfc
K = 332.0637; ATM = 68568.4
ALPHA, KMAX = 0.25, 11            # same Ewald parameters as trunc_v2 / check_tail_vs_ref
ON, WIDTH, MLW, RMIN = 6.0, 4.5, 1.5, 4.05   # production: mm_switch_on, mm_switch_width, ml_switch_width, mm_r_min
PRM = os.path.join(os.environ.get("MMML_PERF", "."), "mmml/data/charmm/par_all36_cgenff.prm")  # cluster-only: needs a mmml checkout

def sharp(r, x0, x1, gamma):      # == calculator_utils._sharpstep
    s = jnp.clip((r - x0) / (x1 - x0), 0, 1) ** gamma
    return s * s * s * (10 + s * (-15 + 6 * s))
def w_taper(R):                    # trunc_study scheme 'taper 6.0 10.5': ML region exact -> w=1 inside rh
    return jnp.where(R < ON, 1.0, 1.0 - sharp(R, ON, ON + WIDTH, 3.0)) * (R < ON + WIDTH)
def w_prod(R):                     # mm_switch_scale (complementary hand-off) * (R >= mm_r_min)
    h = sharp(R, ON - MLW, ON, 1.0); t = 1.0 - sharp(R, ON, ON + WIDTH, 3.0)
    return h * t * (R >= RMIN)

def read_lj(types):
    d = {}; sec = False
    for ln in open(PRM):
        if ln.startswith("NONBONDED"): sec = True; continue
        if sec and ln.startswith(("HBOND", "END", "NBFIX")): break
        if sec and ln.strip() and not ln.startswith(("!", "*", "cutnb", " ")):
            p = ln.split("!")[0].split()
            if len(p) >= 4 and p[0] in types and p[0] not in d: d[p[0]] = (abs(float(p[2])), float(p[3]))  # eps, rmin/2
    assert set(d) == set(types), (set(types) - set(d))
    return d

def load(mol, f):
    d = np.load(os.path.join(os.environ.get("TRAJ_STORE", "."), f"{mol}_npt_36A.npz"))
    resid = d["resid"]; nm = len(np.unique(resid)); na = len(resid) // nm
    names = d["names"][:na]; c0 = list(names).index("C1" if mol == "aco" else "C")   # central heavy atom
    L = float(d["box"][f][0]); X = d["pos"][f].astype(float).reshape(nm, na, 3)
    X = X - L * np.round((X - X[:, c0:c0 + 1, :]) / L)       # unwrap molecules by MIC about the central atom
    types = d["types"][:na]
    return X, d["charges"][:na].astype(float), types, L, nm, na

def make(q, types, nm, na, L0, iu, ju):
    q = jnp.asarray(q); lj = read_lj(set(types))
    eps = jnp.array([lj[t][0] for t in types]); rh = jnp.array([lj[t][1] for t in types])
    iu = jnp.asarray(iu); ju = jnp.asarray(ju)
    def scaled(X, s, mode):
        if mode == "at": return X * s
        return X + (s - 1.0) * X.mean(1, keepdims=True)
    def pair_geom(X, s, mode):
        P = scaled(X, s, mode); L = L0 * s; com = P.mean(1)
        d = com[iu] - com[ju]; sh = L * jnp.round(d / L)
        R = jnp.linalg.norm(d - sh, axis=-1)
        rr = jnp.linalg.norm(P[iu][:, :, None, :] - (P[ju] + sh[:, None, :])[:, None, :, :], axis=-1)
        return R, rr
    def coul(X, s, mode, wf):
        R, rr = pair_geom(X, s, mode)
        return (wf(R) * (q[None, :, None] * q[None, None, :] / rr).sum((1, 2)) * K).sum()
    def ljf(X, s, mode):
        R, rr = pair_geom(X, s, mode)
        rm = rh[None, :, None] + rh[None, None, :]; ep = jnp.sqrt(eps[None, :, None] * eps[None, None, :])
        x6 = (rm / rr) ** 6
        return (w_prod(R) * (ep * (x6 * x6 - 2 * x6)).sum((1, 2))).sum()
    def ewald(X, s, mode):    # cross-monomer Ewald = full periodic Ewald - bare intramolecular Coulomb (as trunc_v2 / ewald_tail)
        P = scaled(X, s, mode).reshape(-1, 3); L = L0 * s; N = P.shape[0]; qa = jnp.tile(q, nm)
        d = P[:, None, :] - P[None, :, :]; d = d - L * jnp.round(d / L); r = jnp.sqrt((d ** 2).sum(-1) + jnp.eye(N) * 1e9)
        Er = 0.5 * (qa[:, None] * qa[None, :] * erfc(ALPHA * r) / r).sum() * K
        ns = np.arange(-KMAX, KMAX + 1); g = np.stack(np.meshgrid(ns, ns, ns, indexing='ij'), -1).reshape(-1, 3)
        g = jnp.array(g[(g ** 2).sum(1) > 0], dtype=float)
        k = 2 * jnp.pi * g / L; k2 = (k ** 2).sum(1); ph = P @ k.T
        S = (qa[:, None] * jnp.exp(1j * ph)).sum(0)
        Ek = (2 * jnp.pi / L ** 3 * K) * (jnp.exp(-k2 / (4 * ALPHA ** 2)) / k2 * jnp.abs(S) ** 2).sum()
        Es = ALPHA / jnp.sqrt(jnp.pi) * (qa ** 2).sum() * K
        Xm = P.reshape(nm, na, 3); di = Xm[:, :, None, :] - Xm[:, None, :, :]; ri = jnp.sqrt((di ** 2).sum(-1) + jnp.eye(na))
        Eintra = 0.5 * (q[None, :, None] * q[None, None, :] / ri * (1 - jnp.eye(na))[None]).sum() * K
        return Er + Ek - Es - Eintra
    # tail (Ewald - taper) is formed from the two stored terms (linearity), not re-evaluated
    terms = {
        "coul_ewald": ewald,
        "coul_taper": lambda X, s, m: coul(X, s, m, w_taper),
        "coul_prodweight": lambda X, s, m: coul(X, s, m, w_prod),
        "lj_prodweight": ljf,
    }
    return terms

def pair_index(X, L, rmax):
    c = X.mean(1); i, j = np.triu_indices(len(c), 1); d = c[i] - c[j]; d -= L * np.round(d / L)
    k = np.linalg.norm(d, axis=1) < rmax; return i[k], j[k]

def main():
    mol = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    nfr = np.load(os.path.join(os.environ.get("TRAJ_STORE", "."), f"{mol}_npt_36A.npz"))["box"].shape[0]
    frames = [int(x) for x in sys.argv[3:]] or (list(range(4, 81, 4)) if mol == "aco" else [int(x) for x in np.linspace(20, nfr - 1, n)])
    out = []
    for f in frames:
        t0 = time.time()
        X, q, types, L, nm, na = load(mol, f); V = L ** 3
        iu, ju = pair_index(X, L, ON + WIDTH + 0.5)
        terms = make(q, types, nm, na, L, iu, ju); Xj = jnp.array(X)
        rec = dict(mol=mol, frame=f, L=L, V=V, n_pairs=int(len(iu)))
        for name, fn in terms.items():
            for mode in ("at", "mol"):
                F = lambda s, fn=fn, mode=mode: fn(Xj, s, mode)
                E, dE = jax.jvp(F, (1.0,), (1.0,))
                h = 1e-5; fd = (F(1.0 + h) - F(1.0 - h)) / (2 * h)
                rec[f"{name}.{mode}.E"] = float(E); rec[f"{name}.{mode}.dEds"] = float(dE); rec[f"{name}.{mode}.dEds_fd"] = float(fd)
                rec[f"{name}.{mode}.P_atm"] = float(-dE / (3 * V) * ATM); rec[f"{name}.{mode}.P_fd_atm"] = float(-fd / (3 * V) * ATM)
        rec["time_s"] = time.time() - t0
        print(json.dumps({k: v for k, v in rec.items() if k.endswith("P_atm") or k in ("frame", "time_s")}), flush=True)
        out.append(rec)
        json.dump(out, open(f"frames_{mol}_{os.environ.get('CHUNK','all')}.json", "w"), indent=1)
if __name__ == "__main__": main()
