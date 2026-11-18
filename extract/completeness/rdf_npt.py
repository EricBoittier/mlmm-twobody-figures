#!/usr/bin/env python3
"""NpT site-site g(r) of the JAX-MD ML/MM replicas (Fig. 1b / 3b candidates: the manuscript RDFs are NVT/CHARMM long runs; these add NpT-equilibrium curves from the replica ensemble).
Reads ../data/pm1/{n1_dcm439_r*,jax_aco379_r*}/seg*/pbc_npt_jaxmd_npt.h5 (rc=0 segments only), window t >= TMIN (100 ps), every 10th record (1 ps); L from the recorded density (cubic box).
Pairs (intermolecular only, as figure_uq_audit/scripts/block_rdf.py): DCM C-C, Cl-Cl, H-Cl (H sites around Cl), COM; ACO C(O)-C(O), O-O, O-H(methyl), COM.  0.1 A bins to 16 A (same grid as rdf_blocks_{ml,cg}.npz).
Statistics: 5 contiguous time blocks per replica; mean over all replica blocks; se = std(blocks)/sqrt(n_blocks).
Output (reproducer layout): results/repro_data/analysis/figure_uq_audit/data/rdf_blocks_jaxnpt.npz with keys jx_<MOL>_r, jx_<MOL>_<pair>_{g,se,blocks}.   Run: python3 rdf_npt.py [TMIN]"""
import os, sys, glob
import numpy as np, h5py
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); DATA = os.path.join(ROOT, "data", "pm1")
OUT = os.path.join(ROOT, "results", "repro_data", "analysis", "figure_uq_audit", "data"); os.makedirs(OUT, exist_ok=True)
NA = 6.02214076e23; MW = {"dcm": 84.93, "aco": 58.08}; NMOL = {"dcm": 439, "aco": 379}; APM = {"dcm": 5, "aco": 10}
TMIN = float(sys.argv[1]) if len(sys.argv) > 1 else 100.0
EDGES = np.linspace(0.0, 16.0, 161); RC = 0.5 * (EDGES[1:] + EDGES[:-1]); SH = 4 / 3 * np.pi * (EDGES[1:] ** 3 - EDGES[:-1] ** 3)
MASS = {1: 1.008, 6: 12.011, 8: 15.999, 17: 35.45}

def frames(rdir):
    """yield (t, rho, positions) every 10th record of rc=0 segments, clock stitched like analyse_pm1.read_jax_replica"""
    off = 0.0; first = True
    for s in sorted(glob.glob(os.path.join(rdir, "seg*"))):
        h, info = os.path.join(s, "pbc_npt_jaxmd_npt.h5"), os.path.join(s, "info.txt")
        if not os.path.exists(h) or not (os.path.exists(info) and "rc=0" in open(info).read()): continue
        with h5py.File(h, "r") as f:
            t = f["time_ps"][:]; rho = f["density_g_cm3"][:]; Z = np.asarray(f.attrs["atomic_numbers"])
            tt = t + off if (not first and t[0] <= off) else t; off = float(tt[-1]); first = False
            for i in range(9, len(t), 10): yield float(tt[i]), float(rho[i]), f["positions"][i].astype(float), Z

def groups(mol, Z):
    apm = APM[mol]; n = len(Z) // apm; Zm = Z[:apm]
    if mol == "dcm": return {"C-C": (np.where(Z == 6)[0], np.where(Z == 6)[0]), "Cl-Cl": (np.where(Z == 17)[0],) * 2, "H-Cl": (np.where(Z == 17)[0], np.where(Z == 1)[0])}
    oi = np.where(Zm == 8)[0][0]; ci = [i for i in np.where(Zm == 6)[0]]
    # carbonyl carbon: the carbon of the first molecule closest in index to the O (bonded) -> decided on the first frame geometry in rdf(); placeholder here
    return None

def gcount(xa, xb, L, mol_a, mol_b, same):
    d = xa[:, None] - xb[None]; d -= L * np.round(d / L); r = np.sqrt((d ** 2).sum(-1)); m = mol_a[:, None] != mol_b[None]
    return np.histogram(r[m], EDGES)[0]

def rdf_rep(mol, rdir):
    apm = APM[mol]; blocks_frames = []
    for t, rho, x, Z in frames(rdir):
        if t >= TMIN: blocks_frames.append((rho, x, Z))
    if len(blocks_frames) < 10: return None
    Z = blocks_frames[0][2]; n = len(Z) // apm
    if mol == "dcm": G = {"C-C": (np.where(Z == 6)[0],) * 2, "Cl-Cl": (np.where(Z == 17)[0],) * 2, "H-Cl": (np.where(Z == 17)[0], np.where(Z == 1)[0])}
    else:
        x0 = blocks_frames[0][1][:apm]; o = np.where(Z[:apm] == 8)[0][0]; cs = np.where(Z[:apm] == 6)[0]
        cc = cs[np.argmin(np.linalg.norm(x0[cs] - x0[o], axis=1))]          # carbonyl carbon = carbon closest to O
        ci = np.arange(n) * apm + cc; oi_ = np.arange(n) * apm + o; hi = np.where(Z == 1)[0]
        G = {"C(O)-C(O)": (ci, ci), "O-O": (oi_, oi_), "O-H(methyl)": (oi_, hi)}
    mass = np.array([MASS[z] for z in Z[:apm]]); com = {}
    nb = 5; chunks = np.array_split(np.arange(len(blocks_frames)), nb); out = {k: [] for k in list(G) + ["com"]}
    for ch in chunks:
        acc = {k: np.zeros(len(RC)) for k in out}; dens = {k: 0.0 for k in out}
        for j in ch:
            rho, x, _ = blocks_frames[j]; L = (n * MW[mol] / NA / (rho * 1e-24)) ** (1 / 3); V = L ** 3
            for k, (ia, ib) in G.items():
                acc[k] += gcount(x[ia], x[ib], L, ia // apm, ib // apm, ia is ib); dens[k] += len(ia) * (len(ib) - len(ib) / n) / V
            xm = x.reshape(n, apm, 3); d0 = xm - xm[:, :1]; d0 -= L * np.round(d0 / L); c = xm[:, 0] + (d0 * mass[None, :, None]).sum(1) / mass.sum()
            acc["com"] += gcount(c, c, L, np.arange(n), np.arange(n), True); dens["com"] += n * (n - 1) / V
        for k in out: out[k].append(acc[k] / np.maximum(dens[k], 1e-30) / SH)   # sum over frames of counts / (sum_frames N_A rho_B_eff) / shell
    return {k: np.array(v) for k, v in out.items()}, len(blocks_frames)

res = {}
for mol, pat in (("dcm", "n1_dcm439_r*"), ("aco", "jax_aco379_r*")):
    allb = {}; nf = []
    for d in sorted(glob.glob(os.path.join(DATA, pat))):
        r = rdf_rep(mol, d)
        if r is None: print("skip (too few rc=0 frames at t>=%g)" % TMIN, d); continue
        for k, v in r[0].items(): allb.setdefault(k, []).append(v)
        nf.append(r[1]); print(mol, os.path.basename(d), r[1], "frames")
    if not allb: continue
    M = mol.upper(); res[f"jx_{M}_r"] = RC
    for k, v in allb.items():
        b = np.concatenate(v); nm = "com" if k == "com" else k
        res[f"jx_{M}_{nm}_blocks"] = b; res[f"jx_{M}_{nm}_g"] = b.mean(0); res[f"jx_{M}_{nm}_se"] = b.std(0, ddof=1) / np.sqrt(len(b))
        gg = np.convolve(res[f"jx_{M}_{nm}_g"], np.ones(3) / 3, "same"); w = (RC > 2.5) & (RC < 7.0); kx = np.argmax(np.where(w, gg, -1)); print("  %s %-12s first max (2.5-7 A window) %.2f A  g=%.2f  (n_blocks %d)" % (M, nm, RC[kx], gg[kx], len(b)))
if res: np.savez(os.path.join(OUT, "rdf_blocks_jaxnpt.npz"), **res); print("wrote", os.path.join(OUT, "rdf_blocks_jaxnpt.npz"))
