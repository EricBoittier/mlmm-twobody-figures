# PROVENANCE COPY (not run by reproduce_all.py; needs karml, JAX and the model checkpoints): the cluster-side script that computed
# model energies for the v1 figures, kept as run on 3 Dec 2026 in <MLMM_ROOT>/analysis/mp2_dataset_2026-12-02/v1_figs/.
# Only the machine-specific root was replaced by the MLMM_ROOT environment variable; outputs go to v1_figs/data/ there.
"""Model energies for the hole figure (Fig. 3 v1): acetone symmetric H-C-H bend on the held-out RI-MP2 r3 bend-collapse
geometries (label/r3/data/aco_r3al.npz, coord HCHsym:8-1-9 and 7-1-8), earlier (July-only prod) vs final checkpoints;
harmonic ZPE of the final DCM s2 model (for the DMC panel). Run with the karml feat/holescan environment."""
import json, os
from pathlib import Path
import numpy as np
from karml.generate.sample.model_energy import load_physnet_energy, call_batched
import jax, jax.numpy as jnp
H = Path(os.environ["MLMM_ROOT"]); TR = H / "training/acodcm_mp2_scaling/runs"
OUT = H / "analysis/mp2_dataset_2026-12-02/v1_figs/data"; KC = 23.060548
z = np.load(H / "analysis/mp2_dataset_2026-12-02/label/r3/data/aco_r3al.npz", allow_pickle=True)
co = z["coord"].astype(str)
cks = {c.parent.name: c for c in sorted(TR.glob("prod_aco_f32*_nall_*/*_best.json")) + sorted(TR.glob("prod_final_aco_*/*_best.json"))}
res = {}
for coord in ("HCHsym:8-1-9", "HCHsym:7-1-8"):
    k = np.where(co == coord)[0]; th = z["theta_scan"][k]; o = np.argsort(th); k = k[o]; th = th[o]
    n = int(z["N"][k[0]]); Z = z["Z"][k[0]][:n]; R = z["R"][k][:, :n]
    ref = int(np.argmin(np.abs(th - 106.0)))     # zero at the scan point nearest the equilibrium angle
    Emp2 = z["E"][k] * KC; res[coord] = dict(theta=th.tolist(), mp2=(Emp2 - Emp2[ref]).tolist(), ref_theta=float(th[ref]), models={})
    for name, c in cks.items():
        m = load_physnet_energy(c, Z); E, _ = call_batched(m, R); E = E * KC
        res[coord]["models"][name] = (E - E[ref]).tolist()
        print(coord, name, "min", round(float((E - E[ref]).min()), 2), "at", th[np.argmin(E)], flush=True)
json.dump(res, open(OUT / "aco_bend_r3_models.json", "w"))
# harmonic ZPE of the final DCM s2 model at its minimum (from the RI-MP2 monomer), cm-1
ck = TR / "prod_final_dcm_f32l1t2_s2_lr5e-4_600k/prod_final_dcm_f32l1t2_s2_lr5e-4_600k_best.json"
zs = np.load(H / "analysis/mp2_dataset_2026-12-02/label/data/dcm_scan.npz", allow_pickle=True)
i0 = int(np.where(zs["kind"] == 0)[0][0]); Z = zs["Z"][i0][:5]; x0 = zs["R"][i0][:5].astype(np.float64)
m = load_physnet_energy(ck, Z)
from scipy.optimize import minimize
f = lambda v: m(v.reshape(5, 3)); fun = lambda v: (float(f(v)[0]), -np.asarray(f(v)[1]).ravel())
r = minimize(fun, x0.ravel(), jac=True, method="BFGS", options=dict(gtol=1e-7))
x = r.x.reshape(5, 3)
Hm = np.zeros((15, 15)); h = 1e-4
for a in range(15):
    xp = x.ravel().copy(); xp[a] += h; xm = x.ravel().copy(); xm[a] -= h
    Hm[a] = -(np.asarray(f(xp)[1]).ravel() - np.asarray(f(xm)[1]).ravel()) / (2 * h)
Hm = 0.5 * (Hm + Hm.T)
mass = np.repeat([{1: 1.00782503, 6: 12.0, 17: 34.96885268}[int(q)] for q in Z], 3)
w2 = np.linalg.eigvalsh(Hm / np.sqrt(np.outer(mass, mass)))   # eV / (A^2 amu)
conv = np.sqrt(1.602176634e-19 / 1e-20 / 1.66053906660e-27) / (2 * np.pi * 2.99792458e10)   # -> cm-1
nu = np.sign(w2) * np.sqrt(np.abs(w2)) * conv; nu = np.sort(nu)[6:]
zpe = 0.5 * nu.sum()
print("DCM final s2 harmonic freqs", np.round(nu, 0), "ZPE", round(zpe, 1))
mm = np.repeat([{1: 1.008, 6: 12.011, 17: 35.453}[int(q)] for q in Z], 3)
w2b = np.linalg.eigvalsh(Hm / np.sqrt(np.outer(mm, mm))); nub = np.sort(np.sign(w2b) * np.sqrt(np.abs(w2b)) * conv)[6:]
json.dump(dict(freqs_cm=nu.tolist(), zpe_harm_cm=float(zpe), zpe_harm_avgmass_cm=float(0.5 * nub.sum()), ckpt=str(ck), E_min_eV=float(r.fun)), open(OUT / "dcm_final_s2_harmonic.json", "w"), indent=1)
print("avg-mass ZPE", round(0.5 * nub.sum(), 1))
