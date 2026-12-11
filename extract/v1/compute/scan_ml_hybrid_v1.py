# PROVENANCE COPY (not run by reproduce_all.py; needs karml, JAX and the model checkpoints): the cluster-side script that computed
# model energies for the v1 figures, kept as run on 3 Dec 2026 in <MLMM_ROOT>/analysis/mp2_dataset_2026-12-02/v1_figs/.
# Only the machine-specific root was replaced by the MLMM_ROOT environment variable; outputs go to v1_figs/data/ there.
"""ML pair term and switched hybrid for the DCM rigid dimer scan (axis y) on the SAME geometries as the RI-MP2 scan
(label/data/dcm_scan.npz). E_int(ML) = E(dimer) - E(A) - E(B) with the final checkpoint (float64);
hybrid = s_ML E_ML + s_MM E_CGenFF with main-text Eq. eq:switch (r_on 4.5, w_ML 1.5, r_h 6.0, w_MM 5.0 DCM / 4.5 ACO),
switch coordinate = distance between the geometric centroids (as in the production calculator, potentials.py).
Run with the karml feat/holescan environment.  Writes data/scan_ml_hybrid_{mol}.npz."""
import os, sys, json
from pathlib import Path
import numpy as np
from karml.generate.sample.model_energy import load_physnet_energy, call_batched
sys.path.insert(0, os.path.join(os.environ["MLMM_ROOT"], "analysis/virial_B2/scripts"))
import potentials as P
EV = 23.060548
H = Path(os.environ["MLMM_ROOT"])
mol = sys.argv[1] if len(sys.argv) > 1 else "dcm"
CK = {"dcm": H / "training/acodcm_mp2_scaling/runs/prod_final_dcm_f32l1t2_s2_lr5e-4_600k/prod_final_dcm_f32l1t2_s2_lr5e-4_600k_best.json",
      "aco": H / "training/acodcm_mp2_scaling/runs/prod_final_aco_f32l1t2_s0_lr5e-4_600k/prod_final_aco_f32l1t2_s0_lr5e-4_600k_best.json"}[mol]
WMM = {"dcm": 5.0, "aco": 4.5}[mol]
z = np.load(H / f"analysis/mp2_dataset_2026-12-02/label/data/{mol}_scan.npz", allow_pickle=True)
sel = (z["axis"] == "y") & (z["kind"] == 1)
X = z["R"][sel].astype(np.float64); n2 = int(z["N"][sel][0]); X = X[:, :n2]; apm = n2 // 2
Zd = z["Z"][sel][0][:n2]; Zm = Zd[:apm]
Rg = z["R_com_grid"][sel]; Emp2 = z["E_int"][sel] * EV; ang = z["angle_deg"][sel]
m2 = load_physnet_energy(CK, Zd); m1 = load_physnet_energy(CK, Zm)
E2, _ = call_batched(m2, X); EA, _ = call_batched(m1, X[:, :apm]); EB, _ = call_batched(m1, X[:, apm:])
Eml = (E2 - EA - EB) * EV
# CGenFF (PSF charges, par_all36_cgenff LJ, no cutoff) on the same geometries; DCM PSF order C,H,H,Cl,Cl == scan order
types, q, m_psf = P.psf_atoms(mol)
if mol == "aco":  # PSF order O,CO,CH3,CH3,H6 -> scan order CO,CH3,CH3,O,H6 (carbonyl C = atom bonded to O at 1.22 A)
    perm = [1, 2, 3, 0, 4, 5, 6, 7, 8, 9]; types = [types[i] for i in perm]; q = np.asarray(q)[perm]; m_psf = np.asarray(m_psf)[perm]
eps, rmin2 = P.lj_params(types)
assert list(P.z_of_mass(m_psf)) == list(Zm), (P.z_of_mass(m_psf), Zm)
import jax, jax.numpy as jnp
fmm = jax.jit(jax.vmap(P.cgenff_energy_fn(q, eps, rmin2, apm)))
Emm = np.asarray(fmm(jnp.asarray(X))) * EV
S = lambda x: x ** 3 * (10 - 15 * x + 6 * x ** 2)
rc = np.linalg.norm(X[:, :apm].mean(1) - X[:, apm:].mean(1), axis=1)
ton = np.clip((rc - 4.5) / 1.5, 0, 1); toff = np.clip((rc - 6.0) / WMM, 0, 1)
sML = 1 - S(ton); sMM = S(ton) * (1 - S(toff ** 3))
Ehy = sML * Eml + sMM * Emm
Ru = np.unique(Rg)
mins = {k: np.array([v[Rg == r].min() for r in Ru]) for k, v in (("mp2", Emp2), ("ml", Eml), ("mm", Emm), ("hy", Ehy))}
out = {}
for k, v in mins.items():
    i = int(np.argmin(v)); out[k] = dict(E_min=float(v[i]), R_min=float(Ru[i]))
lo = Emp2 < 5
out["MAE_ml_Elt5"] = float(np.abs(Eml - Emp2)[lo].mean()); out["MAE_hy_Elt5"] = float(np.abs(Ehy - Emp2)[lo].mean())
out["checkpoint"] = str(CK); out["n_geom"] = int(sel.sum()); out["switch"] = f"Eq. eq:switch, r_on 4.5, w_ML 1.5, r_h 6.0, w_MM {WMM}, geometric centroids"
print(json.dumps(out, indent=1))
np.savez(H / "analysis/mp2_dataset_2026-12-02/v1_figs" / f"data/scan_ml_hybrid_{mol}.npz", R=Ru, **{f"Emin_{k}": v for k, v in mins.items()},
         Rg=Rg, ang=ang, E_mp2=Emp2, E_ml=Eml, E_mm=Emm, E_hy=Ehy, rc=rc)
json.dump(out, open(H / "analysis/mp2_dataset_2026-12-02/v1_figs" / f"data/scan_ml_hybrid_{mol}.json", "w"), indent=1)
