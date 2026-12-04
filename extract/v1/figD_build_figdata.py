"""Provenance only (NOT run by reproduce_all.py): inputs of the model-accuracy supplement figures D1-D3 of the FINAL RI-MP2 models
(DCM prod_final_dcm_f32l1t2_s2, acetone prod_final_aco_f32l1t2_s0; best-validation checkpoints) -> data/figdata/v1_figD/.
Run on CPU with  JAX_PLATFORMS=cpu MLMM_ROOT=/mmhome/boittier/home/metatomic-runs ~/karml-release-wt/feat_holescan/.venv/bin/python extract/v1/figD_build_figdata.py
  D1 eint_parity.csv        E_int(ML) vs E_int(RI-MP2) of the 1,000 liquid-test dimers per molecule (stored eval_best_liquid.npz, float64)
  D2 force_hist2d.csv       2-D histogram counts of F_ML vs F_RI-MP2 (kcal/mol/A) of the liquid-test monomers (kind 0) and dimers (kind 1),
                            stored predictions F_pred of eval_best_liquid.npz vs F in label/data/{mol}_test.npz (x 23.060548); + stats
  D3 scan_maps_{mol}.csv    rigid dimer scans (label/data/{mol}_scan.npz, axes y and z, 936 geometries each, R 3-8 A, 10 deg steps): RI-MP2, ML pair,
                            CGenFF, switched hybrid E_int (kcal/mol) as in analysis/.../v1_figs/scan_ml_hybrid_v1.py; scan_stats.json
"""
import csv, json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(os.environ["MLMM_ROOT"]); REPO = Path(__file__).resolve().parents[2]
D = REPO / "data/figdata/v1_figD"; D.mkdir(parents=True, exist_ok=True)
EV = 23.060548
RUN = ROOT / "training/acodcm_mp2_scaling/runs"
TAG = {"dcm": "prod_final_dcm_f32l1t2_s2_lr5e-4_600k", "aco": "prod_final_aco_f32l1t2_s0_lr5e-4_600k"}
LAB = ROOT / "analysis/mp2_dataset_2026-12-02/label/data"
stats = {}

# ---- D1, D2 -------------------------------------------------------------------------------------------------------
rows1, rows2 = [], []
for mol in ("dcm", "aco"):
    t = np.load(LAB / f"{mol}_test.npz", allow_pickle=True); p = np.load(RUN / TAG[mol] / "eval_best_liquid.npz", allow_pickle=True)
    d = p["dimer_rows"]
    for r, a, b, dm in zip(p["r_com"], p["E_int_ref"], p["E_int_pred"], p["dmin"]):
        rows1.append([mol, f"{r:.4f}", f"{a:.5f}", f"{b:.5f}", f"{dm:.4f}"])
    stats[mol] = {"E_int_MAE": float(np.abs(p["E_int_ref"] - p["E_int_pred"]).mean()),
                  "E_int_RMSE": float(np.sqrt(((p["E_int_ref"] - p["E_int_pred"]) ** 2).mean())), "n_dimers": int(len(d))}
    N = t["N"]; kind = t["kind"]; stats[mol]["forces"] = {}
    for k, name in ((0, "monomers"), (1, "dimers")):
        idx = np.where(kind == k)[0]
        msk = np.arange(t["F"].shape[1])[None] < N[idx][:, None]
        fr = (t["F"][idx] * EV)[msk].ravel(); fp = p["F_pred"][idx][msk].ravel()
        lim = float(np.ceil(np.percentile(np.abs(np.r_[fr, fp]), 99.95)))
        edges = np.linspace(-lim, lim, 121)
        H, _, _ = np.histogram2d(fr, fp, bins=[edges, edges])
        dd = fp - fr
        stats[mol]["forces"][name] = {"n": int(len(fr)), "MAE": float(np.abs(dd).mean()), "RMSE": float(np.sqrt((dd ** 2).mean())),
                                      "lim": lim, "n_outside_range": int(((np.abs(fr) > lim) | (np.abs(fp) > lim)).sum())}
        for i in range(120):
            rows2.append([mol, name, f"{lim:g}", i] + [int(x) for x in H[i]])
with open(D / "eint_parity.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["mol", "r_com_A", "E_ref", "E_ml", "dmin_A"]); w.writerows(rows1)
with open(D / "force_hist2d.csv", "w", newline="") as f:
    f.write("# counts[i_ref, j_ml] on 120 equal bins in [-lim, lim] kcal/mol/A (rows i = reference force, columns j = ML force)\n")
    w = csv.writer(f); w.writerow(["mol", "set", "lim", "i_ref"] + [f"j{j}" for j in range(120)]); w.writerows(rows2)

# ---- D3 -----------------------------------------------------------------------------------------------------------
from karml.generate.sample.model_energy import load_physnet_energy, call_batched
sys.path.insert(0, str(ROOT / "analysis/virial_B2/scripts")); import potentials as P
import jax, jax.numpy as jnp
S = lambda x: x ** 3 * (10 - 15 * x + 6 * x ** 2)
for mol in ("dcm", "aco"):
    CK = RUN / TAG[mol] / f"{TAG[mol]}_best.json"; WMM = {"dcm": 5.0, "aco": 4.5}[mol]
    z = np.load(LAB / f"{mol}_scan.npz", allow_pickle=True)
    out = []; st = {}
    for ax in ("y", "z"):
        sel = (z["axis"] == ax) & (z["kind"] == 1)
        X = z["R"][sel].astype(np.float64); n2 = int(z["N"][sel][0]); X = X[:, :n2]; apm = n2 // 2
        Zd = z["Z"][sel][0][:n2]; Zm = Zd[:apm]
        Rg = z["R_com_grid"][sel]; Emp2 = z["E_int"][sel] * EV; ang = z["angle_deg"][sel]
        m2 = load_physnet_energy(CK, Zd); m1 = load_physnet_energy(CK, Zm)
        E2, _ = call_batched(m2, X); EA, _ = call_batched(m1, X[:, :apm]); EB, _ = call_batched(m1, X[:, apm:])
        Eml = (E2 - EA - EB) * EV
        types, q, m_psf = P.psf_atoms(mol); eps, rmin2 = P.lj_params(types)
        zp = list(P.z_of_mass(m_psf)); perm = np.arange(apm)
        if zp != list(Zm):   # acetone: scan order C,C,C,O,H..; PSF order O,C(=O),C,C,H..: reorder atoms (H charges/LJ identical, carbonyl C found by geometry)
            assert mol == "aco" and sorted(zp) == sorted(Zm)
            x0 = X[0, :apm]; io = int(np.where(Zm == 8)[0][0]); ic = [i for i in range(apm) if Zm[i] == 6]
            cc = min(ic, key=lambda i: np.linalg.norm(x0[i] - x0[io]))
            perm = np.array([io, cc] + [i for i in ic if i != cc] + [i for i in range(apm) if Zm[i] == 1]); assert [int(Zm[i]) for i in perm] == zp
        pp = np.r_[perm, perm + apm]
        Emm = np.asarray(jax.jit(jax.vmap(P.cgenff_energy_fn(q, eps, rmin2, apm)))(jnp.asarray(X[:, pp]))) * EV
        rc = np.linalg.norm(X[:, :apm].mean(1) - X[:, apm:].mean(1), axis=1)
        ton = np.clip((rc - 4.5) / 1.5, 0, 1); toff = np.clip((rc - 6.0) / WMM, 0, 1)
        Ehy = (1 - S(ton)) * Eml + S(ton) * (1 - S(toff ** 3)) * Emm
        dmin = np.array([np.min(np.linalg.norm(x[:apm, None] - x[None, apm:], axis=-1)) for x in X])
        for i in range(len(X)):
            out.append([ax, f"{Rg[i]:.2f}", f"{ang[i]:.0f}", f"{rc[i]:.4f}", f"{dmin[i]:.4f}", f"{Emp2[i]:.5f}", f"{Eml[i]:.5f}", f"{Emm[i]:.5f}", f"{Ehy[i]:.5f}"])
        lo = Emp2 < 5; Ru = np.unique(Rg)
        st[ax] = {"n": int(len(X)), "n_Elt5": int(lo.sum()), "MAE_ml_Elt5": float(np.abs(Eml - Emp2)[lo].mean()),
                  "MAE_hy_Elt5": float(np.abs(Ehy - Emp2)[lo].mean()), "max_ml_Elt5": float(np.abs(Eml - Emp2)[lo].max()),
                  "min_mp2": float(Emp2.min()), "min_ml": float(Eml.min()), "min_mm": float(Emm.min()), "min_hy": float(Ehy.min()),
                  "R_min_mp2": float(Rg[np.argmin(Emp2)]), "R_min_ml": float(Rg[np.argmin(Eml)])}
        st[ax]["_arrays"] = (Emp2, Eml, Ehy, Emm, dmin)
    # both axes pooled (text quantity: 1,872 geometries)
    A = [np.r_[st["y"]["_arrays"][i], st["z"]["_arrays"][i]] for i in range(5)]
    lo = A[0] < 5
    st["both"] = {"n": len(A[0]), "MAE_ml_Elt5": float(np.abs(A[1] - A[0])[lo].mean()), "MAE_hy_Elt5": float(np.abs(A[2] - A[0])[lo].mean()),
                  "min_mp2": float(A[0].min()), "min_ml": float(A[1].min()), "min_mm": float(A[3].min()), "min_hy": float(A[2].min())}
    for ax in ("y", "z"): st[ax].pop("_arrays")
    stats[mol]["scan"] = st
    with open(D / f"scan_maps_{mol}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["axis", "R_A", "theta_deg", "rcom_A", "dmin_A", "E_mp2", "E_ml", "E_cgenff", "E_hybrid"]); w.writerows(out)
json.dump(stats, open(D / "stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
