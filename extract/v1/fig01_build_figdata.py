"""Provenance only (NOT run by reproduce_all.py): cut the v1-only inputs of Fig. 1 v1 (fig01_pbc_validation_v1) into data/figdata/v1_fig01/.
Needs the original analysis tree: MLMM_ROOT = root holding analysis/ and training/ (3 Dec 2026).
All other panels of the figure read the v0 tables already in data/ (figdata/pbc_charges_ir, analysis/conservation_fp64_v2, ...).

  gate_nve_<run>.csv   <- training/acodcm_mp2_scaling/gates/<run>/T300/nve001/pbc_nve_jaxmd_nve.h5
                          (datasets time_ps, total_energy [eV]; attr n_atoms -> n_mol 308 (1540 atoms, DCM) or 266 (acetone)); all samples kept
  gate_nve_index.csv   <- the run list in the sorted-glob order used by the figure (group = DCM 32/1/2, DCM 32/2/2, acetone 32/1/2)
  scan_rimp2_min.csv   <- analysis/mp2_dataset_2026-12-02/label/data/{dcm,aco}_scan.npz: axis 'y' rows, E_int [eV] -> kcal/mol,
                          minimum over the rotation angle at each R_com grid point
  scan_ml_hybrid_{dcm,aco}.csv <- analysis/mp2_dataset_2026-12-02/v1_figs/data/scan_ml_hybrid_{dcm,aco}.npz (keys R, Emin_ml, Emin_mm, Emin_hy;
                          made by extract/v1/compute/scan_ml_hybrid_v1.py with the final DCM 32/1/2 s2 and acetone 32/1/2 s0 checkpoints)
"""
import csv, glob, os
from pathlib import Path
import numpy as np
import h5py

ROOT = Path(os.environ["MLMM_ROOT"])
REPO = Path(__file__).resolve().parents[2]
D = REPO / "data/figdata/v1_fig01"; D.mkdir(parents=True, exist_ok=True)
GT = ROOT / "training/acodcm_mp2_scaling/gates"
EVK = 23.060548

GROUPS = (("DCM", "32/1/2", "prod_final_dcm_f32l1t2_s*"), ("DCM", "32/2/2", "prod_final_dcm_f32l2t2_s*"), ("acetone", "32/1/2", "r1_aco_f32l1t2_*"))
idx = []
for liq, cell, pat in GROUPS:
    for f in sorted(glob.glob(str(GT / pat / "T300/nve001/pbc_nve_jaxmd_nve.h5"))):
        run = f.split("/")[-4]
        with h5py.File(f, "r") as h:
            t = h["time_ps"][:]; e = h["total_energy"][:]; nat = int(h.attrs["n_atoms"])
        nmol = 308 if nat == 1540 else 266
        out = D / f"gate_nve_{run}.csv"
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["time_ps", "total_energy_eV"])
            for a, b in zip(t, e): w.writerow([repr(float(a)), repr(float(b))])
        idx.append([liq, cell, run, nat, nmol, out.name])
with open(D / "gate_nve_index.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["liquid", "cell", "run", "n_atoms", "n_mol", "file"]); w.writerows(idx)

with open(D / "scan_rimp2_min.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["molecule", "R_com_A", "E_int_min_kcal", "n_points_axis_y"])
    for mol, key in (("DCM", "dcm"), ("acetone", "aco")):
        z = np.load(ROOT / f"analysis/mp2_dataset_2026-12-02/label/data/{key}_scan.npz", allow_pickle=True)
        s_ = z["axis"] == "y"; Rg = z["R_com_grid"][s_]; Eg = z["E_int"][s_] * EVK
        for r in np.unique(Rg):
            w.writerow([mol, repr(float(r)), repr(float(Eg[Rg == r].min())), int(s_.sum())])

for key in ("dcm", "aco"):
    q = np.load(ROOT / f"analysis/mp2_dataset_2026-12-02/v1_figs/data/scan_ml_hybrid_{key}.npz")
    with open(D / f"scan_ml_hybrid_{key}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["R_com_A", "Emin_ml_kcal", "Emin_mm_kcal", "Emin_hy_kcal"])
        for row in zip(q["R"], q["Emin_ml"], q["Emin_mm"], q["Emin_hy"]): w.writerow([repr(float(x)) for x in row])
print("wrote", sorted(p.name for p in D.iterdir()))
