"""Provenance only (NOT run by reproduce_all.py): cut the inputs of Fig. 2 v1 (fig02_data_v1, RI-MP2 training data of the final models)
into data/figdata/v1_fig02/ and the two liquid-box renders into data/renders/v1_fig02/.
Needs the original tree: MLMM_ROOT = root holding analysis/ and training/ (3 Dec 2026).

Sources (as in the manuscript script v1_figs/fig02_data_v1.py):
  normal modes 'nm'        training/acodcm_mp2_scaling/data/{mol}_train.npz
  r1sel, r1rand, r2dense, stretch   the label npz named in training/acodcm_mp2_scaling/subsets/final/{mol}_final_info.json
                           (per_source[key]['src']); 'stretch': monomer rows (kind 0) with E > 300 kcal/mol dropped as in the final set
The histograms are stored as counts (the figure only draws histograms), so the label files themselves are not shipped:
  dimer_rcom_hist.csv   centroid distance r_com of the dimer rows (kind 1), bins EDGE = arange(2.5, 12.01, 0.25) A
  rch_hist.csv          C-H distance of every H to the nearest C of its own monomer block (monomers and both dimer fragments),
                        bins REDGE = linspace(0.6, 4.0, 86) A; plus the min/max and number of bonds per source (printed by the figure)
  train_counts.csv      training-split counts per source and n_train (legend), from {mol}_final_info.json
  renders: analysis/si_figs/data_gen/renders/{dcm,aco}_box_md.png (POV-Ray, PET-MAD-xs MD frame), copied unchanged
"""
import csv, json, os, shutil
from pathlib import Path
import numpy as np

ROOT = Path(os.environ["MLMM_ROOT"])
REPO = Path(__file__).resolve().parents[2]
D = REPO / "data/figdata/v1_fig02"; D.mkdir(parents=True, exist_ok=True)
RD = REPO / "data/renders/v1_fig02"; RD.mkdir(parents=True, exist_ok=True)
TR = ROOT / "training/acodcm_mp2_scaling"
KC = 23.060548
SRC = ("nm", "r1sel", "r1rand", "r2dense", "stretch")
EDGE = np.arange(2.5, 12.01, 0.25); REDGE = np.linspace(0.6, 4.0, 86)


def load(mol, key):
    f = TR / f"data/{mol}_train.npz" if key == "nm" else Path(json.load(open(TR / f"subsets/final/{mol}_final_info.json"))["per_source"][key]["src"])
    z = np.load(f, allow_pickle=True)
    R, N, Z, kind, E = z["R"], z["N"], z["Z"], z["kind"], z["E"]
    keep = ~((kind == 0) & (E * KC > 300)) if key == "stretch" else np.ones(len(kind), bool)
    return R[keep], N[keep], Z[keep], kind[keep], z["r_com"][keep]


def r_ch(R, N, Z):
    out = []
    for n in np.unique(N):
        s = N == n; X = R[s][:, :n]; Zs = Z[s][0][:n]
        blocks = [(0, n)] if not (n % 2 == 0 and np.array_equal(Zs[:n // 2], Zs[n // 2:])) else [(0, n // 2), (n // 2, n)]
        for a0, a1 in blocks:
            zz = Zs[a0:a1]; iH = np.where(zz == 1)[0] + a0; iC = np.where(zz == 6)[0] + a0
            d = np.linalg.norm(X[:, iH, None, :] - X[:, None, iC, :], axis=-1).min(-1)
            out.append(d.ravel())
    return np.concatenate(out)


hr, hc, tc = [], [], []
for mol in ("dcm", "aco"):
    info = json.load(open(TR / f"subsets/final/{mol}_final_info.json")); ps = info["per_source"]
    ntr = {"nm": info["n_july_train"], **{k: ps[k]["train"] for k in SRC[1:]}}
    for k in SRC:
        R, N, Z, kind, rc = load(mol, k)
        if (kind == 1).any():
            h, _ = np.histogram(rc[kind == 1], EDGE); hr.append([mol, k, int((kind == 1).sum())] + h.tolist())
        r = r_ch(R, N, Z); h, _ = np.histogram(r, REDGE)
        hc.append([mol, k, len(r), repr(float(r.min())), repr(float(r.max()))] + h.tolist())
        tc.append([mol, k, ntr[k], info["n_train"]])
    shutil.copy2(ROOT / f"analysis/si_figs/data_gen/renders/{mol}_box_md.png", RD / f"{mol}_box_md.png")
with open(D / "dimer_rcom_hist.csv", "w", newline="") as f:
    f.write("# bin edges (A): arange(2.5, 12.01, 0.25); columns b0.. = counts per bin\n"); w = csv.writer(f)
    w.writerow(["mol", "source", "n_dimers"] + [f"b{i}" for i in range(len(EDGE) - 1)]); w.writerows(hr)
with open(D / "rch_hist.csv", "w", newline="") as f:
    f.write("# bin edges (A): linspace(0.6, 4.0, 86); columns b0.. = counts per bin\n"); w = csv.writer(f)
    w.writerow(["mol", "source", "n_bonds", "r_min_A", "r_max_A"] + [f"b{i}" for i in range(len(REDGE) - 1)]); w.writerows(hc)
with open(D / "train_counts.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["mol", "source", "n_train_source", "n_train_total"]); w.writerows(tc)
print("done")
