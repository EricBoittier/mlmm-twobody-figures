"""Provenance only (NOT run by reproduce_all.py): cut the inputs of Fig. 7(b) (fig10_limits) and the SI three-body figure (figS_threebody_v1)
into data/figdata/v1_threebody/.  Needs MLMM_ROOT = root holding analysis/ (6 Dec 2026).
Source: analysis/manybody_cp_2026-12-04/results_trimers_all.csv, written by scripts/analyse_all.py there.  Every trimer of 8 liquid 20-mers per liquid
(all trimers with the three centroid distances < 8 A; cluster indices of clusters.npz) with the three-body energy (kcal/mol) of the trimer cut
  ri_cp / ri_unc       RI-MP2/def2-TZVP (RIJCOSX, def2-TZVP/C), monomers and dimers in the trimer basis (counterpoise) / in their own basis
  dlpno_cp / dlpno_unc DLPNO-MP2/def2-TZVP (TightPNO), same two conventions
  pet                  PET-OMol-L float64 (mb20_qm_2026-11-30/pet3.py), no counterpoise (not applicable)
  trimers_all.csv   <- results_trimers_all.csv (verbatim)
  clusters_sums.csv <- sums of trimers_all.csv per cluster over dmax < 8 A (and the number of trimers); the figure uses only these 8+8 rows
Clusters 0/26/50/66 of each liquid were run first (ORCA 6.1.0 for all but the DLPNO cluster-0 values, which come from ORCA 6.0.1, 4 largest |dE3|
agree to 0.004 kcal/mol); the other four per liquid were run at both levels on pc-bach.
"""
import csv, os, shutil
from pathlib import Path
import numpy as np

ROOT = Path(os.environ["MLMM_ROOT"])
REPO = Path(__file__).resolve().parents[2]
D = REPO / "data/figdata/v1_threebody"; D.mkdir(parents=True, exist_ok=True)
src = ROOT / "analysis/manybody_cp_2026-12-04/results_trimers_all.csv"
shutil.copy(src, D / "trimers_all.csv")
rows = list(csv.DictReader(open(src)))
K = ["ri_cp", "ri_unc", "dlpno_cp", "dlpno_unc", "pet"]
out = []
for liq in ("DCM", "Acetone"):
    for k in sorted({int(r["cluster"]) for r in rows if r["liquid"] == liq}, key=lambda v: (v not in (0, 26, 50, 66), v)):
        s = [r for r in rows if r["liquid"] == liq and int(r["cluster"]) == k and float(r["dmax_A"]) < 8.0]
        v = {c: np.array([float(r[c]) for r in s]) for c in K}
        out.append([liq, k, len(s)] + ["%.6f" % v[c].sum() if np.isfinite(v[c]).all() else "nan" for c in K])
with open(D / "clusters_sums.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["liquid", "cluster", "n_trimers"] + [c + "_sum" for c in K]); w.writerows(out)
print(len(rows), "trimers;", len(out), "clusters")
