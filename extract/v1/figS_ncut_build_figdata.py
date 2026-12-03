"""Provenance only (NOT run by reproduce_all.py): cut the inputs of the SI cutoff-ablation figures (si:fig:ncut; figS_ncut_1d_v1,
figS_ncut_bands_v1) into data/figdata/v1_figS_ncut/.  Needs MLMM_ROOT = root holding analysis/ (3 Dec 2026).
Source: analysis/ncut_ablation_2026-12-03/results/ (figures made there by scripts/summarize.py, figs/ncut_1d_f32l1t2.pdf and
figs/ncut_liquid_bands.pdf = the manuscript's figS_ncut_1d_v1.pdf and figS_ncut_bands_v1.pdf).

  ncut_1d_f32l1t2.csv  <- results/{prod_f32l1t2_s0_native, ncut_f32l1t2_rc5_s0, ncut_f32l1t2_rc4_s0, prod_f32l1t2_s0_trunc5,
                          prod_f32l1t2_s0_trunc4}.npz: rigid DCM dimer scan on the (R, angle) grid, rotation about y and z;
                          minimum over the angle (np.nanmin axis 1) of the RI-MP2 reference ({ax}_ref), CGenFF ({ax}_mm, from the
                          native file) and the ML pair energy ({ax}_ml) of every variant; R grid 'Rs'. The 2-D maps are not shipped.
  ncut_liquid_bands.csv <- results/<variant>.json ['liquid']['bands'][band]['E_int']['MAE'] for cells f32l1t2, f32l2t2, every variant/seed
                          drawn in the bands figure (bands <3.5, 3.5-4.5, 4.5-5.5, 5.5-6.5, 6.5-8, >8 A, liquid-pair r_COM)
"""
import csv, json, os
from pathlib import Path
import numpy as np

ROOT = Path(os.environ["MLMM_ROOT"])
REPO = Path(__file__).resolve().parents[2]
D = REPO / "data/figdata/v1_figS_ncut"; D.mkdir(parents=True, exist_ok=True)
R = ROOT / "analysis/ncut_ablation_2026-12-03/results"

c = "f32l1t2"
names = [("native", "prod_{c}_s0_native"), ("rc5_retrained", "ncut_{c}_rc5_s0"), ("rc4_retrained", "ncut_{c}_rc4_s0"),
         ("trunc5", "prod_{c}_s0_trunc5"), ("trunc4", "prod_{c}_s0_trunc4")]   # (column id, results file); seed 0
base = np.load(R / f"prod_{c}_s0_native.npz", allow_pickle=True); Rs = base["Rs"]
cols = {"R_A": Rs}
for ax in "yz":
    cols[f"{ax}_ref"] = np.nanmin(base[f"{ax}_ref"], 1); cols[f"{ax}_mm"] = np.nanmin(base[f"{ax}_mm"], 1)
    for vid, n in names:
        d = np.load(R / f"{n.format(c=c)}.npz", allow_pickle=True)
        assert np.allclose(d["Rs"], Rs)
        cols[f"{ax}_ml_{vid}"] = np.nanmin(d[f"{ax}_ml"], 1)
with open(D / f"ncut_1d_{c}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(list(cols))
    for i in range(len(Rs)): w.writerow([repr(float(v[i])) for v in cols.values()])

BANDS = ["<3.5", "3.5-4.5", "4.5-5.5", "5.5-6.5", "6.5-8", ">8"]
VAR = [("native", "prod_{c}_s{s}_native", (0, 1, 2)), ("rc5_retrained", "ncut_{c}_rc5_s{s}", (0,)), ("rc4_retrained", "ncut_{c}_rc4_s{s}", (0,)),
       ("trunc5", "prod_{c}_s{s}_trunc5", (0, 1, 2)), ("trunc4", "prod_{c}_s{s}_trunc4", (0, 1, 2))]
with open(D / "ncut_liquid_bands.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["cell", "variant", "seed"] + [f"MAE_{b}" for b in BANDS])
    for cell in ("f32l1t2", "f32l2t2"):
        for vid, pat, seeds in VAR:
            for s in seeds:
                p = R / (pat.format(c=cell, s=s) + ".json")
                if p.exists():
                    b = json.load(open(p))["liquid"]["bands"]
                    w.writerow([cell, vid, s] + [repr(float(b[x]["E_int"]["MAE"])) for x in BANDS])
print("done")
