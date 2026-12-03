"""Provenance only (NOT run by reproduce_all.py): cut the inputs of Fig. 3 v1 (fig03_holes_v1, spurious minima of the intermediate
RI-MP2 models and their repair) into data/figdata/v1_fig03/.  Needs MLMM_ROOT = root holding analysis/ and training/ (3 Dec 2026).

  stretch_CH.csv        <- analysis/holescan_2026-12-02/final_dcm/stretch_test.json, curves['CH:0-2'] (each curve = [r, E_model, E_RI-MP2]):
                           r_A and RI-MP2 from the first 'final ...' curve (identical r grid checked), one column per model curve (kcal/mol)
  aco_bend_HCHsym.csv   <- analysis/mp2_dataset_2026-12-02/v1_figs/data/aco_bend_r3_models.json['HCHsym:8-1-9'] (theta, RI-MP2, one column
                           per checkpoint; made by extract/v1/compute/holes_data_v1.py on the held-out r3 bend-collapse geometries)
  dcm_zpe.csv           <- v1_figs/data/dcm_final_s2_harmonic.json (zpe_harm_cm of the final DCM 32/1/2 s2 model; holes_data_v1.py) and
                           analysis/mp2_dataset_2026-12-02/recreate/runs/dcm_final_s2/O01_dcm/dmc/runs/mono_*/result.json (zpe_cm, zpe_block_se_cm)
  pimd_rch_density.csv  <- analysis/holescan_2026-12-02/{pimd/s1_*, pimd_final/f1_*}.npz (frames [T, replica, bead, atom, 3], time_fs):
                           frames with time_fs >= 1000 fs, bead C-H distances (atoms 1, 2 to atom 0), np.histogram(density=True) on
                           edges = linspace(0.80, 1.80, 101); the 14-17 MB trajectories themselves are not shipped
  pimd_rch_stats.csv    <- same frames: fraction of bead r_CH above the normal-mode training maximum 1.167 A, and the maximum bead r_CH
  pimd_dissociation.csv <- same files: per replica, max over t >= 1000 fs and both H of the centroid (bead-mean) r_CH; dissociated if > 2 A
"""
import csv, glob, json, os
from pathlib import Path
import numpy as np

ROOT = Path(os.environ["MLMM_ROOT"])
REPO = Path(__file__).resolve().parents[2]
D = REPO / "data/figdata/v1_fig03"; D.mkdir(parents=True, exist_ok=True)
HS = ROOT / "analysis/holescan_2026-12-02"; V1 = ROOT / "analysis/mp2_dataset_2026-12-02/v1_figs/data"
DMC = ROOT / "analysis/mp2_dataset_2026-12-02/recreate/runs/dcm_final_s2/O01_dcm/dmc/runs"
w = lambda name: csv.writer(open(D / name, "w", newline=""))

cur = json.load(open(HS / "final_dcm/stretch_test.json"))["curves"]["CH:0-2"]
fin = [k for k in cur if k.startswith("final")]
r = np.array(cur[fin[0]][0]); ref = np.array(cur[fin[0]][2])
for k in cur: assert np.allclose(cur[k][0], r) and np.allclose(cur[k][2], ref), k
keys = list(cur)
c = w("stretch_CH.csv"); c.writerow(["r_A", "RI-MP2"] + keys)
for i in range(len(r)): c.writerow([repr(float(r[i])), repr(float(ref[i]))] + [repr(float(cur[k][1][i])) for k in keys])

B = json.load(open(V1 / "aco_bend_r3_models.json"))["HCHsym:8-1-9"]; mk = list(B["models"])
c = w("aco_bend_HCHsym.csv"); c.writerow(["theta_deg", "RI-MP2"] + mk)
for i in range(len(B["theta"])): c.writerow([repr(float(B["theta"][i])), repr(float(B["mp2"][i]))] + [repr(float(B["models"][k][i])) for k in mk])

Hm = json.load(open(V1 / "dcm_final_s2_harmonic.json"))
c = w("dcm_zpe.csv"); c.writerow(["kind", "label", "zpe_cm", "se_cm"])
c.writerow(["harmonic_model", "final DCM 32/1/2 s2", repr(float(Hm["zpe_harm_cm"])), ""])
for p in sorted(DMC.glob("mono_*/result.json")):
    q = json.load(open(p)); c.writerow(["dmc", p.parent.name, repr(float(q["zpe_cm"])), repr(float(q["zpe_block_se_cm"]))])

edges = np.linspace(0.80, 1.80, 101); JMAX = 1.167
dens, stats, diss = {}, [], []
for tag, base in (("s1", "pimd"), ("f1", "pimd_final")):
    for kind in ("cls_H_300", "pimd32_H_300", "pimd16_H_600", "cls_H_1000"):
        d = np.load(HS / base / f"{tag}_{kind}.npz"); X = d["frames"][d["time_fs"] >= 1000.0]
        x = np.linalg.norm(X[..., [1, 2], :] - X[..., [0], :], axis=-1).ravel()
        if kind in ("cls_H_300", "pimd32_H_300"):
            dens[f"{tag}_{kind}"], _ = np.histogram(x, edges, density=True)
            stats.append([tag, kind, x.size, repr(float((x > JMAX).mean())), repr(float(x.max()))])
        cen = X.mean(2); rr = np.linalg.norm(cen[..., [1, 2], :] - cen[..., [0], :], axis=-1).max(axis=(0, 2))
        diss += [[tag, kind, i, repr(float(v))] for i, v in enumerate(rr)]
c = w("pimd_rch_density.csv"); c.writerow(["edge_lo_A", "edge_hi_A"] + list(dens))
for i in range(len(edges) - 1): c.writerow([repr(float(edges[i])), repr(float(edges[i + 1]))] + [repr(float(dens[k][i])) for k in dens])
c = w("pimd_rch_stats.csv"); c.writerow(["tag", "kind", "n_bead_rch", "frac_above_1.167A", "max_rch_A"]); c.writerows(stats)
c = w("pimd_dissociation.csv"); c.writerow(["tag", "kind", "replica", "max_centroid_rch_A"]); c.writerows(diss)
print("done")
