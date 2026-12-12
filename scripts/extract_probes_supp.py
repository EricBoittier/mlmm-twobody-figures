"""Extraction of the data behind supplement/parts/probes.tex from the run directories (env H = metatomic-runs root).
Writes small CSVs to data/figdata/supp_probes/. Not needed to rebuild the figures (make_figs_probes_supp.py reads the CSVs)."""
import os, json, csv, glob, re
from pathlib import Path
import numpy as np
H = Path(os.environ["H"]); OUT = Path(__file__).resolve().parent.parent/"data/figdata/supp_probes"
K = 349.7550882  # cm-1 per kcal/mol
def wr(name, rows):
    with open(OUT/name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# ---- DCM H2-elimination path (stored predictions) -------------------------------------------------------
d = json.load(open(H/"analysis/tbd_fill_2026-12-11/dmc/h2path_eval.json"))["dcm_path"]
names = ["l1t2_s0", "l1t2_s1", "l1t2_s2", "l2t2_s0", "l2t2_s1", "l2t2_s2"]
rows = []
for i, (hh, mp) in enumerate(zip(d["hh"], d["mp2"])):
    r = dict(point=i, hh_A=hh, mp2_kcal=mp)
    for n in names: r["ml_"+n] = d[n]["E"][i]
    rows.append(r)
wr("dcm_h2_path.csv", rows)
wr("dcm_h2_path_summary.csv", [dict(ckpt=n, max_abs_dev_kcal=d[n]["maxabs"], at_hh_A=d[n]["at_hh"], max_ml_kcal=d[n]["max_ML"],
                                    min_ml_minus_mp2=d[n]["min_ML_minus_MP2"], n_below_mp2=d[n]["n_below"], mp2_max=d["mp2_max"]) for n in names])
# ---- DMC run tables -------------------------------------------------------------------------------------
rows = []
def add(mol, system, res, start, src, E0m=None, De=None):
    E0 = res["zpe_cm"]; rows.append(dict(molecule=mol, system=system, walkers=res["nwalk"], seed=res["seed"], start=start, dt_au=res["dt"],
        neq=res["neq"], nprod=res["nprod"], n_blocks=res["n_blocks"], E0_cm=E0, block_se_cm=res["zpe_block_se_cm"], N_mean=res["N_mean"],
        holes=res["n_holes"], wall_h=res["wall_s"]/3600, source=src))
R = H/"analysis/mp2_dataset_2026-12-02/recreate/runs/dcm_final_s2/O01_dcm/dmc/runs"
for n, start in [("mono_5000_s0", "cold"), ("mono_5000_s1", "cold"), ("mono_5000_s2", "cold"), ("dimer_20k_s0", "cold"), ("dimer_20k_s1", "cold"),
                 ("dimer_100k_s0", "warm from 20k, same seed"), ("dimer_100k_s1", "warm from 20k, same seed (resumed once)")]:
    sysm = "monomer" if n.startswith("mono") else "dimer"
    add("DCM", sysm, json.load(open(R/n/"result.json")), start, f"analysis/mp2_dataset_2026-12-02/recreate/runs/dcm_final_s2/O01_dcm/dmc/runs/{n}/result.json")
A = H/"analysis/analysis_small_results_2026-12-06/data/analysis_small_results_login12_20261206_1623"
def jl(p):
    for l in open(p):
        if l.startswith('{"mol"'): return json.loads(l)
for g, start in [("mono_nw20000_s0_35542092", "cold"), ("mono_nw20000_s1_35542093", "cold"), ("mono_nw20000_s2_35542094", "cold"),
                 ("dimer_nw20000_s0_35542095", "cold"), ("dimer_nw20000_s1_35542096", "cold"),
                 ("dimer_nw50000_s0_35560128", "warm from 20k, same seed"), ("dimer_nw50000_s1_35560129", "warm from 20k, same seed")]:
    p = A/f"as_dmc_{g}.out"; add("Acetone", "monomer" if g.startswith("mono") else "dimer", jl(p), start, "analysis/analysis_small_results_2026-12-06/data/*/"+p.name)
for s in (0, 1):
    add("Acetone", "dimer", json.load(open(H/f"analysis/tbd_fill_2026-12-11/dmc/raw/dmc_dimer_nw100000_s{s}/result_dimer_100000_s{s}.json")),
        "warm from 50k, same seed", f"analysis/tbd_fill_2026-12-11/dmc/raw/dmc_dimer_nw100000_s{s}/result_dimer_100000_s{s}.json")
# D0 (kcal/mol): D0 = De - (E0_dimer - 2 E0_mono_mean)/K, De from the model minima (DCM prep.json De_kcal = -3.4415; acetone dmc_summary De_cm)
prep = json.load(open(H/"analysis/mp2_dataset_2026-12-02/recreate/runs/dcm_final_s2/O01_dcm/dmc/prep.json"))["dcm_new"]
De = {"DCM": -prep["De_kcal"], "Acetone": json.load(open(H/"analysis/analysis_small_results_2026-12-06/out/dmc_summary.json"))["De_kcal"]}
E0m = {m: np.mean([r["E0_cm"] for r in rows if r["molecule"] == m and r["system"] == "monomer"]) for m in De}
for r in rows:
    r["E0_mono_mean_cm"] = E0m[r["molecule"]] if r["system"] == "dimer" else ""
    r["De_kcal"] = De[r["molecule"]] if r["system"] == "dimer" else ""
    r["D0_kcal"] = De[r["molecule"]] - (r["E0_cm"] - 2*E0m[r["molecule"]])/K if r["system"] == "dimer" else ""
    r["D0_se_kcal"] = r["block_se_cm"]/K if r["system"] == "dimer" else ""
wr("dmc_runs.csv", rows)
# ---- rigid acetone dimer scan -----------------------------------------------------------------------------
AD = H/"analysis/aco_dimer_min_2026-12-12"
sc = np.load(H/"analysis/mp2_dataset_2026-12-02/v1_figs/data/scan_ml_hybrid_aco.npz"); Ru, Rg = sc["R"], sc["Rg"]
mn = lambda e: np.array([e[Rg == r].min() for r in Ru])
cols = {"R_com_A": Ru, "mp2": sc["Emin_mp2"], "cgenff": sc["Emin_mm"], "hybrid_deployed": sc["Emin_hy"]}
for net in ["f32l1t2", "f32l2t2"]:
    for s in range(3):
        cols[f"ml_{net}_s{s}"] = mn(np.load(AD/f"scores_prod_final_aco_{net}_s{s}_lr5e-4_600k.npz")["scan_ml"])
assert np.allclose(cols["ml_f32l1t2_s0"], sc["Emin_ml"], atol=1e-3)
wr("aco_dimer_scan_min.csv", [dict(zip(cols, v)) for v in zip(*cols.values())])
t = np.load(H/"training/acodcm_mp2_scaling/subsets/final/aco_train.npz"); d = np.load(AD/"scores_prod_final_aco_f32l1t2_s0_lr5e-4_600k.npz")
rc = t["r_com"][d["tr_row"]]; E = d["tr_Eint"]; err = d["tr_ml"]-E
edges = np.arange(3.0, 7.01, 0.4); rows = []
for lo, hi, lab in [(-9, -3, "E_int<-3"), (-3, -1, "-3..-1"), (-1, 3, "-1..3")]:
    for l, h in zip(edges[:-1], edges[1:]):
        q = (rc >= l) & (rc < h) & (E >= lo) & (E < hi)
        rows.append(dict(label_bin=lab, R_lo=l, R_hi=h, n=int(q.sum()), mean_err_kcal=float(err[q].mean()) if q.sum() else ""))
wr("aco_train_bias_deployed.csv", rows)
