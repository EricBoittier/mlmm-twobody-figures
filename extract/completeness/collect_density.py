#!/usr/bin/env python3
"""Fig. 1a / Fig. 3a data rebuild for the completeness campaign.  Reads (read-only)
  * pyCHARMM ML/MM NpT replicas  student_md/acodcm/mp2_val/{dcm,aco}_npt_T300_*  (run.log, DYNA blocks; old 150/300/183 ps replicas + the new 500 ps repeats s6-s8)
  * JAX-MD ML/MM NpT replicas    ../data/pm1/{n1_dcm439_r*,jax_aco379_r*}   (copied by collect.sh from sciCORE: N1 production 3 x 1 ns DCM:439; pm1 + fill aco:379 r1-r4, 500 ps)
and writes, in the reproducer layout (columns exactly as data/figdata/dcm_aco/{dcm,aco}_a_density.csv: model,replica,t_ps,rho_g_cm3):
  results/repro_data/figdata/dcm_aco/{dcm,aco}_a_density_charmm_all.csv    pyCHARMM replicas (old + new), model tag 'mlmm'
  results/repro_data/figdata/dcm_aco/{dcm,aco}_a_density_jaxmd.csv         JAX-MD replicas, model tag 'jaxmd'  (NOT pooled with CHARMM: the DCM density is engine-disputed, see analysis/dcm_virial_bias_2026-11-18)
  results/density_coverage.csv                                             per replica: engine, N, t_end_ps, >=500 ps?, window mean (t>=50 ps DCM / 20 ps ACO) and last-100-ps mean
The CGenFF rows are not re-written (unchanged 2200 ps run; the +-1 CGenFF replicas are in results/pm1_series.csv).  Run: python3 collect_density.py"""
import os, sys, glob, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RES = os.path.join(ROOT, "results"); OUT = os.path.join(RES, "repro_data", "figdata", "dcm_aco")
os.makedirs(OUT, exist_ok=True)
M = os.path.expanduser("~/metatomic-runs"); NA = 6.02214076e23; MW = {"dcm": 84.93, "aco": 58.08}; NMOL = {"dcm": 439, "aco": 379}
sys.path.insert(0, os.path.join(M, "analysis", "acodcm_store")); sys.path.insert(0, HERE)
import build_store as bs                      # parse_thermo (DYNA blocks stitched on a cumulative time axis)
from pathlib import Path
import analyse_pm1 as ap                      # read_jax_replica (h5 stitching)
CH = {"dcm": {"r150": "dcm_npt_T300_150ps_pet_cont", "s2": "dcm_npt_T300_300ps_pet_cont300_s2", "s5": "dcm_npt_T300_500ps_pet_cont500_s5"}, "aco": {}}
# acetone s3-s5 = stitched series of analysis/aco_npt_live/data.json (s4/s5 are two-log runs: original + c52a1 continuation, code switch at s['switch'] ps)
for s in (6, 7, 8): CH["dcm"][f"s{s}"] = f"dcm_npt_T300_500ps_pet_cont500_s{s}"     # new pyCHARMM repeats (fill/charmm_dcm_npt.sbatch)
DISC = {"dcm": 50.0, "aco": 20.0}

def stride(t, y, dt):
    out, nxt = [], -1e9
    for a, b in zip(t, y):
        if a >= nxt: out.append((a, b)); nxt = a + dt - 1e-6
    return out

cov, files = [], {}
def add(mol, tag, rep, engine, t, rho, N):
    t = np.asarray(t); rho = np.asarray(rho)
    if len(t) < 20: return
    w = t >= DISC[mol]; l = t >= t[-1] - 100
    cov.append(dict(mol=mol, N=N, engine=engine, replica=rep, t_end_ps=round(float(t[-1]), 1), spans_500ps=bool(t[-1] >= 499.0), n_pts=len(t),
                    rho_window_mean=float(rho[w].mean()) if w.any() else np.nan, rho_last100_mean=float(rho[l].mean())))
    files.setdefault((mol, tag), []).extend((("mlmm" if tag == "charmm_all" else "jaxmd"), rep, f"{a:.3f}", f"{b:.5f}") for a, b in stride(t, rho, 0.25 if engine == "pyCHARMM" else 0.5))

import json
AL = json.load(open(os.path.join(M, "analysis/aco_npt_live/data.json")))["series"]
for mol in ("dcm", "aco"):
    if mol == "aco":
        for rep, sr in AL.items(): add("aco", "charmm_all", rep, "pyCHARMM", sr["t"], sr["rho"], 379)
    for rep, d in CH[mol].items():
        log = os.path.join(M, "student_md/acodcm/mp2_val", d, "run.log")
        if not os.path.exists(log): continue
        th = bs.parse_thermo(Path(log)); ok = np.isfinite(th["V"]) & (th["V"] > 0)
        add(mol, "charmm_all", rep, "pyCHARMM", th["t_ps"][ok], NMOL[mol] * MW[mol] / NA / (th["V"][ok] * 1e-24), NMOL[mol])
    pat = "n1_dcm439_r*" if mol == "dcm" else "jax_aco379_r*"
    for d in sorted(glob.glob(os.path.join(ROOT, "data", "pm1", pat))):
        try: r = ap.read_jax_replica(d, mol, NMOL[mol])
        except Exception as e: print("skip", d, repr(e)); continue
        if r is not None: add(mol, "jaxmd", os.path.basename(d).split("_")[-1], "JAX-MD", r["t"], r["rho"], NMOL[mol])
for (mol, tag), rows in files.items():
    with open(os.path.join(OUT, f"{mol}_a_density_{tag}.csv"), "w") as f:
        f.write("# columns: model (mlmm=pyCHARMM, jaxmd=JAX-MD), replica id, t_ps (cumulative NpT time, 300 K 1 atm), rho_g_cm3. Built by collect_density.py\nmodel,replica,t_ps,rho_g_cm3\n")
        f.write("\n".join(",".join(r) for r in rows) + "\n")
with open(os.path.join(RES, "density_coverage.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, list(cov[0])); w.writeheader(); w.writerows(cov)
for c in cov: print("%s N=%d %-8s %-5s t_end %7.1f ps  span>=500: %-5s window mean %.4f last100 %.4f" % (c["mol"], c["N"], c["engine"], c["replica"], c["t_end_ps"], c["spans_500ps"], c["rho_window_mean"], c["rho_last100_mean"]))
