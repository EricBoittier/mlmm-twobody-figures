"""Builds the table bodies of supplement/parts/probes.tex from data/figdata/supp_probes/*.csv (prints LaTeX rows to out/probes_tables.tex)."""
import csv
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent; FD = R/"data/figdata/supp_probes"
rd = lambda n: list(csv.DictReader(open(FD/n)))
NET = {"l1t2": "32/1/2", "l2t2": "32/2/2"}
out = []
# DCM path
out.append("%% DCM_PATH")
for r in rd("dcm_h2_path_summary.csv"):
    n, s = r["ckpt"].split("_")
    out.append(f"{NET[n]} & {s[1]} & {float(r['max_abs_dev_kcal']):.2f} & {float(r['at_hh_A']):.2f} & {float(r['max_ml_kcal']):.2f} & {int(r['n_below_mp2'])}\\\\")
# acetone scans
sc = rd("aco_scans_six.csv"); out.append("%% ACO_SCANS")
for ck in sorted({r["ckpt"] for r in sc}):
    cells = []
    for bond in ("ch", "cc"):
        rr = [r for r in sc if r["ckpt"] == ck and r["group"].startswith(f"s13_aco_{bond}_")]
        ref = np.array([float(r["ref_kcal"]) for r in rr]); ml = np.array([float(r["ml_kcal"]) for r in rr]); d = ml-ref
        cells += [f"{np.abs(d[ref < 100]).max():.2f}", f"{ml[ref >= 100].min():.0f}", f"{(-d[ref >= 100]).max():.0f}"]
    n, s = ck.split("_")
    out.append(f"{NET[n[3:]]} & {s[1]} & " + " & ".join(cells) + "\\\\")
# DMC
dm = rd("dmc_runs.csv")
for mol in ("DCM", "Acetone"):
    out.append(f"%% DMC_{mol}")
    for r in dm:
        if r["molecule"] != mol: continue
        N = f"{int(r['walkers']):,}".replace(",", "\\,")
        d0 = (f"{float(r['D0_kcal']):.2f}" + (f" $\\pm$ {float(r['D0_se_kcal']):.2f}")) if r["D0_kcal"] else "---"
        out.append(f"{r['system'].capitalize()} & {N} & {r['seed']} & {r['start'].replace('warm from ','warm ').replace(', same seed (resumed once)','').replace(', same seed','')} & {float(r['E0_cm']):.1f} $\\pm$ {float(r['block_se_cm']):.1f} & {d0}\\\\")
# accuracy
ac = rd("checkpoint_accuracy.csv")
for mol in ("dcm", "aco"):
    out.append(f"%% ACC_{mol}")
    for r in ac:
        if r["liquid"] != mol: continue
        v = lambda k: f"{float(r[k]):.3f}" if float(r[k]) < 0.1 else f"{float(r[k]):.2f}"
        out.append(f"{NET[r['network'][3:]]} & {r['seed']} & " + " & ".join(v(k) for k in ["Em_MAE", "Em_RMSE", "Fm_MAE", "Fm_RMSE", "Ed_MAE", "Ed_RMSE", "Fd_MAE", "Fd_RMSE", "Eint_MAE"]) + "\\\\")
(R/"out/probes_tables.tex").write_text("\n".join(out)+"\n")
