"""Provenance (not run by reproduce_all.py): build data/figdata/trpmd_gas/ from the Lyra run directories of 3 Dec 2026.
usage: python build_figdata.py GASDIR M6RUNS OUTDIR
  GASDIR = $LYRA_SCRATCH/m6_dcm_pimd/trpmd_gas   (spec_v2_*.npz from spectra.py, model_harmonic.json, <run>/eqp.npz from eqp.py)
  M6RUNS = $LYRA_SCRATCH/m6_dcm_pimd/runs        (eqp_cl_A, eqp_cl_B, eqp_pg6_A with eqp.npz)"""
import sys, os, json, glob, csv, shutil
import numpy as np
G, R, O = sys.argv[1:4]; os.makedirs(O, exist_ok=True)
for g in ("v2_trpmd_H_P32", "v2_trpmd_D_P32", "v2_cl_H_P1", "v2_cl_D_P1"):
    z = np.load(f"{G}/spec_{g}.npz"); np.savez(f"{O}/spec_{g}.npz", w_cm=z["w_cm"], ir=z["ir"], vdos_H=z["vdos_H"], runs=np.array([os.path.basename(str(r).rstrip("/")) for r in z["runs"]]), length_ps=z["length_ps"])
shutil.copy(f"{G}/model_harmonic.json", O)
with open(f"{O}/eqp_gas.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["run", "thermostat", "method", "iso", "T_rot_K", "T_vib_K", "window_ps"])
    for p in sorted(glob.glob(f"{G}/*_s[0-9]/eqp.npz")):
        run = os.path.basename(os.path.dirname(p)); z = np.load(p); k = z["t_ps"] > 5
        w.writerow([run, "local Langevin (pile_l, tau 1 ps)" if run.startswith("v2_") else "global SVR (pile_g, tau 1 ps)",
                    "TRPMD" if "trpmd" in run else "classical", "D" if "_D_" in run else "H",
                    f"{z['T_rot'][k].mean():.1f}", f"{z['T_vib'][k].mean():.1f}", "5-50"])
LAB = {"eqp_cl_A": "liquid, classical (SVR), start A", "eqp_cl_B": "liquid, classical (SVR), start B", "eqp_pg6_A": "liquid, PIGLET P = 6 centroid, start A"}
for r, lab in LAB.items():
    p = f"{R}/{r}/eqp.npz"
    if not os.path.exists(p): continue
    z = np.load(p); t = z["t_ps"]; nw = int(round(1.0 / (t[1] - t[0]))); nb = len(t) // nw
    blk = lambda y: y[:nb * nw].reshape(nb, nw).mean(1)
    with open(f"{O}/eqp_liquid_{r[4:]}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["t_ps", "T_com", "T_rot", "T_vib", "label"])
        for i in range(nb): w.writerow([f"{(i + 0.5):.1f}", f"{blk(z['T_com'])[i]:.2f}", f"{blk(z['T_rot'])[i]:.2f}", f"{blk(z['T_vib'])[i]:.2f}", lab])
json.dump({"experiment": {"H": [[2999, "ν1"], [3055, "ν6"]], "D": [[2205, "ν1"], [2304, "ν6"]]},
           "experiment_source": "Gas-phase fundamentals: Shimanouchi, Tables of Molecular Vibrational Frequencies Consolidated Vol. I (NSRDS-NBS 39, 1972), via NIST WebBook (CH2Cl2 C75092, CD2Cl2 C1665005): CH2Cl2 nu1 2999 (IR, gas); CD2Cl2 nu1 2205 (IR, gas), nu6 2304 (liquid only; no gas value found). CH2Cl2 nu6 3055 (gas): Duncan, Nivellini, Tullini, J. Mol. Spectrosc. 118, 145 (1986), as quoted for the vapour by Jancso et al., Fluid Phase Equilib. 55, 147 (1990), doi:10.1016/0378-3812(90)85009-Y (replaces Shimanouchi's Raman 3040, 4 Dec 2026)",
           "rimp2_harmonic": {"H": [3143.8, 3226.2]},
           "rimp2_harmonic_source": "RI-MP2 harmonic C-H stretches of CH2Cl2 (values from the manuscript workspace, 3 Dec 2026; calculation not in this repo); CD2Cl2 not supplied"},
# (4 Dec 2026) experimental liquid densities at 300 K, added to reference_lines.json:
          open(f"{O}/reference_lines.json", "w"), indent=1, ensure_ascii=False)
_j = json.load(open(f"{O}/reference_lines.json")); _j["liquid_density_300K"] = {"H": {"T_K": 300.0, "rho_g_cm3": 1.31335, "Vm_cm3_mol": 64.667, "source": "CH2Cl2: linear interpolation to 300 K of Sun et al., J. Chem. Thermodyn. 41, 1154 (2009) and Su & Wang, J. Chem. Thermodyn. 41, 315 (2009) (298.15/303.15 K; via NIST ThermoML)"}, "D": {"T_K": 300.0, "rho_g_cm3": 1.346, "Vm_cm3_mol": 64.596, "source": "CD2Cl2: linear interpolation to 300 K of Killian et al., J. Chem. Eng. Data (2022): 1.3495 g/cm3 at 298.15 K, 1.3401 at 303.15 K, expanded U = 0.0004 g/cm3"}}
json.dump(_j, open(f"{O}/reference_lines.json", "w"), indent=1, ensure_ascii=False)
# liquid densities of the M6 runs (1 ps block means of the cell volume; sim.out column 8 = volume in A^3)
MASS = {"H": 84.93, "D": 86.946}; NA = 6.02214076e23
# classical runs: cl3_* (80 ps, local Langevin tau 100 fs, 4 Dec 2026 analysis); the earlier cl_A/cl_B (global SVR) are superseded
# because their vibrational temperature lagged by 11 +- 4 K (Fig. S-equipartition). Start C = final frame of cl_A (32.29 A box).
RUNS = {"cl3_A": ("H", "classical", "A"), "cl3_B": ("H", "classical", "B"), "cl3_C": ("H", "classical", "C"),
        "pg6_A": ("H", "PIGLET P=6", "A"), "pg6_B": ("H", "PIGLET P=6", "B"),
        "pg6D_A": ("D", "PIGLET P=6", "A"), "pg6D_B": ("D", "PIGLET P=6", "B"), "pg6D_C": ("D", "PIGLET P=6", "C"), "pg8_A": ("H", "PIGLET P=8", "A")}
with open(f"{O}/liquid_density.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["run", "iso", "method", "start", "t_ps", "rho_g_cm3"])
    for r, (iso, meth, st) in RUNS.items():
        p = f"{R}/{r}/sim.out"
        if not os.path.exists(p): continue
        d = np.loadtxt(p, comments="#"); t, V = d[:, 1], d[:, 7]
        for b in range(int(t[-1])):
            k = (t >= b) & (t < b + 1)
            if k.any(): w.writerow([r, iso, meth, st, f"{b + 0.5:.1f}", f"{308 * MASS[iso] / NA / (V[k].mean() * 1e-24):.5f}"])
# liquid TRPMD spectra (4 Dec 2026): liqspec.py output, <M6RUNS>/../liqspec/spec_trliq_<start>_<iso>.npz -> one file per isotopologue
for iso in "HD":
    zs = [np.load(p) for p in sorted(glob.glob(f"{R}/../liqspec/spec_trliq_[AB]_{iso}.npz"))]
    if not zs: continue
    np.savez(f"{O}/spec_liq_trpmd_{iso}_P16.npz", w_cm=zs[0]["w_cm"], w_vdos_cm=zs[0]["w_vdos_cm"],
             ir_self=np.stack([z["ir_self"] for z in zs]), ir_tot=np.stack([z["ir_tot"] for z in zs]),
             ir_mol=np.concatenate([z["ir_mol"] for z in zs]).astype(np.float32), vdos_H=np.stack([z["vdos_H"] for z in zs]),
             runs=np.array([str(z["run"]) for z in zs]), length_ps=np.array([float(z["length_ps"]) for z in zs]),
             mu_mean_D=np.array([float(z["mu_mean_D"]) for z in zs]))
