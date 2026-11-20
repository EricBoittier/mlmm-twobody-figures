#!/usr/bin/env python
"""Aggregate the per-frame outputs of virial_hybrid.py into the tables of the virial package.
usage: aggregate_v2.py [--frames-dir DIR] [--out DIR]
Reads  frames_{aco,dcm}_frameNNN.json and bins_{aco,dcm}_frameNNN.npz ; writes
  terms_per_frame.csv, decomposition_table.csv, bins_R.csv, bins_r.csv, closure.json, key_numbers.json.
Sign convention used EVERYWHERE: delta = molecular - atomic (dP_mol_minus_at = P_mol - P_at, delta_dEds_mol_minus_at = dEds_mol - dEds_at);
P = -(dE/ds)/(3V) (+ kinetic), so delta_dEds and dP have opposite signs.  Units: dE/ds kcal/mol, P atm, bins per 0.5 A.
"""
import json, glob, csv, argparse, os
from pathlib import Path
import numpy as np

ATM = 68568.4; KB = 0.0019872041; T = 300.0
FIELDS = ["energy", "ml_internal", "ml_twobody", "mm_total", "wall", "mbd", "flat_bottom", "com_restraint"]
PROD = [("ml_internal", "ML monomer (internal / bonded)"), ("ml_twobody", "ML two-body (dimer, switched)"), ("mm_coulomb", "MM Coulomb (production weight)"),
        ("mm_lj", "MM LJ (production weight)"), ("cgenff_bonded", "CGenFF bonded (not in this Hamiltonian)"), ("wall_mbd_restraints", "wall / MBD / COM restraints (inactive)")]
VAR = [("coul_taper", "Coulomb, tapered 1 -> 0 over 6..cutoff (ML region exact)"), ("coul_ewald", "Coulomb, cross-molecule Ewald"),
       ("tail_ewald_minus_taper", "tail = Ewald - tapered"), ("tail_truncated_part", "  of which (1-w_taper) x bare MIC Coulomb, all pairs"),
       ("tail_remainder", "  of which periodic remainder (Ewald - bare MIC, all pairs)")]


def se(x): x = np.asarray(x, float); return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def get_term(r, key, mode):
    """-> (dEds, wR, pair) in kcal/mol for one frame, mode in {at, mol}"""
    if key == "ml_internal": d = r[f"L1.ml_internal.{mode}.dEds"]; return d, 0.0, d
    if key == "ml_twobody": d = r[f"L1.ml_twobody.{mode}.dEds"]; w = r["L1.ml_twobody.wpart_lambdaFD"]; return d, w, d - w
    if key == "mm_coulomb": k = f"L2.coul_prod.{mode}"; return r[k + ".dEds"], r[k + ".dEds_wR"], r[k + ".dEds_pair"]
    if key == "mm_lj": k = f"L2.lj_prod.{mode}"; return r[k + ".dEds"], r[k + ".dEds_wR"], r[k + ".dEds_pair"]
    if key == "cgenff_bonded": return 0.0, 0.0, 0.0
    if key == "wall_mbd_restraints":
        d = sum(r[f"L1.{f}.{mode}.dEds"] for f in ("wall", "mbd", "flat_bottom", "com_restraint")); return d, 0.0, d
    if key in ("coul_taper", "coul_ewald", "tail_ewald_minus_taper", "tail_truncated_part", "tail_remainder"):
        nm = {"coul_ewald": "coul_ewald"}.get(key, key); k = f"L2.{nm}.{mode}"
        d = r[k + ".dEds"]
        if key == "tail_ewald_minus_taper": return d, r[k + ".dEds_wR"], r[k + ".dEds_pair"]
        if key in ("tail_truncated_part", "tail_remainder"): return d, float("nan"), float("nan")
        return d, r[k + ".dEds_wR"], r[k + ".dEds_pair"]
    raise KeyError(key)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--frames-dir", default="out"); ap.add_argument("--out", default="agg"); ap.add_argument("--pairs-dir", default="out"); ap.add_argument("--traj-store", default=os.environ.get("TRAJ_STORE")); ap.add_argument("--thermo-store", default=os.environ.get("THERMO_STORE")); a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
    P = lambda dEds, V: -dEds / (3 * V) * ATM
    rows = []; closure = {}; keyn = {}; recs_by_mol = {}
    for mol in ("aco", "dcm"):
        recs = []
        for f1 in sorted(glob.glob(f"{a.frames_dir}/L1_{mol}_frame*.json")):
            r1 = json.load(open(f1)); r2 = json.load(open(f1.replace("/L1_", "/L2_"))); assert r1["frame"] == r2["frame"]
            recs.append({**r1, **r2})
        recs.sort(key=lambda r: r["frame"]); recs_by_mol[mol] = recs
        assert len(recs) == 20 or os.environ.get("ALLOW_PARTIAL"), (mol, len(recs))
        n = len(recs)
        # ----------------------------------------------------------- per-frame long table
        for r in recs:
            V = r["V"]; nmol = r["n_mol"]; nat = r["n_atoms"]
            base = dict(liquid=mol, frame=r["frame"], L_A=r["L"], V_A3=V)
            for grp, lst in (("production", PROD), ("variant_tail", VAR)):
                for key, label in lst:
                    da, wa, pa = get_term(r, key, "at"); dm, wm, pm = get_term(r, key, "mol")
                    rows.append(dict(base, group=grp, term=key, label=label.strip(), dEds_at_kcal=da, dEds_mol_kcal=dm, delta_dEds_mol_minus_at_kcal=dm - da,
                                     dEds_wR_kcal=wa, dEds_pair_at_kcal=pa, dEds_pair_mol_kcal=pm,
                                     P_at_atm=P(da, V), P_mol_atm=P(dm, V), dP_mol_minus_at_atm=P(dm, V) - P(da, V),
                                     P_wR_atm=P(wa, V), P_pair_at_atm=P(pa, V), P_pair_mol_atm=P(pm, V)))
            # handoff / taper weight term of the production Hamiltonian (ML two-body + MM Coulomb + MM LJ weight parts), mode independent
            w = sum(get_term(r, k, "at")[1] for k in ("ml_twobody", "mm_coulomb", "mm_lj"))
            da = sum(get_term(r, k, "at")[0] for k, _ in PROD); dm = sum(get_term(r, k, "mol")[0] for k, _ in PROD)
            rows.append(dict(base, group="production", term="handoff_taper_weight_total", label="handoff/taper weight term s'(R) R E_pair (ML 2-body + MM Coulomb + MM LJ)",
                             dEds_at_kcal=w, dEds_mol_kcal=w, delta_dEds_mol_minus_at_kcal=0.0, dEds_wR_kcal=w, dEds_pair_at_kcal=0.0, dEds_pair_mol_kcal=0.0,
                             P_at_atm=P(w, V), P_mol_atm=P(w, V), dP_mol_minus_at_atm=0.0, P_wR_atm=P(w, V), P_pair_at_atm=0.0, P_pair_mol_atm=0.0))
            rows.append(dict(base, group="production", term="potential_total", label="total potential (sum of production terms)", dEds_at_kcal=da, dEds_mol_kcal=dm,
                             delta_dEds_mol_minus_at_kcal=dm - da, P_at_atm=P(da, V), P_mol_atm=P(dm, V), dP_mol_minus_at_atm=P(dm, V) - P(da, V)))
            kT = KB * T; ka = nat * kT / V * ATM; km = nmol * kT / V * ATM
            rows.append(dict(base, group="kinetic", term="kinetic_equipartition", label="kinetic, equipartition at 300 K (NOT measured): atomic N_atoms kT/V, molecular N_mol kT/V",
                             P_at_atm=ka, P_mol_atm=km, dP_mol_minus_at_atm=km - ka))
            rows.append(dict(base, group="total", term="pressure_total", label="P = kinetic (equipartition) + potential virial",
                             P_at_atm=ka + P(da, V), P_mol_atm=km + P(dm, V), dP_mol_minus_at_atm=(km + P(dm, V)) - (ka + P(da, V))))
        # ----------------------------------------------------------- closure
        c = {}
        Vs = np.array([r["V"] for r in recs])
        def mx(f): return float(np.max([abs(f(r)) for r in recs]))
        for mode in ("at", "mol"):
            scale = lambda r: max(abs(r[f"L1.{f}.{mode}.dEds"]) for f in FIELDS)
            c[f"sum_of_L1_terms_minus_total_{mode}_max_abs_kcal"] = mx(lambda r: sum(r[f"L1.{f}.{mode}.dEds"] for f in FIELDS[1:]) - r[f"L1.energy.{mode}.dEds"])
            c[f"sum_of_L1_terms_minus_total_{mode}_max_rel"] = float(np.max([abs(sum(r[f"L1.{f}.{mode}.dEds"] for f in FIELDS[1:]) - r[f"L1.energy.{mode}.dEds"]) / scale(r) for r in recs]))
            c[f"sum_of_final_terms_minus_total_{mode}_max_abs_kcal"] = mx(lambda r: sum(get_term(r, k, mode)[0] for k, _ in PROD) - r[f"L1.energy.{mode}.dEds"])
            c[f"sum_of_final_terms_minus_total_{mode}_max_rel"] = float(np.max([abs(sum(get_term(r, k, mode)[0] for k, _ in PROD) - r[f"L1.energy.{mode}.dEds"]) / abs(r[f"L1.energy.{mode}.dEds"]) for r in recs]))
            c[f"autodiff_vs_central_FD_{mode}_max_abs_kcal"] = mx(lambda r: max(abs(r[f"L1.{f}.{mode}.dEds"] - r[f"L1.{f}.{mode}.dEds_fd"]) for f in FIELDS))
            c[f"autodiff_vs_central_FD_{mode}_total_max_rel"] = float(np.max([abs(r[f"L1.energy.{mode}.dEds"] - r[f"L1.energy.{mode}.dEds_fd"]) / abs(r[f"L1.energy.{mode}.dEds"]) for r in recs]))
            c[f"autodiff_vs_central_FD_{mode}_total_max_abs_atm"] = float(np.max([abs(P(r[f"L1.energy.{mode}.dEds"] - r[f"L1.energy.{mode}.dEds_fd"], r["V"])) for r in recs]))
            for key, tag in (("total", "energy"), ("ml_internal", "ml_internal"), ("ml_twobody", "ml_twobody"), ("mm_total", "mm_total")):
                ref = "sum_xF_neg" if mode == "at" else "sum_cF_neg"
                c[f"explicit_force_route_{mode}_{key}_max_abs_kcal"] = mx(lambda r: r[f"L1.F.{key}.{ref}"] - r[f"L1.{tag}.{mode}.dEds_pos"])
            c[f"mm_own_kernel_vs_production_dEds_{mode}_max_abs_kcal"] = mx(lambda r: r[f"L2.coul_prod.{mode}.dEds"] + r[f"L2.lj_prod.{mode}.dEds"] - r[f"L1.mm_total.{mode}.dEds"])
            c[f"mm_own_kernel_vs_production_dEds_{mode}_max_rel"] = float(np.max([abs(r[f"L2.coul_prod.{mode}.dEds"] + r[f"L2.lj_prod.{mode}.dEds"] - r[f"L1.mm_total.{mode}.dEds"]) / abs(r[f"L1.mm_total.{mode}.dEds"]) for r in recs]))
        c["ml_internal_molecular_strain_max_abs_kcal"] = mx(lambda r: r["L1.ml_internal.mol.dEds"])
        for key, tag in (("total", "energy"), ("ml_internal", "ml_internal"), ("ml_twobody", "ml_twobody"), ("mm_total", "mm_total")):
            c[f"at_minus_mol_equals_minus_sum_uF_{key}_max_abs_kcal"] = mx(lambda r: (r[f"L1.{tag}.at.dEds"] - r[f"L1.{tag}.mol.dEds"]) - r[f"L1.F.{key}.sum_uF_neg"])
        c["mm_own_kernel_vs_production_energy_max_abs_kcal"] = mx(lambda r: r["L2.coul_prod.at.E"] + r["L2.lj_prod.at.E"] - r["L1.E0_kcal"][3])
        c["w_part_identical_in_both_modes_max_abs_kcal"] = max(mx(lambda r, t=t: r[f"L2.{t}.at.dEds_wR"] - r[f"L2.{t}.mol.dEds_wR"]) for t in ("coul_prod", "lj_prod", "coul_taper"))
        c["ml_twobody_wpart_lambda_step_1e-4_vs_5e-4_max_abs_kcal"] = mx(lambda r: r["L1.ml_twobody.wpart_lambdaFD"] - r["L1.ml_twobody.wpart_lambdaFD_h5e-4"])
        c["ml_twobody_wpart_max_rel_step_diff"] = float(np.max([abs(r["L1.ml_twobody.wpart_lambdaFD"] - r["L1.ml_twobody.wpart_lambdaFD_h5e-4"]) / abs(r["L1.ml_twobody.wpart_lambdaFD"]) for r in recs]))
        c["mm_weight_part_lambdaFD_response_of_production_mm_E_max_abs"] = mx(lambda r: r["L1.mm_total.wpart_lambdaFD"])
        c["n_active_dimers_max"] = int(max(r["L1.n_active_dimers"] for r in recs))
        # tail cross-check vs the older standalone reference (check_tail_vs_ref.json, acetone frame 60)
        if mol == "aco" and any(r["frame"] == 60 for r in recs):
            r60 = [r for r in recs if r["frame"] == 60][0]
            c["tail_frame60_dP_atomic_atm"] = P(r60["L2.tail_ewald_minus_taper.at.dEds"], r60["V"]); c["tail_frame60_dP_molecular_atm"] = P(r60["L2.tail_ewald_minus_taper.mol.dEds"], r60["V"])
            c["tail_frame60_dE_kcal"] = r60["L2.tail_ewald_minus_taper.at.E"]
        # equilibrium virial-theorem check
        d = [x for x in rows if x["liquid"] == mol]
        def arr(term, col): return np.array([x[col] for x in d if x["term"] == term])
        c["mean_P_total_atomic_atm"] = float(arr("pressure_total", "P_at_atm").mean()); c["se_P_total_atomic_atm"] = se(arr("pressure_total", "P_at_atm"))
        c["mean_P_total_molecular_atm"] = float(arr("pressure_total", "P_mol_atm").mean()); c["se_P_total_molecular_atm"] = se(arr("pressure_total", "P_mol_atm"))
        dpv = arr("potential_total", "dP_mol_minus_at_atm"); dpk = arr("kinetic_equipartition", "dP_mol_minus_at_atm")
        c["virial_theorem_sum_dP_potential_mol_minus_at_atm"] = float(dpv.mean()); c["virial_theorem_sum_dP_potential_se_atm"] = se(dpv)
        c["virial_theorem_expected_minus_dP_kinetic_atm"] = float(-dpk.mean())
        closure[mol] = c
    # ----------------------------------------------------------- cross-check with the DYNA log of the production NpT runs (VIRI, PRESSI, kinetic energy at the same time stamp)
    xc = []
    if a.traj_store and a.thermo_store:
        for mol in ("aco", "dcm"):
            th = np.load(Path(a.thermo_store) / f"{mol}_npt_36A.npz"); tr = np.load(Path(a.traj_store) / f"{mol}_npt_36A.npz")
            for r in [x for x in rows if x["liquid"] == mol and x["term"] == "potential_total"]:
                f = r["frame"]; k = int(np.argmin(abs(th["t_ps"] - tr["t_ps"][f]))); V = r["V_A3"]
                nat = [x for x in rows if x["liquid"] == mol and x["frame"] == f and x["term"] == "kinetic_equipartition"][0]
                Pk = 2 * float(th["Ekin"][k]) / (3 * V) * ATM
                l1 = [q for q in recs_by_mol[mol] if q["frame"] == f][0]; E_rec = l1["L1.E0_kcal"][0]; g_rec = l1["L1.n_atoms_force_rms"] * 23.060547830619026
                xc.append(dict(liquid=mol, frame=f, t_ps=float(tr["t_ps"][f]), t_ps_log=float(th["t_ps"][k]), V_A3=V, V_log_A3=float(th["V"][k]), T_log_K=float(th["T"][k]), Ekin_log_kcal=float(th["Ekin"][k]),
                               E_recomputed_kcal=E_rec, USER_log_kcal=float(th["USER"][k]), dE_recomputed_minus_log_kcal=E_rec - float(th["USER"][k]),
                               GRMS_recomputed=g_rec, GRMS_log=float(th["GRMS"][k]), dGRMS_recomputed_minus_log=g_rec - float(th["GRMS"][k]), same_state_dE_below_0p01=int(abs(E_rec - float(th["USER"][k])) < 0.01),
                               dEds_at_recomputed_kcal=r["dEds_at_kcal"], minus3VIRI_log_kcal=-3 * float(th["VIRI"][k]), diff_kcal=r["dEds_at_kcal"] + 3 * float(th["VIRI"][k]),
                               PRESSI_log_atm=float(th["PRESSI"][k]), P_kin_atomic_from_log_Ekin_atm=Pk, P_at_recomputed_with_log_kinetic_atm=r["P_at_atm"] + Pk,
                               P_diff_recomputed_minus_PRESSI_atm=r["P_at_atm"] + Pk - float(th["PRESSI"][k])))
                rows.append(dict(liquid=mol, frame=f, L_A=r["L_A"], V_A3=V, group="kinetic", term="kinetic_atomic_from_log_Ekin", label="atomic kinetic 2K/(3V) from the logged DYNA kinetic energy at the frame time (centroid kinetic energy is NOT in the log)", P_at_atm=Pk))
        with open(out / "logged_virial_crosscheck.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(xc[0])); w.writeheader()
            for x in xc: w.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in x.items()})
        for mol in ("aco", "dcm"):
            d = [x for x in xc if x["liquid"] == mol]; df = np.array([x["diff_kcal"] for x in d]); closure[mol]["logged_VIRI_crosscheck_mean_diff_kcal"] = float(df.mean()); closure[mol]["logged_VIRI_crosscheck_max_abs_diff_kcal"] = float(np.abs(df).max())
            closure[mol]["logged_VIRI_crosscheck_median_abs_diff_kcal"] = float(np.median(np.abs(df))); closure[mol]["logged_VIRI_crosscheck_n_frames_within_0.05_kcal"] = int((np.abs(df) < 0.05).sum())
            ss = [x for x in d if x["same_state_dE_below_0p01"]]; dfs = np.array([x["diff_kcal"] for x in ss])
            closure[mol]["logged_cross_n_frames_same_state_energy_within_0.01_kcal"] = len(ss)
            closure[mol]["logged_cross_energy_max_abs_dE_kcal_same_state"] = float(max(abs(x["dE_recomputed_minus_log_kcal"]) for x in ss)); closure[mol]["logged_cross_energy_max_abs_dE_kcal_all"] = float(max(abs(x["dE_recomputed_minus_log_kcal"]) for x in d))
            closure[mol]["logged_cross_grms_max_abs_d_same_state"] = float(max(abs(x["dGRMS_recomputed_minus_log"]) for x in ss)); closure[mol]["logged_cross_grms_max_abs_d_all"] = float(max(abs(x["dGRMS_recomputed_minus_log"]) for x in d))
            closure[mol]["logged_cross_virial_diff_same_state_mean_kcal"] = float(dfs.mean()); closure[mol]["logged_cross_virial_diff_same_state_sd_kcal"] = float(dfs.std(ddof=1)); closure[mol]["logged_cross_virial_diff_same_state_median_kcal"] = float(np.median(dfs))
            closure[mol]["logged_cross_PRESSI_diff_same_state_mean_atm"] = float(np.mean([x["P_diff_recomputed_minus_PRESSI_atm"] for x in ss]))
            closure[mol]["logged_cross_mean_PRESSI_log_same_state_atm"] = float(np.mean([x["PRESSI_log_atm"] for x in ss])); closure[mol]["logged_cross_se_PRESSI_log_same_state_atm"] = se([x["PRESSI_log_atm"] for x in ss])
            closure[mol]["logged_cross_mean_P_at_recomputed_with_log_kinetic_same_state_atm"] = float(np.mean([x["P_at_recomputed_with_log_kinetic_atm"] for x in ss])); closure[mol]["logged_cross_se_P_at_recomputed_with_log_kinetic_same_state_atm"] = se([x["P_at_recomputed_with_log_kinetic_atm"] for x in ss])
            closure[mol]["box_V_first_frame_A3"] = float(d[0]["V_A3"]); closure[mol]["box_V_last_frame_A3"] = float(d[-1]["V_A3"]); closure[mol]["box_V_min_A3"] = float(min(x["V_A3"] for x in d)); closure[mol]["box_V_max_A3"] = float(max(x["V_A3"] for x in d))
            pd_ = np.array([x["P_diff_recomputed_minus_PRESSI_atm"] for x in d]); closure[mol]["logged_PRESSI_crosscheck_mean_diff_atm"] = float(pd_.mean()); closure[mol]["logged_PRESSI_crosscheck_sd_diff_atm"] = float(pd_.std(ddof=1))
            closure[mol]["measured_atomic_kinetic_mean_atm"] = float(np.mean([x["P_kin_atomic_from_log_Ekin_atm"] for x in d])); closure[mol]["mean_T_log_K"] = float(np.mean([x["T_log_K"] for x in d]))
            closure[mol]["mean_PRESSI_log_atm"] = float(np.mean([x["PRESSI_log_atm"] for x in d])); closure[mol]["se_PRESSI_log_atm"] = se([x["PRESSI_log_atm"] for x in d])
    # ----------------------------------------------------------- decomposition table (mean +- SE over the 20 frames)
    num = ["dEds_at_kcal", "dEds_mol_kcal", "delta_dEds_mol_minus_at_kcal", "dEds_wR_kcal", "dEds_pair_at_kcal", "dEds_pair_mol_kcal",
           "P_at_atm", "P_mol_atm", "dP_mol_minus_at_atm", "P_wR_atm", "P_pair_at_atm", "P_pair_mol_atm"]
    with open(out / "terms_per_frame.csv", "w", newline="") as f:
        cols = ["liquid", "frame", "L_A", "V_A3", "group", "term", "label"] + num
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows: w.writerow({k: (f"{r[k]:.6g}" if isinstance(r.get(k), float) else r.get(k, "")) for k in cols})
    summ = []
    seen = []
    for r in rows:
        if (r["liquid"], r["term"]) not in seen: seen.append((r["liquid"], r["term"]))
    for mol, term in seen:
        d = [r for r in rows if r["liquid"] == mol and r["term"] == term]
        s = dict(liquid=mol, group=d[0]["group"], term=term, label=d[0]["label"], n_frames=len(d))
        for k in num:
            v = np.array([x.get(k, np.nan) for x in d], float)
            s[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan"); s["SE_" + k] = se(v) if np.isfinite(v).all() else float("nan")
        summ.append(s)
    with open(out / "decomposition_table.csv", "w", newline="") as f:
        cols = ["liquid", "group", "term", "label", "n_frames"] + sum([[k, "SE_" + k] for k in num], [])
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for s in summ: w.writerow({k: (f"{s[k]:.6g}" if isinstance(s[k], float) else s[k]) for k in cols})
    # ----------------------------------------------------------- bins
    Rrows = []; rrows = []
    for mol in ("aco", "dcm"):
        have = {x["frame"] for x in rows if x["liquid"] == mol}
        bf = [f for f in sorted(glob.glob(f"{a.frames_dir}/bins_{mol}_frame*.npz")) if int(f[-7:-4]) in have]; B = [np.load(f) for f in bf]
        Vm = np.mean([r["V_A3"] for r in rows if r["liquid"] == mol and r["term"] == "potential_total"])
        Re, re_ = B[0]["R_edges"], B[0]["r_edges"]
        names = sorted({k.rsplit(".", 3)[0] for k in B[0].files if k.count(".") >= 3})
        for nm in names:
            for mode in ("at", "mol"):
                for part in ("total", "w", "pair", "E"):
                    k = f"{nm}.{mode}.R.{part}"
                    if k not in B[0].files: continue
                    A = np.stack([b[k] for b in B]);
                    for i in range(len(Re) - 1):
                        Rrows.append(dict(liquid=mol, term=nm, mode=mode, quantity=("dEds_" + part) if part != "E" else "E", R_lo_A=Re[i], R_hi_A=Re[i + 1],
                                          mean_kcal=A[:, i].mean(), SE_kcal=se(A[:, i]), cum_mean_kcal=A[:, :i + 1].sum(1).mean(),
                                          P_atm_from_mean=-A[:, i].mean() / (3 * Vm) * ATM if part != "E" else float("nan")))
                for part in ("pair", "E"):
                    k = f"{nm}.{mode}.r.{part}"
                    if k not in B[0].files: continue
                    A = np.stack([b[k] for b in B])
                    for i in range(len(re_) - 1):
                        rrows.append(dict(liquid=mol, term=nm, mode=mode, quantity=("dEds_pair_part" if part == "pair" else "E"), r_lo_A=re_[i], r_hi_A=re_[i + 1],
                                          mean_kcal=A[:, i].mean(), SE_kcal=se(A[:, i]), cum_mean_kcal=A[:, :i + 1].sum(1).mean()))
    for fn, rr in (("bins_R.csv", Rrows), ("bins_r.csv", rrows)):
        with open(out / fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader()
            for r in rr: w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    # ----------------------------------------------------------- per molecule-pair table (all 20 frames, float32)
    for mol in ("aco", "dcm"):
        pf = sorted(glob.glob(f"{a.pairs_dir}/pairs_{mol}_frame*.npz"))
        if not pf: continue
        Z = [np.load(f) for f in pf]; keys = [k for k in Z[0].files if not k.endswith(".mol.w")]      # w part is identical in both modes: stored once (.at.w)
        merged = {k: np.concatenate([z[k] for z in Z]) for k in keys}
        for k in keys:      # zero the 10 low mantissa bits of the float32 values (relative precision 1.2e-4, R kept exact) so the table compresses (size budget)
            if merged[k].dtype == np.float32 and k != "R": u = merged[k].copy().view(np.uint32); u &= np.uint32(0xFFFFFC00); merged[k] = u.view(np.float32)
        merged["frame"] = np.concatenate([np.full(len(z["R"]), int(f[-7:-4]), dtype=np.int16) for z, f in zip(Z, pf)])
        np.savez_compressed(out / f"pairs_{mol}.npz", **merged)
    json.dump(closure, open(out / "closure.json", "w"), indent=1)
    # key numbers
    for s in summ:
        if s["term"] in ("mm_coulomb", "mm_lj", "coul_taper", "coul_ewald", "tail_ewald_minus_taper", "ml_internal", "ml_twobody", "potential_total", "kinetic_equipartition", "pressure_total", "handoff_taper_weight_total", "tail_truncated_part", "tail_remainder"):
            keyn[f"{s['liquid']}.{s['term']}"] = {k: s[k] for k in ["dEds_at_kcal", "SE_dEds_at_kcal", "dEds_mol_kcal", "SE_dEds_mol_kcal", "delta_dEds_mol_minus_at_kcal", "SE_delta_dEds_mol_minus_at_kcal",
                                                                   "P_at_atm", "SE_P_at_atm", "P_mol_atm", "SE_P_mol_atm", "dP_mol_minus_at_atm", "SE_dP_mol_minus_at_atm"]}
    json.dump(keyn, open(out / "key_numbers.json", "w"), indent=1)
    print(json.dumps(closure, indent=1))
    for s in summ:
        print(f"{s['liquid']} {s['term']:28s} dEds at {s['dEds_at_kcal']:10.2f} mol {s['dEds_mol_kcal']:10.2f} | P_at {s['P_at_atm']:9.1f}+-{s['SE_P_at_atm']:.1f} P_mol {s['P_mol_atm']:9.1f}+-{s['SE_P_mol_atm']:.1f} dP(mol-at) {s['dP_mol_minus_at_atm']:9.1f}+-{s['SE_dP_mol_minus_at_atm']:.1f}  wR {s['P_wR_atm']:9.1f}")


if __name__ == "__main__":
    main()
