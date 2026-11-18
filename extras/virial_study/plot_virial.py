#!/usr/bin/env python
"""Figures of the virial study (atomic vs molecular strain derivative of the ML/MM hybrid energy), drawn ONLY from the saved tables in data/.
usage: python plot_virial.py [--to-package]    -> out/virial_{a,b,b2,c,d}_*.{pdf,png}   (--to-package also writes figures/ next to this script)
Sign convention everywhere: delta = molecular - atomic. delta_dEds = dEds_mol - dEds_at ; dP = P_mol - P_at ; P = -(dE/ds)/(3V) (+ kinetic), so delta_dEds and dP have opposite signs.
The NpT engines (CHARMM CPT, JAX-MD) feel the ATOMIC strain derivative.
"""
import sys, os, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ATM = 68568.4
OUT = HERE.parent.parent / "out" if (HERE.parent.parent / "reproduce_all.py").exists() else HERE / "out"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 7, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "figure.dpi": 130})
C_AT, C_MOL, C_W, C_GREY = "#0072B2", "#D55E00", "#6b6b6b", "#bdbdbd"      # Okabe-Ito blue / vermillion
LIQ = {"aco": "acetone (379 molecules)", "dcm": "DCM (439 molecules)"}
CUT = {"aco": 10.5, "dcm": 11.0}      # taper end (6.0 + mm_switch_width 4.5 / 5.0)
HANDOFF = (4.5, 6.0)


def read(fn):
    with open(DATA / fn) as f: return list(csv.DictReader(f))


def tab():
    d = {}
    for r in read("decomposition_table.csv"):
        d[(r["liquid"], r["term"])] = {k: (float(v) if k not in ("liquid", "group", "term", "label") and v not in ("", "nan") else (np.nan if k not in ("liquid", "group", "term", "label") else v)) for k, v in r.items()}
    return d


def meanV(T, liq): return float(np.mean([float(r["V_A3"]) for r in read("terms_per_frame.csv") if r["liquid"] == liq and r["term"] == "potential_total"]))


def letter(ax, s): ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def save(fig, name, to_pkg):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
        if to_pkg:
            (HERE / "figures").mkdir(exist_ok=True); fig.savefig(HERE / "figures" / f"{name}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def twin_P(ax, V):
    """right axis: dP = -(delta dE/ds)/(3V) in atm for a left axis in kcal/mol (opposite sign!)"""
    f = lambda x: -x / (3 * V) * ATM; g = lambda p: -p * 3 * V / ATM
    sec = ax.secondary_yaxis("right", functions=(f, g)); sec.spines["right"].set_visible(True); return sec


# ------------------------------------------------------------------------------------------------------------------------------ (a)
def fig_a(T, to_pkg):
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.9))
    main = [("coul_taper", "Coulomb\ntapered*"), ("tail_ewald_minus_taper", "tail*\n(Ewald-\ntaper)"), ("mm_coulomb", "Coulomb\nprod. wt"), ("mm_lj", "LJ\nprod. wt"), ("MM_NET", "Coul+LJ\nnet (prod)")]
    zoom = [("tail_ewald_minus_taper", "tail"), ("tail_truncated_part", "(1-w)\nbare MIC"), ("tail_remainder", "periodic\nremainder")]
    rows_all = read("terms_per_frame.csv")
    def get(liq, k):
        if k == "MM_NET":
            rows = [r for r in rows_all if r["liquid"] == liq and r["term"] in ("mm_coulomb", "mm_lj")]
            fr = sorted({int(r["frame"]) for r in rows}); s_ = [sum(float(r["delta_dEds_mol_minus_at_kcal"]) for r in rows if int(r["frame"]) == f) for f in fr]
            return float(np.mean(s_)), float(np.std(s_, ddof=1) / np.sqrt(len(s_)))
        return T[(liq, k)]["delta_dEds_mol_minus_at_kcal"], T[(liq, k)]["SE_delta_dEds_mol_minus_at_kcal"]
    for ax, liq, lab in zip(axs, ("aco", "dcm"), "ab"):
        V = meanV(T, liq); xs = np.arange(len(main)); vals, errs = zip(*[get(liq, k) for k, _ in main])
        cols = [C_GREY, C_GREY, C_MOL, C_MOL, "#222222"]
        ax.bar(xs, vals, 0.7, yerr=errs, color=cols, edgecolor="k", linewidth=0.5, error_kw=dict(lw=0.7, capsize=1.5))
        span = max(max(vals), 0) - min(min(vals), 0)
        for x, v in zip(xs, vals):
            dP = -v / (3 * V) * ATM
            ax.text(x, v + (0.015 if v >= 0 else -0.015) * span, f"{v:+.0f}\n({dP:+.0f} atm)" if abs(v) > 20 else f"{v:+.1f}\n({dP:+.1f} atm)", ha="center", va="bottom" if v >= 0 else "top", fontsize=5.5)
        ax.axhline(0, color="k", lw=0.5); ax.set_xticks(xs); ax.set_xticklabels([c[1] for c in main], fontsize=6)
        ax.set_ylabel(r"$\Delta(\mathrm{d}E/\mathrm{d}s)$ = molecular $-$ atomic  (kcal/mol)")
        lo, hi = min(list(vals) + [0]), max(list(vals) + [0]); ax.set_ylim(lo - 0.22 * span, hi + 0.55 * span)
        twin_P(ax, V).set_ylabel(r"equivalent $\Delta P = P_{mol}-P_{at}$ (atm; opposite sign)")
        ax.set_title(LIQ[liq], fontsize=7.5, loc="left", pad=14); letter(ax, lab)
        ax.axvspan(1.5, 4.5, color="#fff2e0", zorder=0, lw=0)
        ax.text(3.0, ax.get_ylim()[0] + 0.01 * span, "production Hamiltonian", ha="center", va="bottom", fontsize=5.6, color="#8a4b00")
        ax.text(0.5, ax.get_ylim()[0] + 0.01 * span, "what-if tail variants", ha="center", va="bottom", fontsize=5.6, color="#555555")
        ins = ax.inset_axes([0.56, 0.66, 0.42, 0.30]); zx = np.arange(len(zoom)); zv, ze = zip(*[get(liq, k) for k, _ in zoom])
        ins.bar(zx, zv, 0.7, yerr=ze, color=[C_GREY, "#dddddd", "#eeeeee"], edgecolor="k", linewidth=0.4, hatch="///", error_kw=dict(lw=0.6, capsize=1))
        ins.axhline(0, color="k", lw=0.4); ins.set_xticks(zx); ins.set_xticklabels([z[1] for z in zoom], fontsize=4.8); ins.tick_params(labelsize=5, length=2)
        ins.set_title("zoom: the tail and its pieces", fontsize=5.4, pad=1)
        for x, v in zip(zx, zv): ins.text(x, v, f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=4.8)
        zl, zh = min(list(zv) + [0]), max(list(zv) + [0]); zs = zh - zl; ins.set_ylim(zl - 0.35 * zs, zh + 0.35 * zs)
    fig.suptitle("Where the atomic-vs-molecular gap sits, mean $\\pm$ SE of 20 NpT frames. * = what-if tail variants (a different Hamiltonian, not what the engines run)", fontsize=6.6, y=1.0)
    fig.tight_layout(); save(fig, "virial_a_delta_terms", to_pkg)


# ------------------------------------------------------------------------------------------------------------------------------ (b)
def bins(fn, liq, term, mode, qty):
    rows = [r for r in read(fn) if r["liquid"] == liq and r["term"] == term and r["mode"] == mode and r["quantity"] == qty]
    lo = np.array([float(r.get("R_lo_A", r.get("r_lo_A"))) for r in rows]); hi = np.array([float(r.get("R_hi_A", r.get("r_hi_A"))) for r in rows])
    return lo, hi, np.array([float(r["mean_kcal"]) for r in rows]), np.array([float(r["SE_kcal"]) for r in rows])


def fig_b(T, to_pkg, kind):
    """kind 'R': molecular-pair (centroid distance) bins, full contribution; kind 'r': atom-atom distance bins, pair (1/r) part only"""
    panels = [("coul_taper", "Coulomb, tapered"), ("tail", "tail: (1-w) bare Coulomb\n(Ewald - taper, pairwise part)"), ("coul_prod", "Coulomb, production weight"), ("lj_prod", "LJ, production weight")]
    fig, axs = plt.subplots(2, 4, figsize=(7.8, 4.6))
    fn = "bins_R.csv" if kind == "R" else "bins_r.csv"; qty = "dEds_total" if kind == "R" else "dEds_pair_part"
    xmax = {"R": 20.0, "r": 20.0}[kind]
    cache = {}
    def get(liq, term, mode):
        if term == "tail":
            if kind == "R":
                lo, hi, m, s = bins(fn, liq, "tail_truncated_part", mode, "dEds_total"); return lo, hi, m, s
            lo, hi, mb, sb = bins(fn, liq, "coul_bare_allpairs", mode, "dEds_pair_part"); _, _, mt, st = bins(fn, liq, "coul_taper", mode, "dEds_pair_part")
            return lo, hi, mb - mt, np.hypot(sb, st)
        return bins(fn, liq, term, mode, qty)
    for i, liq in enumerate(("aco", "dcm")):
        for j, (term, title) in enumerate(panels):
            ax = axs[i, j]
            for mode, col, lab in (("at", C_AT, "atomic"), ("mol", C_MOL, "molecular")):
                lo, hi, m, s_ = get(liq, term, mode); c = 0.5 * (lo + hi)
                off = -0.09 if mode == "at" else 0.09
                ax.bar(c + off, m, 0.18, color=col, alpha=0.85, lw=0)
                ax.plot(hi, np.cumsum(m), color=col, lw=1.2, ls="-" if mode == "at" else "--")
                ax.text(0.97, 0.97 - (0.11 if mode == "mol" else 0), f"{lab} {np.sum(m):+.0f}", color=col, transform=ax.transAxes, ha="right", va="top", fontsize=5.6, fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8))
            ax.axvspan(*HANDOFF, color="#e6e6e6", zorder=0, lw=0); ax.axvline(CUT[liq], color="k", lw=0.6, ls=":")      # centroid-R landmarks (shown on the r axis for orientation only)
            ax.set_xlim(0, 20 if kind == "R" else 16); ax.axhline(0, color="k", lw=0.4)
            if i == 0: ax.set_title(title, fontsize=6.4)
            if i == 1: ax.set_xlabel(("centroid distance $R_{ab}$ (Å)" if kind == "R" else "atom-atom distance $r$ (Å)"))
            if j == 0: ax.set_ylabel(f"{liq.upper()}  dE/ds (kcal/mol)\nbars: per 0.5 Å bin\nlines: cumulative")
            ax.tick_params(labelsize=6)
            if term == "tail" and kind == "R":
                dd = {r["term"]: r for r in read("decomposition_table.csv") if r["liquid"] == liq}
                ax.text(0.97, 0.04, f"periodic remainder (not binned):\natomic {float(dd['tail_remainder']['dEds_at_kcal']):+.1f}, molecular {float(dd['tail_remainder']['dEds_mol_kcal']):+.1f}", transform=ax.transAxes, ha="right", fontsize=5.0)
    fig.legend(handles=[Line2D([], [], color=C_AT, lw=4, label="atomic"), Line2D([], [], color=C_MOL, lw=4, label="molecular"), Line2D([], [], color="k", lw=1, label="cumulative (atomic)"),
                        Line2D([], [], color="k", lw=1, ls="--", label="cumulative (molecular)"), Patch(fc="#e6e6e6", label="hand-off 4.5-6 Å (centroid R)"), Line2D([], [], color="k", ls=":", lw=0.8, label="taper end 10.5 (ACO) / 11 (DCM) Å (centroid R)")],
               loc="upper center", fontsize=5.6, bbox_to_anchor=(0.5, 0.972), ncol=6, frameon=False, columnspacing=1.0, handlelength=1.6)
    ttl = ("per molecule pair, binned by centroid distance $R_{ab}$ (weight part + pair part); numbers = sum of bins (kcal/mol)" if kind == "R" else
           "pair ($1/r$, atom-atom) part only, binned by atom-atom distance $r$; the weight part $s'(R)R\\,E_{pair}$ lives in the $R$-binned figure")
    fig.suptitle(f"dE/ds contributions, mean of 20 frames ({ttl})", fontsize=6.6, y=1.02)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.84, bottom=0.09, wspace=0.42, hspace=0.25); save(fig, "virial_b_distance_resolved_R" if kind == "R" else "virial_b2_distance_resolved_atom_r", to_pkg)


# ------------------------------------------------------------------------------------------------------------------------------ (c)
def fig_c(T, to_pkg):
    terms = [("ml_twobody", "ML\n2-body"), ("mm_coulomb", "MM\nCoul."), ("mm_lj", "MM\nLJ"), ("handoff_taper_weight_total", "weight\ntotal"),
             ("coul_taper", "Coul.\ntaper*"), ("tail_ewald_minus_taper", "tail*")]
    fig, axs = plt.subplots(1, 2, figsize=(7.8, 3.9))
    for ax, liq, lab in zip(axs, ("aco", "dcm"), "ab"):
        V = meanV(T, liq); x = np.arange(len(terms)); wd = 0.26
        for k, (off, col, key, nm) in enumerate([(-wd, C_W, "dEds_wR_kcal", "weight part $s'(R)\\,R\\,E_{pair}$ (same in both)"), (0, C_AT, "dEds_pair_at_kcal", "pair part, atomic: $s\\sum r\\,v'$"),
                                                 (wd, C_MOL, "dEds_pair_mol_kcal", "pair part, molecular: $s\\sum v'\\,(\\vec r\\cdot\\vec R)/r$")]):
            v = [T[(liq, t)][key] for t, _ in terms]; e = [T[(liq, t)]["SE_" + key] for t, _ in terms]
            ax.bar(x + off, v, wd, yerr=e, color=col, lw=0, error_kw=dict(lw=0.6, capsize=1), label=nm)
        ax.axhline(0, color="k", lw=0.5); ax.set_xticks(x); ax.set_xticklabels([t[1] for t in terms], fontsize=6)
        ax.set_ylabel("dE/ds (kcal/mol)"); sec = ax.secondary_yaxis("right", functions=(lambda y: -y / (3 * V) * ATM, lambda p: -p * 3 * V / ATM)); sec.set_ylabel("contribution to P (atm)")
        ax.set_title(LIQ[liq], loc="left", fontsize=7.5); letter(ax, lab); ax.axvline(3.5, color="k", lw=0.4, ls=":")
    h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=6, bbox_to_anchor=(0.5, -0.01), frameon=False)
    fig.suptitle("Weight (hand-off/taper, centroid) part vs pair-potential part of dE/ds per term, mean $\\pm$ SE over 20 frames;  * = what-if tail variants (not in production H)", fontsize=6.8, y=1.0)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, "virial_c_wR_vs_pair", to_pkg)


# ------------------------------------------------------------------------------------------------------------------------------ (d)
def fig_d(T, to_pkg):
    prod = [("ml_internal", "ML monomer\n(internal/bonded)"), ("ml_twobody", "ML two-body"), ("mm_coulomb", "MM Coulomb"), ("mm_lj", "MM LJ"), ("cgenff_bonded", "CGenFF bonded\n(not in H)"),
            ("wall_mbd_restraints", "wall/MBD/restr.\n(inactive)"), ("potential_total", "potential virial\n(sum)"), ("kinetic_equipartition", "kinetic\n(equipartition,\nnot measured)"), ("pressure_total", "TOTAL P")]
    var = [("coul_taper", "Coulomb tapered*"), ("coul_ewald", "Coulomb Ewald*"), ("tail_ewald_minus_taper", "tail = Ewald-taper*")]
    fig, axs = plt.subplots(2, 2, figsize=(7.6, 5.4), gridspec_kw=dict(height_ratios=[len(prod), len(var) + 0.5]))
    for j, liq in enumerate(("aco", "dcm")):
        for i, (lst, sub) in enumerate(((prod, "production Hamiltonian: pressure budget"), (var, "what-if tail variants (change of H, NOT in the budget above)"))):
            ax = axs[i, j]; y = np.arange(len(lst))[::-1]; h = 0.36
            for off, col, key, nm in ((+h / 2, C_AT, "P_at", "atomic (what CPT / JAX-MD feel)"), (-h / 2, C_MOL, "P_mol", "molecular (centroid)")):
                v = np.array([T[(liq, t)][key + "_atm"] for t, _ in lst]); e = np.array([T[(liq, t)]["SE_" + key + "_atm"] for t, _ in lst])
                ec = ["k" if (key == "P_at") else "none" for _ in lst]
                bars = ax.barh(y + off, v, h, xerr=np.nan_to_num(e), color=col, lw=0.8 if key == "P_at" else 0, edgecolor="k", error_kw=dict(lw=0.6, capsize=1), label=nm)
                for b, (t, _) in zip(bars, lst):
                    if t == "kinetic_equipartition": b.set_hatch("///")
            ax.axvline(0, color="k", lw=0.5); ax.set_yticks(y); ax.set_yticklabels([t[1] for t in lst], fontsize=6)
            ax.set_title(f"{LIQ[liq]}: {sub}" if i == 0 else sub, fontsize=6.4, loc="left")
            if i == 1: ax.set_xlabel("pressure contribution (atm)")
            if i == 0:
                ax.axhline(y[-1] + 0.5, color="k", lw=0.5, ls=":"); ax.axhline(y[-3] + 0.5, color="k", lw=0.5, ls=":")
                kin = T[(liq, "kinetic_atomic_from_log_Ekin")]
                ax.errorbar([kin["P_at_atm"]], [y[-2] + h / 2], xerr=[kin["SE_P_at_atm"]], fmt="D", color="k", ms=3.2, mfc="w", lw=0.7, zorder=5)
    fig.legend(handles=[Patch(fc=C_AT, ec="k", lw=0.8, label="atomic strain (what CHARMM CPT / JAX-MD feel)"), Patch(fc=C_MOL, label="molecular (centroid) strain"), Patch(fc="w", ec="k", hatch="///", label="kinetic: equipartition 300 K (centroid kinetic not measurable)"),
                        Line2D([], [], marker="D", color="k", mfc="w", ls="", ms=3.2, label="atomic kinetic from logged DYNA kinetic energy")], loc="lower center", ncol=2, fontsize=6, bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.suptitle("Pressure budget per term (atm), mean $\\pm$ SE over 20 frames; P = kinetic $-$ (dE/ds)/(3V). Black-outlined blue (ATOMIC strain) = what CHARMM CPT and JAX-MD feel; $\\Delta P = P_{mol}-P_{at}$.", fontsize=6.4, y=1.0)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, "virial_d_pressure_budget", to_pkg)


# ------------------------------------------------------------------------------------------------------------------------------ (e) per molecule pair
def fig_e(T, to_pkg):
    """each point = one molecule pair (a,b) of one frame: pair-part gap (molecular - atomic) of dE/ds vs centroid distance; line = mean per 0.5 A bin"""
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True)
    for j, liq in enumerate(("aco", "dcm")):
        Z = np.load(DATA / f"pairs_{liq}.npz"); R = Z["R"].astype(float)
        for i, (term, tl) in enumerate((("coul_prod", "Coulomb, production weight"), ("lj_prod", "LJ, production weight"))):
            ax = axs[i, j]; gap = (Z[f"{term}.mol.pair"] - Z[f"{term}.at.pair"]).astype(float)       # weight part cancels in the difference
            k = rng.choice(len(R), size=min(len(R), 20000), replace=False)
            ax.scatter(R[k], gap[k], s=0.6, color="#555555", alpha=0.25, lw=0, rasterized=True)
            edges = np.arange(3.5, 12.01, 0.5); idx = np.digitize(R, edges) - 1; ok = (idx >= 0) & (idx < len(edges) - 1)
            m = np.array([gap[ok & (idx == q)].mean() if (ok & (idx == q)).any() else np.nan for q in range(len(edges) - 1)])
            ax.plot(0.5 * (edges[1:] + edges[:-1]), m, color=C_MOL, lw=1.3, label="mean per 0.5 Å bin")
            tot = gap.sum() / len(np.unique(Z["frame"]))
            ax.axhline(0, color="k", lw=0.4); ax.axvspan(*HANDOFF, color="#e6e6e6", zorder=0, lw=0); ax.axvline(CUT[liq], color="k", lw=0.6, ls=":")
            ax.set_xlim(3.5, 12); ax.set_title(f"{liq.upper()}: {tl}", fontsize=6.6, loc="left")
            lo_, hi_ = np.percentile(gap[ok], [0.3, 99.7]); pd_ = 0.25 * (hi_ - lo_); ax.set_ylim(min(lo_, 0) - pd_, max(hi_, 0) + pd_)
            ax.text(0.02, 0.04, f"sum over pairs = {tot:+.0f} kcal/mol per frame (mean of 20)", transform=ax.transAxes, ha="left", va="bottom", fontsize=5.8, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
            if j == 0: ax.set_ylabel("per-pair  $\\Delta$(dE/ds) = mol $-$ at\n(kcal/mol; weight part cancels)")
            if i == 1: ax.set_xlabel("centroid distance $R_{ab}$ (Å)")
    axs[0, 0].legend(fontsize=5.8, loc="upper right")
    fig.suptitle("Per molecule pair (all 20 frames pooled, 20 000 random pairs drawn): the atomic-vs-molecular gap of the pair-potential part", fontsize=6.6, y=1.0)
    fig.tight_layout(); save(fig, "virial_e_per_pair", to_pkg)


def main():
    to_pkg = "--to-package" in sys.argv
    T = tab()
    fig_a(T, to_pkg); fig_b(T, to_pkg, "R"); fig_b(T, to_pkg, "r"); fig_c(T, to_pkg); fig_d(T, to_pkg)
    if (DATA / "pairs_aco.npz").exists(): fig_e(T, to_pkg)
    print("wrote", sorted(p.name for p in OUT.glob("virial_*")))


if __name__ == "__main__":
    main()
