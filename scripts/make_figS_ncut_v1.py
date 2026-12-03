"""SI cutoff ablation (si:fig:ncut) of manuscript v1: out/figS_ncut_1d_v1.pdf (angle-minimised E_int of the DCM dimer scan vs R and its
error, cell 32/1/2, seed 0) and out/figS_ncut_bands_v1.pdf (liquid test-set E_int MAE per r_COM band, both cells).
Port of the figure part of analysis/ncut_ablation_2026-12-03/scripts/summarize.py (ncut_1d_f32l1t2, ncut_liquid_bands; the 2-D error maps
and the 32/2/2 1-D figure are not in the manuscript).  Data: data/figdata/v1_figS_ncut/ (extract/v1/figS_ncut_build_figdata.py).
Run: python scripts/make_figS_ncut_v1.py"""
import csv, os, sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from figstyle import ROLE, apply_scientific, assert_no_text_overlap  # noqa: E402

apply_scientific()
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6})
FD = REPO / "data/figdata/v1_figS_ncut"
OUT = REPO / "out"; OUT.mkdir(exist_ok=True)
COL = {"6.0": ROLE["mlmm"], "5.0": ROLE["lam"], "4.0": ROLE["q_ft3"]}

# Fig 1: angle-minimised E_int vs R (both axes) + error; cell 32/1/2, seed 0
c = "f32l1t2"
rows = list(csv.DictReader(open(FD / f"ncut_1d_{c}.csv")))
Q = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1]))
Rs = Q["R_A"]
curves = [("6.0 Å trained", "native", COL["6.0"], "-"), ("5.0 Å retrained", "rc5_retrained", COL["5.0"], "-"),
          ("4.0 Å retrained", "rc4_retrained", COL["4.0"], "-"), ("5.0 Å post-hoc (trunc.)", "trunc5", COL["5.0"], ":"),
          ("4.0 Å post-hoc (trunc.)", "trunc4", COL["4.0"], ":")]
for j, ax in enumerate("yz"):
    a0, a1 = axes[0, j], axes[1, j]
    ref = Q[f"{ax}_ref"]; mm = Q[f"{ax}_mm"]
    for a in (a0, a1):
        a.axvspan(4.5, 6.0, color=ROLE["panel_fill"], zorder=0, lw=0)
    a0.plot(Rs, ref, color=ROLE["ref"], lw=1.4, label="RI-MP2")
    a0.plot(Rs, mm, color=ROLE["cgenff"], lw=1.0, ls="--", label="CGenFF")
    for lab, vid, col, ls in curves:
        e = Q[f"{ax}_ml_{vid}"]
        a0.plot(Rs, e, color=col, ls=ls, lw=1.1, label=lab)
        a1.plot(Rs, e - ref, color=col, ls=ls, lw=1.1)
    a1.plot(Rs, mm - ref, color=ROLE["cgenff"], ls="--", lw=1.0)
    lows = [ref.min(), mm.min()] + [np.nanmin(Q[f"{ax}_ml_{vid}"]) for _, vid, _, ls_k in curves if ls_k == "-"]
    a0.set_ylim(min(lows) - 0.3, 1.0); a0.set_title(f"rotation about {ax}")
    a0.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, prune="lower")); a1.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, prune="upper"))
    a1.axhline(0, color=ROLE["ink2"], lw=0.5)
    a1.set_xlabel("centroid distance R / Å")
    a1.set_ylim(-1.6, 1.6)
axes[0, 0].set_ylabel("min$_\\theta$ $E_\\mathrm{int}$ / kcal mol$^{-1}$")
axes[1, 0].set_ylabel("error vs RI-MP2 / kcal mol$^{-1}$")
hs, ls_ = axes[0, 0].get_legend_handles_labels()
fig.legend(hs, ls_, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=(0, 0.09, 1, 1))
assert_no_text_overlap(fig)
fig.savefig(OUT / "figS_ncut_1d_v1.pdf"); plt.close(fig)

# Fig 2: liquid test-set E_int MAE per r_COM band
BANDS = ["<3.5", "3.5-4.5", "4.5-5.5", "5.5-6.5", "6.5-8", ">8"]
BR = list(csv.DictReader(open(FD / "ncut_liquid_bands.csv")))
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
for ax, c in zip(axes, ["f32l1t2", "f32l2t2"]):
    for k, (lab, vid, col, ls, mk) in enumerate([
            ("6.0 Å trained", "native", COL["6.0"], "-", "o"),
            ("5.0 Å retrained", "rc5_retrained", COL["5.0"], "-", "s"),
            ("4.0 Å retrained", "rc4_retrained", COL["4.0"], "-", "D"),
            ("5.0 Å post-hoc (trunc.)", "trunc5", COL["5.0"], ":", "s"),
            ("4.0 Å post-hoc (trunc.)", "trunc4", COL["4.0"], ":", "D")]):
        ys = [[float(r[f"MAE_{x}"]) for x in BANDS] for r in BR if r["cell"] == c and r["variant"] == vid]   # seeds in file order
        if not ys:
            continue
        ys = np.array(ys); x = np.arange(len(BANDS))
        ax.plot(x, ys.mean(0), color=col, ls=ls, marker=mk, ms=3, lw=1.0, label=lab)
        if len(ys) > 1:
            ax.fill_between(x, ys.min(0), ys.max(0), color=col, alpha=0.15, lw=0)
    ax.set_xticks(np.arange(len(BANDS))); ax.set_xticklabels([b.replace("-", "–") for b in BANDS])
    ax.set_xlabel("liquid-pair $r_\\mathrm{COM}$ band / Å"); ax.set_title(c.replace("f32", "32/").replace("l", "").replace("t", "/"))
    ax.set_yscale("log")
axes[0].set_ylabel("$E_\\mathrm{int}$ MAE / kcal mol$^{-1}$")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.1, 1, 1))
assert_no_text_overlap(fig)
fig.savefig(OUT / "figS_ncut_bands_v1.pdf"); plt.close(fig)
print("figs done")
