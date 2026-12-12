"""Supplement figures of the final-model probes (defect paths, rigid acetone dimer scan). Reads only data/figdata/supp_probes/;
writes out/figP1_defect_paths_supp.pdf, out/figP2_aco_dimer_scan_supp.pdf and out/figP3_checkpoint_accuracy_supp.pdf."""
import sys, os, csv
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from figstyle import apply_plot_style, find_overlapping_text, ROLE, apply_palette
import figstyle as _fst
OUT = REPO/"out"; OUT.mkdir(exist_ok=True); FD = REPO/"data/figdata/supp_probes"
apply_plot_style("nature"); apply_palette()
plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
                     "axes.titlesize": 8, "lines.linewidth": 1.0, "pdf.fonttype": 42})
_fst.apply_scientific()
ML, ML2, K, MM = ROLE["mlmm"], ROLE["mlmm_gas"], ROLE["ref"], ROLE["cgenff"]
rd = lambda n: list(csv.DictReader(open(FD/n)))
lab = lambda ax, s, dx=-0.17: ax.text(dx, 1.03, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")
SIX = ["l1t2_s0", "l1t2_s1", "l1t2_s2", "l2t2_s0", "l2t2_s1", "l2t2_s2"]
KC = r"(kcal mol$^{-1}$)"

# ---- P1: defect paths ----
p = rd("dcm_h2_path.csv"); hh = np.array([float(r["hh_A"]) for r in p]); mp = np.array([float(r["mp2_kcal"]) for r in p])
fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.9))
a = ax[0, 0]; a.plot(hh, mp, "-o", c=K, ms=2.5, lw=1.6, label="RI-MP2", zorder=1)
for n in SIX[1:]:
    a.plot(hh, [float(r["ml_"+n]) for r in p], "-", c=ML2, lw=0.8, zorder=2)
a.plot([], [], "-", c=ML2, lw=0.8, label="other five final models")
a.plot(hh, [float(r["ml_l1t2_s2"]) for r in p], "-", c=ML, lw=1.4, label="deployed (seed 2)", zorder=3)
a.set_xlim(1.85, 0.64); a.set_xlabel(r"H$\cdots$H distance (Å)"); a.set_ylabel("Energy " + KC); a.legend(frameon=False, loc="upper left"); lab(a, "(a)")
b = ax[0, 1]; b.axhline(0, c=K, lw=0.8)
for n in SIX:
    d = np.array([float(r["ml_"+n]) for r in p]) - mp
    b.plot(hh, d, "-", c=ML if n == "l1t2_s2" else ML2, lw=1.4 if n == "l1t2_s2" else 0.8, zorder=3 if n == "l1t2_s2" else 2)
b.set_xlim(1.85, 0.64); b.set_xlabel(r"H$\cdots$H distance (Å)"); b.set_ylabel("ML $-$ RI-MP2 " + KC); lab(b, "(b)", -0.22)
sc = rd("aco_scans_six.csv")
for a, bond, ttl, ref_x in [(ax[1, 0], "ch", "C$-$H", "(c)"), (ax[1, 1], "cc", "C$-$C", "(d)")]:
    a.axhline(0, c=K, lw=0.8)
    for ck in SIX[::-1]:
        for g in ("pet", "scratch", "transfer"):
            rr = [r for r in sc if r["ckpt"] == ck.replace("l1t2", "f32l1t2").replace("l2t2", "f32l2t2") and r["group"] == f"s13_aco_{bond}_{g}"]
            r_ = np.array([float(r["target_A"]) for r in rr]); x = np.array([float(r["ref_kcal"]) for r in rr]); y = np.array([float(r["ml_kcal"]) for r in rr]) - x
            o = np.argsort(r_); r_, x, y = r_[o], x[o], y[o]; dep = ck == "l1t2_s0"
            kw = dict(c=ML if dep else ML2, lw=1.3 if dep else 0.7, zorder=3 if dep else 2)
            lo = x < 100; hi = np.r_[lo[:-1] | lo[1:], False] | ~lo  # dotted part: segments ending beyond 100 kcal/mol
            a.plot(r_[lo], y[lo], "-", marker="o" if dep else None, ms=2, **kw)
            k = np.where(~lo)[0]
            if len(k):
                j0 = max(k[0]-1, 0); a.plot(r_[j0:], y[j0:], ":", **kw)
    a.set_xlabel("Scan coordinate (Å)"); a.set_ylabel("ML $-$ RI-MP2 " + KC)
    a.text(0.03, 0.04, f"{ttl} stretch", transform=a.transAxes, ha="left", va="bottom", fontsize=7.5); lab(a, ref_x, -0.2 if bond == "cc" else -0.17)
ax[1, 1].plot([], [], "-o", c=ML, ms=2, lw=1.3, label="deployed (seed 0)"); ax[1, 1].plot([], [], "-", c=ML2, lw=0.7, label="other five final models")
ax[1, 1].plot([], [], ":", c=ROLE["ink2"], lw=1.0, label="RI-MP2 above 100 kcal mol$^{-1}$")
ax[1, 1].legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.1))
fig.tight_layout(); fig.savefig(OUT/"figP1_defect_paths_supp.pdf")
print("P1 overlaps:", find_overlapping_text(fig))

# ---- P2: rigid acetone dimer scan ----
s = rd("aco_dimer_scan_min.csv"); f = lambda k: np.array([float(r[k]) for r in s]); R = f("R_com_A")
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.9))
a = ax[0]; a.axhline(0, c=ROLE["grid"], lw=0.8)
a.plot(R, f("mp2"), "-o", c=K, ms=2.5, lw=1.6, label="RI-MP2", zorder=5)
a.plot(R, f("cgenff"), "--", c=MM, lw=1.3, label="CGenFF", zorder=4)
for i, n in enumerate(["f32l2t2_s0", "f32l2t2_s1", "f32l2t2_s2"]):
    a.plot(R, f("ml_"+n), "-", c=ROLE["q_ft2"], lw=0.8, label="larger network, three seeds" if i == 0 else None, zorder=2)
for i, n in enumerate(["f32l1t2_s1", "f32l1t2_s2"]):
    a.plot(R, f("ml_"+n), "-", c=ML2, lw=0.8, label="deployed network, other seeds" if i == 0 else None, zorder=2)
a.plot(R, f("ml_f32l1t2_s0"), "-o", c=ML, ms=2.5, lw=1.4, label="deployed model (seed 0)", zorder=3)
a.set_xlim(3.0, 6.5); a.set_ylim(-5.0, 2.0); a.set_xlabel("Centre-of-mass distance (Å)"); a.set_ylabel("Rotational minimum of $E_{\\rm int}$ " + KC)
a.legend(frameon=False, loc="upper right"); lab(a, "(a)", -0.2)
b = ax[1]; b.axhline(0, c=K, lw=0.8)
t = rd("aco_train_bias_deployed.csv")
for lb, col, nm in [("E_int<-3", ML, r"$E_{\rm int}<-3$"), ("-3..-1", ROLE["q_ft2"], r"$-3$ to $-1$"), ("-1..3", MM, r"$-1$ to 3")]:
    rr = [r for r in t if r["label_bin"] == lb and int(r["n"]) >= 5]
    x = [(float(r["R_lo"])+float(r["R_hi"]))/2 for r in rr]; y = [float(r["mean_err_kcal"]) for r in rr]
    b.plot(x, y, "-o", c=col, ms=3, label=nm + f" ({sum(int(r['n']) for r in t if r['label_bin'] == lb and 3.0 <= float(r['R_lo']) < 7.0)})")
b.set_xlabel("Centre-of-mass distance (Å)"); b.set_ylabel("ML $-$ RI-MP2, training dimers " + KC); b.legend(frameon=False, loc="upper right", title="RI-MP2 $E_{\\rm int}$ (kcal mol$^{-1}$), n", title_fontsize=6.5); lab(b, "(b)", -0.22)
fig.tight_layout(); fig.savefig(OUT/"figP2_aco_dimer_scan_supp.pdf")
print("P2 overlaps:", find_overlapping_text(fig))
