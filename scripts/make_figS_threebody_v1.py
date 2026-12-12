"""SI figure (si:fig:threebody) of manuscript v1: counterpoise three-body energy summed over all trimers with d_max < 8 A of each liquid 20-mer,
DLPNO-MP2 and RI-MP2 (def2-TZVP) side by side, with PET-OMol-L in a separate row (open markers; its sums are several kcal/mol).
Data: data/figdata/v1_threebody/clusters_sums.csv (extract/v1/figS_threebody_build_figdata.py).  Run: python scripts/make_figS_threebody_v1.py -> out/figS_threebody_v1.pdf"""
import csv, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from figstyle import ROLE, apply_scientific, assert_no_text_overlap  # noqa: E402

apply_scientific()
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
FD = REPO / "data/figdata/v1_threebody"; OUT = REPO / "out"; OUT.mkdir(exist_ok=True)
rows = list(csv.DictReader(open(FD / "clusters_sums.csv")))
fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.9), gridspec_kw=dict(height_ratios=[1.5, 1], hspace=0.2, wspace=0.22), sharex="col")
SH = [("ri_cp_sum", "RI-MP2", ROLE["ink"], "s", -0.18), ("dlpno_cp_sum", "DLPNO-MP2", ROLE["mp2"], "o", 0.0)]
for j, liq in enumerate(("DCM", "Acetone")):
    R = [r for r in rows if r["liquid"] == liq]; x = np.arange(len(R)); n = np.array([int(r["n_trimers"]) for r in R])
    a0, a1 = axes[0, j], axes[1, j]
    for a in (a0, a1): a.axhline(0, color="0.5", lw=0.6, zorder=1)
    for key, lab, c, mk, dx in [("ri_cp_sum", "RI-MP2", ROLE["ink"], "s", -0.12), ("dlpno_cp_sum", "DLPNO-MP2", ROLE["mp2"], "o", 0.12)]:
        y = np.array([float(r[key]) for r in R]); g = np.isfinite(y)
        a0.plot(x[g] + dx, y[g], mk, ms=4.2, mfc=c, mec=c, ls="none", label=lab, zorder=3)
        if j == 0 or True: print(f"{liq} {lab}: n={g.sum()} mean {y[g].mean():+.2f} SD {y[g].std(ddof=1):.2f}")
    y = np.array([float(r["pet_sum"]) for r in R]); a1.plot(x, y, "D", ms=4.0, mfc="none", mec=ROLE["mlmm"], mew=1.0, ls="none", label="large oracle", zorder=3)
    print(f"{liq} PET: mean {y.mean():+.2f} SD {y.std(ddof=1):.2f}")
    a1.set_xticks(x); a1.set_xticklabels([r["cluster"] for r in R]); a1.set_xlim(-0.6, len(R) - 0.4)
    a1.set_xlabel("cluster index"); a0.set_title(liq if liq == "DCM" else "acetone", pad=3)
    a0.tick_params(labelbottom=False)
    if j == 0: a0.set_ylabel(r"MP2 $\Delta E_3$ (kcal mol$^{-1}$)"); a1.set_ylabel(r"oracle $\Delta E_3$ (kcal mol$^{-1}$)")
    a0.set_ylim(min(-0.9, a0.get_ylim()[0]), max(2.0, a0.get_ylim()[1])); a1.set_ylim(0, max(float(r["pet_sum"]) for r in R) * 1.2 + 0.5)
axes[0, 0].legend(loc="upper right", ncol=2, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.3)
axes[1, 0].legend(loc="upper right", handletextpad=0.1, borderaxespad=0.3)
for a, l in zip(axes.ravel(), "abcd"): a.text(0.015, 0.97, f"({l})", transform=a.transAxes, fontsize=8, fontweight="bold", va="top", ha="left")
assert_no_text_overlap(fig)
fig.savefig(OUT / "figS_threebody_v1.pdf", bbox_inches="tight"); fig.savefig(OUT / "figS_threebody_v1.png", dpi=250, bbox_inches="tight")
