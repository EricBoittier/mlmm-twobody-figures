"""SI: C-H / C-D stretch spectra of liquid DCM (308 molecules, TRPMD P = 16, NVT at the PIGLET P = 6 cell, 300 K) against the
gas-phase TRPMD monomer (P = 32). Reads data/figdata/trpmd_gas/ only. Writes out/figS_trpmd_liquid.pdf and out/figS_trpmd_liquid_peaks.csv.
Liquid IR = single-molecule (self) term of the bead-averaged monomer-dipole correlation (no induced dipoles); intervals bootstrap over
molecules pooled from both runs (616 molecules per isotopologue). Gas intervals bootstrap over its 6 runs. Provenance: extract/trpmd_gas/."""
import sys, json, csv
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
D = REPO / "data" / "figdata" / "trpmd_gas"; OUTD = REPO / "out"; OUTD.mkdir(exist_ok=True)
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figstyle import apply_plot_style, apply_scientific, ROLE, repeats_band
apply_plot_style("nature"); apply_scientific()
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.0,
                     "axes.titlesize": 8, "axes.titlelocation": "left", "pdf.fonttype": 42})
MM = 1 / 25.4; C_L, C_G, C_REF = ROLE["ipi"], "#C49BB5", ROLE["ref"]
EXP = json.loads((D / "reference_lines.json").read_text())["experiment"]
WIN = {"H": (2850, 3350), "D": (2100, 2500)}; rng = np.random.default_rng(0); NB = 2000


def peaks(w, S, lo, hi, k):
    m = (w > lo) & (w < hi); x, y = w[m], S[m]
    idx = sorted([i for i in range(1, len(y) - 1) if y[i] > y[i - 1] and y[i] >= y[i + 1]], key=lambda i: -y[i])[:k]
    out = []
    for i in sorted(idx):
        a, b, c = y[i - 1], y[i], y[i + 1]; out.append(x[i] + 0.5 * (a - c) / (a - 2 * b + c) * (x[1] - x[0]))
    return out


def boot(w, rows, lo, hi, k):
    """peak positions of the row mean, and NB bootstrap replicates (rows resampled); replicates with another peak count dropped."""
    p0 = peaks(w, rows.mean(0), lo, hi, k); bs = []
    for _ in range(NB):
        p = peaks(w, rows[rng.integers(0, len(rows), len(rows))].mean(0), lo, hi, k)
        bs.append(p if len(p) == len(p0) else [np.nan] * len(p0))
    return np.array(p0), np.array(bs)


def norm(w, S, lo, hi):
    m = (w > lo) & (w < hi); return S / S[:, m].mean(0).max()


fig, axs = plt.subplots(2, 2, figsize=(183 * MM, 118 * MM), sharex="col"); rows = []
for col, iso in enumerate("HD"):
    lo, hi = WIN[iso]
    g = np.load(D / f"spec_v2_trpmd_{iso}_P32.npz"); l = np.load(D / f"spec_liq_trpmd_{iso}_P16.npz")
    for row, (lkey, gkey) in enumerate((("ir_self", "ir"), ("vdos_H", "vdos_H"))):
        ax = axs[row, col]; wl = l["w_cm"] if row == 0 else l["w_vdos_cm"]; wg = g["w_cm"]
        ml, mg = (wl > lo - 50) & (wl < hi + 50), (wg > lo - 50) & (wg < hi + 50)
        Sl, Sg = norm(wl, l[lkey], lo, hi), norm(wg, g[gkey], lo, hi)
        repeats_band(ax, [(wg[mg], s[mg]) for s in Sg], C_G, label=f"gas monomer, P = 32 ({len(Sg)} runs)", ls=":")
        repeats_band(ax, [(wl[ml], s[ml]) for s in Sl], C_L, label=f"liquid, 308 molecules, P = 16 ({len(Sl)} runs)", ls="-")
        for x, lab in EXP[iso]:
            ax.axvline(x, color=C_REF, lw=0.9, zorder=1); ax.text(x, 1.31, lab, ha="center", va="bottom", fontsize=5.4, color=C_REF, clip_on=False)
        ax.set_xlim(lo, hi); ax.set_ylim(0, 1.3); ax.set_yticks([0, 0.5, 1])
        sp = "C–H" if iso == "H" else "C–D"; what = "IR, single-molecule term" if row == 0 else ("H" if iso == "H" else "D") + " velocity spectrum"
        ax.set_title(f"({'abcd'[row * 2 + col]}) {sp}, {what}", pad=11)
        if col == 0: ax.set_ylabel("norm. intensity")
        if row == 1: ax.set_xlabel("wavenumber (cm$^{-1}$)")
        k = 1 if row == 0 else 2
        lrows = l["ir_mol"] if row == 0 else l[lkey]           # IR: molecules; velocity: runs (2)
        pl, bl = boot(wl, lrows, lo, hi, k); pg, bg = boot(wg, g[gkey], lo, hi, k)
        if len(pl) != len(pg): continue
        for j in range(len(pl)):
            d = bl[:, j] - bg[:, j]
            rows.append((iso, gkey, j + 1, pl[j], *np.nanpercentile(bl[:, j], [2.5, 97.5]), pg[j], *np.nanpercentile(bg[:, j], [2.5, 97.5]),
                         pl[j] - pg[j], *np.nanpercentile(d, [2.5, 97.5]), len(lrows), len(g[gkey])))
h, lab = axs[0, 0].get_legend_handles_labels()
fig.legend(h + [Line2D([], [], color=C_REF, lw=0.9)], lab + ["experiment (gas; ν6 of CD$_2$Cl$_2$ liquid)"], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05))
fig.savefig(OUTD / "figS_trpmd_liquid.pdf", dpi=200, bbox_inches="tight"); plt.close(fig)
with open(OUTD / "figS_trpmd_liquid_peaks.csv", "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["isotopologue", "spectrum", "peak", "liquid_cm-1", "liq_ci95_lo", "liq_ci95_hi", "gas_cm-1", "gas_ci95_lo", "gas_ci95_hi",
                                     "shift_liq_minus_gas", "shift_ci95_lo", "shift_ci95_hi", "n_liquid_resampled", "n_gas_runs"])
    for r in rows: wr.writerow([r[0], r[1], r[2]] + [f"{x:.1f}" for x in r[3:12]] + [r[12], r[13]])
for r in rows: print(f"{r[0]} {r[1]:6s} peak {r[2]}: liquid {r[3]:.0f} [{r[4]:.0f},{r[5]:.0f}]  gas {r[6]:.0f} [{r[7]:.0f},{r[8]:.0f}]  shift {r[9]:+.0f} [{r[10]:+.0f},{r[11]:+.0f}] cm-1")
for iso in "HD":
    l = np.load(D / f"spec_liq_trpmd_{iso}_P16.npz"); print(iso, "mean |mu| (D):", np.round(l["mu_mean_D"], 3), "ps:", l["length_ps"])
