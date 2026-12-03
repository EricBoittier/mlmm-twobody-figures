"""SI: gas-phase C-H / C-D stretch spectra of the DCM monomer by TRPMD (P=32) and classical MD (P=1) with i-PI, and the
equipartition checks behind them. Reads data/figdata/trpmd_gas/ only. Writes out/figS_trpmd_gas.pdf (spectra) and
out/figS_equipartition.pdf (gas v1 vs v2 thermostat, liquid start-up), and prints the peak table (bootstrap over runs).
Provenance: extract/trpmd_gas/ (Lyra runs of 3 Dec 2026; not run here)."""
import sys, os, json, csv
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
D = REPO / "data" / "figdata" / "trpmd_gas"; OUTD = REPO / "out"; OUTD.mkdir(exist_ok=True)
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from figstyle import apply_plot_style, apply_scientific, ROLE, repeats_band, repeats_legend_handles
apply_plot_style("nature"); apply_scientific()
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.0,
                     "axes.titlesize": 8, "axes.titlelocation": "left", "pdf.fonttype": 42})
MM = 1 / 25.4
C_Q, C_CL, C_REF, C_MOD = ROLE["ipi"], "#C49BB5", ROLE["ref"], ROLE["mp2"]   # TRPMD: i-PI aubergine; classical: its light tint, dotted (repo convention: i-PI classical dotted)
META = json.loads((D / "reference_lines.json").read_text())
EXP, MP2H = META["experiment"], META["rimp2_harmonic"]
HARM = {k: v[-2:] for k, v in json.loads((D / "model_harmonic.json").read_text())["model_harmonic_cm-1"].items()}
WIN = {"H": (2850, 3350), "D": (2100, 2500)}
rng = np.random.default_rng(0)


def spec(name):
    z = np.load(D / f"spec_{name}.npz"); return z["w_cm"], {k: z[k] for k in ("ir", "vdos_H")}


def band_norm(w, S, lo, hi):
    m = (w > lo) & (w < hi); return S / S[:, m].mean(0).max()


def peaks(w, S, lo, hi, k):
    m = (w > lo) & (w < hi); x, y = w[m], S[m]
    idx = sorted([i for i in range(1, len(y) - 1) if y[i] > y[i - 1] and y[i] >= y[i + 1]], key=lambda i: -y[i])[:k]
    out = []
    for i in sorted(idx):
        a, b, c = y[i - 1], y[i], y[i + 1]; out.append(x[i] + 0.5 * (a - c) / (a - 2 * b + c) * (x[1] - x[0]))
    return out


def peak_ci(w, S, lo, hi, k, n=2000):
    p0 = peaks(w, S.mean(0), lo, hi, k); bs = []
    for _ in range(n):
        p = peaks(w, S[rng.integers(0, len(S), len(S))].mean(0), lo, hi, k)
        if len(p) == len(p0): bs.append(p)
    bs = np.array(bs)
    return [(p0[j], *np.percentile(bs[:, j], [2.5, 97.5])) for j in range(len(p0))]


def ref_lines(ax, iso):
    for x, lab in EXP[iso]:
        ax.axvline(x, color=C_REF, lw=0.9, zorder=1)
        ax.text(x, 1.31, lab, rotation=0, ha="center", va="bottom", fontsize=5.4, color=C_REF, clip_on=False)
    for x in MP2H.get(iso, []):
        ax.axvline(x, color=C_REF, lw=0.8, ls=(0, (4, 2)), zorder=1)
    for x in HARM[iso]:
        ax.axvline(x, color=C_MOD, lw=0.8, ls=(0, (1, 1.2)), zorder=1)


# ---------------- spectra ----------------
fig, axs = plt.subplots(2, 2, figsize=(183 * MM, 118 * MM), sharex="col")
rows = []
for col, iso in enumerate("HD"):
    lo, hi = WIN[iso]
    w, q = spec(f"v2_trpmd_{iso}_P32"); _, c = spec(f"v2_cl_{iso}_P1")
    m = (w > lo - 50) & (w < hi + 50)
    for row, key in enumerate(("ir", "vdos_H")):
        ax = axs[row, col]
        Sq, Sc = band_norm(w, q[key], lo, hi), band_norm(w, c[key], lo, hi)
        repeats_band(ax, [(w[m], s[m]) for s in Sq], C_Q, label=f"TRPMD, P = 32 ({len(Sq)} runs)", ls="-")
        repeats_band(ax, [(w[m], s[m]) for s in Sc], C_CL, label=f"classical, P = 1 ({len(Sc)} runs)", ls=":")
        ref_lines(ax, iso)
        ax.set_xlim(lo, hi); ax.set_ylim(0, 1.3); ax.set_yticks([0, 0.5, 1])
        sp = "C–H" if iso == "H" else "C–D"
        what = "IR" if key == "ir" else ("H" if iso == "H" else "D") + " velocity spectrum"
        ax.set_title(f"({'abcd'[row * 2 + col]}) {sp}, {what}", pad=11)
        if col == 0: ax.set_ylabel("norm. intensity")
        if row == 1: ax.set_xlabel("wavenumber (cm$^{-1}$)")
        for lab, S, k in (("TRPMD", q[key], 1 if key == "ir" else 2), ("classical", c[key], 1 if key == "ir" else 2)):
            for j, (p, a_, b_) in enumerate(peak_ci(w, S, lo, hi, k)):
                rows.append((iso, key, lab, j + 1, p, a_, b_, len(S)))
h1, l1 = axs[0, 0].get_legend_handles_labels()
hr = [Line2D([], [], color=C_REF, lw=0.9), Line2D([], [], color=C_REF, lw=0.8, ls=(0, (4, 2))), Line2D([], [], color=C_MOD, lw=0.8, ls=(0, (1, 1.2)))]
lr = ["experiment (gas; ν6 of CD$_2$Cl$_2$ liquid)", "RI-MP2 harmonic (CH$_2$Cl$_2$)", "ML model harmonic"]
hh, ll = repeats_legend_handles(color="0.35", equil=False)
fig.legend(h1 + hr + hh[2:], l1 + lr + ["±1 SD between runs", "±SE of the mean"], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07), handlelength=2.4)
fig.savefig(OUTD / "figS_trpmd_gas.pdf", dpi=200, bbox_inches="tight"); plt.close(fig)

with open(OUTD / "figS_trpmd_gas_peaks.csv", "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["isotopologue", "spectrum", "method", "peak", "cm-1", "ci95_lo", "ci95_hi", "n_runs"])
    for r in rows: wr.writerow([r[0], r[1], r[2], r[3], f"{r[4]:.1f}", f"{r[5]:.1f}", f"{r[6]:.1f}", r[7]])
for r in rows: print(f"{r[0]} {r[1]:6s} {r[2]:9s} peak {r[3]}: {r[4]:6.0f} cm-1  95% CI [{r[5]:.0f}, {r[6]:.0f}]  n={r[7]}")

# ---------------- equipartition ----------------
gas = list(csv.DictReader(open(D / "eqp_gas.csv")))
liq = sorted(D.glob("eqp_liquid_*.csv"))
fig, axs = plt.subplots(1, 2, figsize=(183 * MM, 62 * MM))
ax = axs[0]
for r in gas:
    v2 = r["thermostat"].startswith("local"); q = r["method"] == "TRPMD"
    ax.scatter(float(r["T_rot_K"]), float(r["T_vib_K"]), s=14, marker="o" if r["iso"] == "H" else "s",
               facecolor=(C_Q if q else "white") if v2 else "none", edgecolor=C_Q if v2 else "0.55", lw=0.7, zorder=3)
ax.axhline(300, color="0.6", lw=0.6, ls=":"); ax.axvline(300, color="0.6", lw=0.6, ls=":")
ax.set_xlim(0, 1200); ax.set_ylim(0, 450)
ax.set_xlabel("rotational temperature (K)"); ax.set_ylabel("vibrational temperature (K)")
ax.set_title("(a) gas monomer, centroid, 5–50 ps means")
hg = [Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", ms=4), Line2D([], [], ls="", marker="o", mfc=C_Q, mec=C_Q, ms=4),
      Line2D([], [], ls="", marker="o", mfc="white", mec=C_Q, ms=4), Line2D([], [], ls="", marker="s", mfc="0.8", mec="0.4", ms=4)]
ax.legend(hg, ["global SVR (v1, discarded)", "local Langevin, TRPMD", "local Langevin, classical", "square: CD$_2$Cl$_2$"], loc="upper right")
for ax in axs[2:]: ax.remove()
ax = axs[1]; ax.set_position(ax.get_position())
COLS = {"cl_A": (ROLE["cgenff"], "-"), "cl_B": (ROLE["cgenff"], "--"), "pg6_A": (ROLE["ipi"], "-.")}
for f in liq:
    rr = list(csv.DictReader(open(f))); key = f.stem.replace("eqp_liquid_", "")
    t = np.array([float(r["t_ps"]) for r in rr]); g = np.array([float(r["T_vib"]) - 0.5 * (float(r["T_com"]) + float(r["T_rot"])) for r in rr])
    nb = len(t) // 5; tb = t[:nb * 5].reshape(nb, 5).mean(1); gb = g[:nb * 5].reshape(nb, 5); se = gb.std(1, ddof=1) / np.sqrt(5)
    col, ls = COLS.get(key, ("0.3", "-"))
    ax.errorbar(tb, gb.mean(1), yerr=se, color=col, ls=ls, lw=1.0, marker="o", ms=2.5, capsize=1.5, label=rr[0]["label"].replace("liquid, ", ""))
ax.axhspan(-3, 3, color="0.85", lw=0, zorder=0); ax.axhline(0, color="0.5", lw=0.6)
ax.set_xlabel("time from start frame (ps)"); ax.set_ylabel("$T_\\mathrm{vib} - (T_\\mathrm{trans} + T_\\mathrm{rot})/2$ (K)")
ax.set_title("(b) liquid, 308 molecules, 5 ps blocks"); ax.legend(loc="lower right"); ax.set_ylim(-25, 15)
fig.savefig(OUTD / "figS_equipartition.pdf", dpi=200, bbox_inches="tight"); plt.close(fig)
