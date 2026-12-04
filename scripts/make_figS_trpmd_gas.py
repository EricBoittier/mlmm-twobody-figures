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
from figstyle import apply_plot_style, apply_scientific, ROLE, repeats_band, repeats_legend_handles, equil_span
apply_plot_style("nature"); apply_scientific()
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.0,
                     "axes.titlesize": 8, "axes.titlelocation": "left", "pdf.fonttype": 42})
MM = 1 / 25.4
C_Q, C_CL, C_REF, C_MOD = ROLE["ipi"], "#C49BB5", ROLE["ref"], ROLE["mp2"]   # TRPMD: i-PI aubergine; classical: its light tint, dotted (repo convention: i-PI classical dotted)
META = json.loads((D / "reference_lines.json").read_text())
EXP, MP2H = META["experiment"], META["rimp2_harmonic"]
HARM = {k: v[-2:] for k, v in json.loads((D / "model_harmonic.json").read_text())["model_harmonic_cm-1"].items()}
WIN = {"H": (2850, 3350), "D": (2100, 2500)}
MASS_ISO = {"H": 84.93, "D": 86.946}   # g/mol, CH2Cl2 and CD2Cl2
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

# ---------------- liquid density (M6 runs) ----------------
rows_d = list(csv.DictReader(open(D / "liquid_density.csv")))
runs = list(dict.fromkeys(r["run"] for r in rows_d)); T0, NB = 20.0, 5
STY = {"classical": (ROLE["cgenff"], ":"), "PIGLET P=6": (ROLE["ipi"], "-"), "PIGLET P=8": (ROLE["mp2"], "-.")}
fig, axs = plt.subplots(1, 2, figsize=(183 * MM, 66 * MM), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.75})
ax = axs[0]; dens = []
for r in runs:
    rr = [x for x in rows_d if x["run"] == r]; t = np.array([float(x["t_ps"]) for x in rr]); y = np.array([float(x["rho_g_cm3"]) for x in rr])
    meth, iso, st = rr[0]["method"], rr[0]["iso"], rr[0]["start"]; col, ls = STY[meth]
    ys = np.convolve(y, np.ones(5) / 5, mode="same"); ys[:2] = ys[-2:] = np.nan
    ax.plot(t, ys, color=col, ls=ls, lw=1.0, alpha=1.0 if iso == "H" else 0.55, label=f"{meth}, {'CH' if iso == 'H' else 'CD'}$_2$Cl$_2$, start {st}")
    k = t > T0; yb = y[k][:len(y[k]) // NB * NB].reshape(NB, -1).mean(1)
    dens.append((r, meth, iso, st, y[k].mean(), yb.std(ddof=1) / np.sqrt(NB), t[-1]))
equil_span(ax, 0, T0)
ax.set_xlabel("time (ps)"); ax.set_ylabel("density, 5 ps running mean (g cm$^{-3}$)"); ax.set_title("(a) liquid DCM, 308 molecules, NpT, 300 K")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=5.6)
ax = axs[1]
for i, (r, meth, iso, st, m, se, tend) in enumerate(dens):
    col, _ = STY[meth]; Vm = MASS_ISO[iso] / m
    ax.errorbar(Vm, -i, xerr=2.776 * Vm * se / m, fmt="o" if iso == "H" else "s", color=col, mfc=col if iso == "H" else "white", ms=3.5, capsize=1.5, lw=0.9)
ax.set_yticks([-i for i in range(len(dens))], [f"{d[1].replace('PIGLET ', '').replace('classical', 'P=1')}, {'CH' if d[2] == 'H' else 'CD'}$_2$Cl$_2$, {d[3]}" + ("" if d[6] > 100 else f" ({d[6]:.0f} ps)") for d in dens], fontsize=6)
for iso, lsx in (("H", "-"), ("D", (0, (3, 2)))):
    ref = META.get("liquid_density_300K", {}).get(iso)
    if ref: ax.axvline(ref["Vm_cm3_mol"], color=C_REF, lw=0.8, ls=lsx, zorder=1)
ax.set_xlabel("molar volume (cm$^3$ mol$^{-1}$)"); ax.set_title("(b) mean after 20 ps; 95% t-CI, 5 blocks")
ax.legend([Line2D([], [], color=C_REF, lw=0.8), Line2D([], [], color=C_REF, lw=0.8, ls=(0, (3, 2)))], ["expt. CH$_2$Cl$_2$, 300 K", "expt. CD$_2$Cl$_2$, 300 K"], loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=5.6)
ax.grid(axis="y", visible=False)
fig.savefig(OUTD / "figS_liquid_density.pdf", dpi=200, bbox_inches="tight"); plt.close(fig)
with open(OUTD / "figS_liquid_density.csv", "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["run", "method", "iso", "start", "rho_g_cm3", "se_5blocks", "molar_volume_cm3_mol", "t_end_ps"])
    for r, meth, iso, st, m, se, tend in dens: wr.writerow([r, meth, iso, st, f"{m:.4f}", f"{se:.4f}", f"{MASS_ISO[iso] / m:.3f}", f"{tend:.0f}"])
for d in dens: print(f"{d[0]:7s} rho {d[4]:.4f} ± {d[5]:.4f} (SE, 5 blocks)  Vm {MASS_ISO[d[2]] / d[4]:.2f}")
