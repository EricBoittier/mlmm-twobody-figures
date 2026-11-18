#!/usr/bin/env python3
"""+-1 molecule consistency analysis (DCM 438/439/440, acetone 378/379/380), JAX-MD ML/MM (sciCORE) and CGenFF (CHARMM, pc-studix).
Run after collect.sh has copied the runs into ../data/pm1/ :  python3 analyse_pm1.py   -> ../results/pm1_{series,summary,pairs}.csv, ../results/figSI_pm1_consistency.pdf
Pre-registered criterion (fixed before the runs): for each observable and each N' in {N-1,N+1}: z = (x_N' - x_N)/sqrt(se_N'^2 + se_N^2); consistent if |z| <= 2.
Window: JAX-MD t >= 100 ps (first 100 ps are re-boxing/relaxation, as in the N1 production), CGenFF production t >= 100 ps after the 100 ps equilibration.
Per replica: window mean, SE from the integrated autocorrelation time (Sokal windowing) of the recorded series; per N: mean over replicas, SE = max(sqrt(sum se_r^2)/n, sd_between/sqrt(n)).
Density uses the TRUE molecule count of each system. Engines are never merged: JAX-MD and CGenFF are separate rows."""
import os, re, sys, glob, json, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "pm1"); RES = os.path.join(ROOT, "results"); os.makedirs(RES, exist_ok=True)
NA = 6.02214076e23; MW = {"dcm": 84.93, "aco": 58.08}
SYS = {"dcm": [438, 439, 440], "aco": [378, 379, 380]}; T_MIN = 100.0

def iat_se(x, dt):
    x = np.asarray(x, float); n = len(x)
    if n < 20: return float(np.std(x) / np.sqrt(max(n, 1))), 1.0
    d = x - x.mean(); f = np.fft.rfft(d, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac /= ac[0]
    tau = 1.0
    for M in range(1, n):
        tau = 1 + 2 * ac[1:M + 1].sum()
        if M >= 5 * tau: break
    tau = max(tau, 1.0)
    return float(np.std(d, ddof=1) * np.sqrt(tau / n)), float(tau * dt)

# ---------- readers ----------
def read_jax_replica(rdir, mol, N):
    """concatenate seg*/pbc_npt_jaxmd_npt.h5 (time continues or restarts: re-stitched), P_meas from run.log tables."""
    import h5py
    segs = sorted(glob.glob(os.path.join(rdir, "seg*")))
    if not segs: segs = [rdir]
    t_all, rho_all, ep_all, p_t, p_all, pos_frames = [], [], [], [], [], []
    off = 0.0; joins = []
    for s in segs:
        h = os.path.join(s, "pbc_npt_jaxmd_npt.h5")
        info = os.path.join(s, "info.txt")
        if not os.path.exists(h) or not (os.path.exists(info) and "rc=0" in open(info).read()): continue
        with h5py.File(h, "r") as f:
            t = f["time_ps"][:]; rho = f["density_g_cm3"][:]; ep = f["potential_energy"][:]
            pos = f["positions"][::10].astype(np.float32); Z = np.asarray(f.attrs["atomic_numbers"])
        tt = t + off if (len(t_all) and t[0] <= off) else t     # segments restart their clock at 0.1 ps
        if len(t_all): joins.append((float(t_all[-1][-1]), float(tt[0]), float(rho_all[-1][-1]), float(rho[0])))
        t_all.append(tt); rho_all.append(rho); ep_all.append(ep); pos_frames.append((pos, rho[::10], tt[::10]))
        off = float(tt[-1])
        for ln in open(os.path.join(s, "run.log"), errors="ignore"):   # table rows are printed once per ps: t steps Epot Etot T L V rho Ptgt Pmeas Ewall ns/day
            q = ln.split()
            if len(q) == 12:
                try: v = [float(x) for x in q]; p_all.append(v[9])
                except ValueError: pass
    if not t_all: return None
    return dict(t=np.concatenate(t_all), rho=np.concatenate(rho_all), epot_eV=np.concatenate(ep_all), p=np.array(p_all), Z=Z, pos=pos_frames, joins=joins)

def read_cgenff(rdir, mol, N):
    rows, cur = [], None
    for ln in open(os.path.join(rdir, "run.out"), errors="ignore"):
        if ln.startswith("DYNA>"):
            p = ln.split(); cur = dict(step=int(p[1]), t=float(p[2]), Epot=float(p[5]), T=float(p[6])); rows.append(cur)
        elif cur is not None and ln.startswith("DYNA PRESS>"):
            p = ln.split(); cur.update(PRESSE=float(p[4]), PRESSI=float(p[5]), V=float(p[6]))
    rows = [r for r in rows if "V" in r]
    # two blocks (equil 0-100 ps, production restart continuing from 100 ps); keep production = second block
    st = np.array([r["step"] for r in rows]); k = np.where(np.diff(st) < 0)[0]
    blk = rows[k[0] + 1:] if len(k) else rows
    blk = [r for r in blk if r["step"] > 0]
    seen = set(); b2 = []
    for r in blk:
        if r["step"] not in seen: seen.add(r["step"]); b2.append(r)
    blk = b2
    t = np.array([r["t"] for r in blk]); V = np.array([r["V"] for r in blk])
    return dict(t=t, rho=N * MW[mol] / NA / (V * 1e-24), epot_kcal=np.array([r["Epot"] for r in blk]), p=np.array([r["PRESSE"] for r in blk]), pi=np.array([r["PRESSI"] for r in blk]), T=np.array([r["T"] for r in blk]))

def rdf_first_max(pos_frames, rho_frames, Z, mol, N):
    """intermolecular site RDF first maximum: DCM Cl-Cl, ACO O-O (carbonyl) ; frames thinned x10 (every 1 ps)."""
    apm = 5 if mol == "dcm" else 10; zsel = 17 if mol == "dcm" else 8
    idx = np.where(Z == zsel)[0]; mol_of = idx // apm
    edges = np.linspace(2.0, 8.0, 241); h = np.zeros(len(edges) - 1); nfr = 0; rho_n = 0
    for pos, rh in pos_frames:
        for x, r in zip(pos, rh):
            L = (N * MW[mol] / NA / (r * 1e-24)) ** (1 / 3)
            a = x[idx].astype(float); d = a[:, None] - a[None]; d -= L * np.round(d / L); dist = np.sqrt((d ** 2).sum(-1))
            m = mol_of[:, None] != mol_of[None]; h += np.histogram(dist[m], edges)[0]; nfr += 1; rho_n += len(idx) / L ** 3
    if nfr == 0: return np.nan, np.nan
    rn = rho_n / nfr; c = 0.5 * (edges[1:] + edges[:-1]); sh = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    g = h / nfr / (len(idx) * rn * sh); w = (c > 3.0) & (c < 6.0); gg = np.convolve(g, np.ones(5) / 5, "same")
    k = np.argmax(np.where(w, gg, -1)); return float(c[k]), float(gg[k])

def window(series_t, y, tmin): m = series_t >= tmin; return series_t[m], y[m]

def replica_stats(r, mol, N, engine):
    dt = float(np.median(np.diff(r["t"]))) if len(r["t"]) > 1 else 0.1
    out = {}
    for key, y in (("rho", r["rho"]),):
        t, yy = window(r["t"], y, T_MIN if engine == "jax" else r["t"][0] + 100.0)
        out[key] = (float(yy.mean()), iat_se(yy, dt)[0], len(yy))
    if engine == "jax":
        t, yy = window(r["t"], r["epot_eV"] * 23.0605 / N, T_MIN); out["epot_kcal_per_mol"] = (float(yy.mean()), iat_se(yy, dt)[0], len(yy))
        if len(r["p"]) > T_MIN + 20:   # one table row per ps: skip P until the t >= 100 ps window has data (no start-up spikes)
            pp = r["p"][int(T_MIN):]; out["P_atm"] = (float(pp.mean()), iat_se(pp, 1.0)[0], len(pp))
    else:
        t, yy = window(r["t"], r["epot_kcal"] / N, r["t"][0] + 100.0); out["epot_kcal_per_mol"] = (float(yy.mean()), iat_se(yy, dt)[0], len(yy))
        t, yy = window(r["t"], r["p"], r["t"][0] + 100.0); out["P_atm"] = (float(yy.mean()), iat_se(yy, dt)[0], len(yy))
    return out

def combine(reps):
    res = {}
    for k in reps[0]:
        m = np.array([r[k][0] for r in reps]); s = np.array([r[k][1] for r in reps]); n = len(m)
        res[k] = (float(m.mean()), float(max(np.sqrt((s ** 2).sum()) / n, (m.std(ddof=1) / np.sqrt(n)) if n > 1 else 0)), n)
    return res

def main():
    summary, series = [], []
    for mol in SYS:
        for N in SYS[mol]:
            for engine in ("jax", "cgenff"):
                if engine == "jax":
                    if mol == "dcm" and N == 439: dirs = sorted(glob.glob(os.path.join(DATA, "n1_dcm439_r*")))     # N1 production (3 x 1 ns, lambda_eps = 1.0) = the N control
                    else: dirs = sorted(glob.glob(os.path.join(DATA, f"jax_{mol}{N}_r*")))
                else: dirs = sorted(glob.glob(os.path.join(DATA, f"cgenff_{mol}{N}_s*")))
                reps, rdfs, lens = [], [], []
                for d in dirs:
                    try: r = read_jax_replica(d, mol, N) if engine == "jax" else read_cgenff(d, mol, N)
                    except Exception as e: print("skip", d, repr(e)); continue
                    if r is None or len(r["t"]) < 50: continue
                    lens.append(float(r["t"][-1]))
                    reps.append(replica_stats(r, mol, N, engine))
                    for i, (t, y) in enumerate(zip(r["t"], r["rho"])): series.append((mol, N, engine, os.path.basename(d), float(t), float(y)))
                    if engine == "jax":
                        pf = [(p[tt >= T_MIN], rh[tt >= T_MIN]) for p, rh, tt in r["pos"]]    # RDF window t >= T_MIN (same as the other observables)
                        rdfs.append(rdf_first_max(pf, None, r["Z"], mol, N))
                    for j in r.get("joins", []): print(os.path.basename(d), "segment join t %.1f->%.1f rho %.4f->%.4f" % j)
                if not reps: continue
                c = combine(reps)
                row = dict(mol=mol, N=N, engine=engine, n_rep=len(reps), t_end_ps_min=min(lens), t_end_ps_max=max(lens))
                for k, (m, s, n) in c.items(): row[k] = m; row[k + "_se"] = s
                if rdfs: row["rdf_r1max_A"] = float(np.nanmean([a for a, b in rdfs])); row["rdf_g1max"] = float(np.nanmean([b for a, b in rdfs]))
                summary.append(row)
    keys = sorted({k for r in summary for k in r}, key=lambda k: (k not in ("mol", "N", "engine", "n_rep"), k))
    with open(os.path.join(RES, "pm1_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(summary)
    with open(os.path.join(RES, "pm1_series.csv"), "w") as f:
        f.write("mol,N,engine,replica,t_ps,rho_g_cm3\n"); [f.write("%s,%d,%s,%s,%.3f,%.5f\n" % s) for s in series]
    pairs = []
    for mol in SYS:
        for engine in ("jax", "cgenff"):
            ctl = [r for r in summary if r["mol"] == mol and r["engine"] == engine and r["N"] == SYS[mol][1]]
            for N in (SYS[mol][0], SYS[mol][2]):
                o = [r for r in summary if r["mol"] == mol and r["engine"] == engine and r["N"] == N]
                if not (ctl and o): continue
                for k in ("rho", "epot_kcal_per_mol", "P_atm", "rdf_r1max_A"):
                    if k in ctl[0] and k in o[0] and not np.isnan(o[0][k]):
                        se = np.hypot(o[0].get(k + "_se", 0.0), ctl[0].get(k + "_se", 0.0)); d = o[0][k] - ctl[0][k]
                        z = d / se if se > 0 else np.nan
                        pairs.append(dict(mol=mol, engine=engine, N=N, ref_N=SYS[mol][1], observable=k, delta=d, se_delta=se, z=z, consistent=(abs(z) <= 2) if se > 0 else ""))
    with open(os.path.join(RES, "pm1_pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ["mol", "engine", "N", "ref_N", "observable", "delta", "se_delta", "z", "consistent"]); w.writeheader(); w.writerows(pairs)
    print(open(os.path.join(RES, "pm1_pairs.csv")).read())
    figure(summary)

def figure(summary):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sys.path.insert(0, "/mmhome/boittier/home/6af46c5b96bf2904683cc45b")
    try:
        from figstyle import ROLE, apply_plot_style; apply_plot_style("nature")
    except Exception:
        ROLE = {"mlmm": "#B4581B", "cgenff": "#00908F", "jaxmd": "#6B7F2A", "ink": "#15191D", "ink2": "#5B646C"}
    plt.rcParams.update({"font.size": 6.5, "axes.labelsize": 7})
    obs = [("rho", "density (g cm$^{-3}$)"), ("epot_kcal_per_mol", "$E_{pot}$ (kcal/mol/molecule)"), ("P_atm", "pressure (atm)"), ("rdf_r1max_A", "RDF 1st max (Å)")]
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.6), constrained_layout=True)
    col = {"jax": ROLE["jaxmd"], "cgenff": ROLE["cgenff"]}; lab = {"jax": "ML/MM JAX-MD", "cgenff": "CGenFF CHARMM"}
    for i, mol in enumerate(("dcm", "aco")):
        for j, (k, yl) in enumerate(obs):
            ax = axs[i, j]
            for engine, off in (("jax", -0.1), ("cgenff", 0.1)):
                rr = sorted([r for r in summary if r["mol"] == mol and r["engine"] == engine and k in r and not np.isnan(r[k])], key=lambda r: r["N"])
                if rr: ax.errorbar([r["N"] + off for r in rr], [r[k] for r in rr], yerr=[2 * r.get(k + "_se", 0) for r in rr], fmt="o", ms=3, color=col[engine], capsize=2, lw=0.8, label=lab[engine] if (i == 0 and j == 0) else None)
            ax.set_xlim(SYS[mol][0] - 0.6, SYS[mol][2] + 0.6)
            ax.set_xticks(SYS[mol]); ax.set_ylabel(yl); ax.set_xlabel("molecules N (%s)" % ("DCM" if mol == "dcm" else "acetone")); ax.grid(True, alpha=0.2, lw=0.4)
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, loc="outside lower center", ncol=2); fig.suptitle("N ± 1 consistency (bars: 2 SE, window t ≥ 100 ps, n replicas per point in pm1_summary.csv)", fontsize=7)
    fig.savefig(os.path.join(RES, "figSI_pm1_consistency.pdf")); print("wrote figure")

if __name__ == "__main__": main()
