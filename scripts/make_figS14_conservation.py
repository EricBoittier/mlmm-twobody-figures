"""Fig. S14: energy-conservation overlay + drift figures per liquid (NVE runs by engine and precision).
Reads data/analysis/conservation_fp64/data/inventory.json + series/*.npz. Writes out/figS14_conservation_{aco,dcm}.pdf and the drift table."""
import sys, os
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
DATA = str(REPO / "data") + "/"; OUTD = str(REPO / "out") + "/"
os.makedirs(OUTD, exist_ok=True)
import json, sys, csv, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
try:
    from figstyle import apply_plot_style, ROLE, apply_palette; apply_plot_style('nature'); apply_palette()
except Exception as e: print('style fallback', e)
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7.5, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.2,
                     'axes.titlesize': 8, 'pdf.fonttype': 42, 'axes.unicode_minus': True})
W = DATA + 'analysis/conservation_fp64/'
INV = json.load(open(W + 'data/inventory.json'))
# JAX-MD NVE runs were made with commit 13880bf90, which passed dt in ps to jax-md (internal unit 1/98.2 ps): 0.0051 fs per step
# instead of 0.5 fs, so they cover only 5-102 fs of physical time. They are withdrawn from this figure (dt_bug_audit, 18 Nov 2026).
INV = [r for r in INV if r['engine'] != 'JAX-MD']
# fixed order / colours (figstyle.ROLE: CHARMM engine brick + its lighter tint for the default-environment variant).  group key = (engine, precision class)
GROUPS = [('charmm64', 'CHARMM, float64 (explicit)', ROLE['charmm']),
          ('charmmdef', 'CHARMM, default env (x64 in-process)', ROLE['charmm_def'])]
GCOL = {g[0]: g[2] for g in GROUPS}; GLAB = {g[0]: g[1] for g in GROUPS}
# trajectories duplicated bit-for-bit in the bench series (same seed/start, deterministic JAX): keep the longest only
DUP = {'jaxmd_bench_f64_r2', 'jaxmd_bench_f64_warm', 'jaxmd_bench1_f64_0.5ps', 'jaxmd_bench1_f64_2.5ps'}
def group(r):
    if r['engine'] == 'JAX-MD': return 'jax32' if r['precision'].startswith('float32') else 'jax64'
    return 'charmm64' if r['precision'] == 'float64' else 'charmmdef'
def load(r):
    d = np.load(W + f"data/series/{r['id']}.npz"); return d['t_ps'], d['E_kcal'] / r['N']
def tskip(T): return min(50.0, 0.1 * T)
def mbb_slope(t, y, rng, nboot=1000):
    n = len(t); b = max(3, n // 10); st = np.arange(0, n - b + 1); out = []
    for _ in range(nboot):
        idx = np.concatenate([np.arange(s, s + b) for s in rng.choice(st, int(np.ceil(n / b)))])[:n]
        if np.ptp(t[idx]) == 0: continue
        out.append(np.polyfit(t[idx], y[idx], 1)[0])
    return np.std(out, ddof=1)
rng = np.random.default_rng(7)
rows = []
for r in INV:
    t, E = load(r); T = t[-1]
    r['group'] = group(r)
    r['dup'] = any(r['id'].endswith(x) for x in DUP) and r['id'].split('_')[0] in ('aco', 'dcm') and 'robust' not in r['id']
    m = t >= tskip(T)
    if m.sum() < 5: continue
    tt, yy = t[m], E[m]; p = np.polyfit(tt, yy, 1); se = mbb_slope(tt, yy, rng) if T >= 4.5 else np.nan
    r.update(slope_per_ns=p[0] * 1e3, slope_se_per_ns=se * 1e3 if T >= 4.5 else np.nan, sd_resid=float(np.std(yy - np.polyval(p, tt))),
             sd_E=float(np.std(yy)), tskip_ps=tskip(T), mean_E=float(yy.mean()))
    rows.append(r)
with open(OUTD + 'figS14_drift_table.csv', 'w') as f:
    ks = ['id', 'mol', 'N', 'engine', 'precision', 'group', 'dup', 'length_ps', 'sample_ps', 'tskip_ps', 'slope_per_ns', 'slope_se_per_ns', 'sd_resid', 'sd_E', 'src']
    w = csv.DictWriter(f, fieldnames=ks, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
json.dump(rows, open(OUTD + 'figS14_drift_table.json', 'w'), indent=1, default=float)

def usable(mol, minlen=4.5): return [r for r in rows if r['mol'] == mol and not r['dup'] and r['length_ps'] >= minlen]
def centred(r):
    t, E = load(r); m = t >= tskip(t[-1]); return t, (E - E[m].mean())

def band(rs, tmax, dt=0.25, nmin=3):
    g = np.arange(0, tmax + 1e-9, dt); A = np.full((len(rs), len(g)), np.nan)
    for i, r in enumerate(rs):
        t, y = centred(r); m = (g >= t[0]) & (g <= t[-1]); A[i, m] = np.interp(g[m], t, y)
    n = np.sum(np.isfinite(A), 0); ok = n >= nmin
    with np.errstate(all='ignore'):
        mu, sd = np.nanmean(A, 0), np.nanstd(A, 0, ddof=1)
    return g[ok], mu[ok], sd[ok], n[ok]

def draw_overlay(ax, mol, gk, c, minlen=1.0):
    rs = [r for r in usable(mol, minlen) if r['group'] == gk]
    if not rs:
        ax.text(0.5, 0.5, 'no explicit float64\nCHARMM trajectory\nin this snapshot', transform=ax.transAxes, ha='center', va='center', fontsize=6.5, color='0.35')
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        return rs
    tmax = min(110.0, max(r['length_ps'] for r in rs))
    for r in rs:
        t, y = centred(r); m = t <= tmax
        ax.plot(t[m], y[m] * 1e3, color=c, lw=0.5, alpha=0.6, zorder=2)
    if len(rs) >= 3:
        g, mu, sd, n = band(rs, tmax)
        if len(g):
            ax.fill_between(g, (mu - sd) * 1e3, (mu + sd) * 1e3, color=c, alpha=0.25, lw=0, zorder=3)
            ax.plot(g, mu * 1e3, color='k', lw=0.9, zorder=4)
    allv = np.concatenate([centred(r)[1][centred(r)[0] >= tskip(centred(r)[0][-1])] for r in rs]) * 1e3
    lim = 1.6 * np.percentile(np.abs(allv), 99.5); ax.set_ylim(-lim, lim)
    ax.axhline(0, color='0.5', lw=0.4, zorder=1); ax.set_xlim(0, tmax)
    ax.set_xlabel('t since NVE start (ps)'); ax.text(0.97, 0.97, f'n = {len(rs)}', transform=ax.transAxes, ha='right', va='top', fontsize=6)
    return rs

def draw_drift(ax, mol, minlen=4.5, ylab=True):
    rs = usable(mol, minlen); pos = {g[0]: i for i, g in enumerate(GROUPS)}
    for gk, _, c in GROUPS:
        gs = [r for r in rs if r['group'] == gk]; x0 = pos[gk]
        if not gs: continue
        off = np.linspace(-0.22, 0.22, len(gs)) if len(gs) > 1 else [0]
        for o, r in zip(off, gs):
            mk = 'o' if r['length_ps'] >= 100 else ('s' if r['length_ps'] >= 20 else '^')
            ax.errorbar(x0 + o, r['slope_per_ns'], yerr=r['slope_se_per_ns'], fmt=mk, color=c, ms=3.6, mfc=c if r['length_ps'] >= 20 else 'none', lw=0.7, capsize=1.5, zorder=3)
        if len(gs) >= 2:
            s = np.array([r['slope_per_ns'] for r in gs]); mu, se = s.mean(), s.std(ddof=1) / np.sqrt(len(s))
            ax.errorbar(x0 + 0.36, mu, yerr=se, fmt='D', color='k', ms=3, lw=0.9, capsize=2, zorder=4)
            ax.text(x0 + 0.36, mu, f' n={len(s)}', fontsize=5.5, va='bottom', ha='left')
    ax.axhline(0, color='0.5', lw=0.4); ax.set_yscale('symlog', linthresh=1e-5)
    ax.set_xticks(range(len(GROUPS))); ax.set_xticklabels(['CHARMM\nf64', 'CHARMM\ndefault'], fontsize=5.8)
    ax.set_xlim(-0.5, len(GROUPS) - 0.35)
    if ylab: ax.set_ylabel('drift (kcal mol$^{-1}$ ns$^{-1}$ per mol.)', fontsize=6.5)
    return rs

def fig_liquid(mol):
    name = {'ACO': 'acetone', 'DCM': 'dichloromethane'}[mol]
    fig = plt.figure(figsize=(7.2, 5.4)); gs = fig.add_gridspec(2, 4, hspace=0.62, wspace=0.62)
    axs = [fig.add_subplot(gs[0, 2 * k:2 * k + 2]) for k in range(2)]
    for k, (gk, lab, c) in enumerate(GROUPS):
        ax = axs[k]; rs = draw_overlay(ax, mol, gk, c)
        ax.set_title(f'({"ab"[k]}) ' + lab.replace(', ', '\n', 1), loc='left', fontsize=6.3, fontweight='bold', color=ROLE['ink'])
        if k == 0: ax.set_ylabel(r'$[E_{\rm tot}-\langle E_{\rm tot}\rangle]/N$ ($10^{-3}$ kcal mol$^{-1}$)')
    d = fig.add_subplot(gs[1, 0:2]); c = fig.add_subplot(gs[1, 2:4])
    for r in usable(mol, 500):
        t, y = centred(r)
        nb = 80; n = len(t) // nb; tb = t[:n * nb].reshape(n, nb).mean(1); yb = y[:n * nb].reshape(n, nb)
        d.fill_between(tb, (yb.mean(1) - yb.std(1)) * 1e3, (yb.mean(1) + yb.std(1)) * 1e3, color=GCOL[r['group']], alpha=0.25, lw=0)
        d.plot(tb, yb.mean(1) * 1e3, color=GCOL[r['group']], lw=1.0)
        m = t >= r['tskip_ps']; p = np.polyfit(t[m], y[m], 1)
        d.plot(t[m], np.polyval(p, t[m]) * 1e3, color='k', lw=0.8, ls='--')
        d.text(0.98, 0.95, rf"slope {r['slope_per_ns']:+.1e} $\pm$ {r['slope_se_per_ns']:.1e} kcal mol$^{{-1}}$ ns$^{{-1}}$ per mol. (MBB SE)".replace(' kcal', '\nkcal', 1),
               transform=d.transAxes, ha='right', va='top', fontsize=5.8)
    d.axhline(0, color='0.5', lw=0.4); d.set_xlim(0, 1000); d.set_xlabel('t since NVE start (ps)')
    d.set_ylabel(r'$[E-\langle E\rangle]/N$ ($10^{-3}$ kcal mol$^{-1}$)'); d.set_title('(c) 1 ns CHARMM run: 20 ps bins, mean $\\pm$ 1 SD', loc='left', fontsize=6.5, fontweight='bold')
    draw_drift(c, mol); c.set_title('(d) drift slope per run (MBB SE)', loc='left', fontsize=6.5, fontweight='bold')
    h = [Line2D([], [], color='k', marker='D', ls='', ms=3), Line2D([], [], color='0.3', marker='o', ls='', ms=3.6), Line2D([], [], color='0.3', marker='s', ls='', ms=3.6), Line2D([], [], color='0.3', marker='^', mfc='none', ls='', ms=3.6),
         Line2D([], [], color='k', lw=0.9), matplotlib.patches.Patch(color='0.6', alpha=0.4)]
    l = ['group mean $\\pm$ SE of run slopes', 'run $\\geq$100 ps', 'run 20-100 ps', 'run 4.5-20 ps', 'mean over runs (a, b)', '$\\pm$ 1 SD across runs']
    fig.legend(h, l, loc='lower center', ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.03), handlelength=1.5, columnspacing=1.0, fontsize=5.8)
    fig.suptitle(f'{name}: NVE energy conservation, every available CHARMM/MLpot run overlaid (thin lines), by precision', fontsize=7.2, y=0.99)
    fig.savefig(OUTD + f'figS14_conservation_{mol.lower()}.pdf', dpi=200, bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    for mol in ('ACO', 'DCM'): fig_liquid(mol)
    for r in rows:
        if r['length_ps'] >= 5 and not r['dup']:
            print(f"{r['id']:36s} {r['group']:9s} T={r['length_ps']:7.1f} slope={r['slope_per_ns']:+.2e} +- {r['slope_se_per_ns']:.1e}  sd_resid={r['sd_resid']:.2e}")
