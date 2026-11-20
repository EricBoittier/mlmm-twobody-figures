"""Fig. S14: energy-conservation overlay + drift figures per liquid (NVE runs by engine and precision).
Reads data/analysis/conservation_fp64_v2/data/inventory.json + series/*.npz (64-bit replicas; JAX-MD dt-bug runs excluded). Writes out/figS14_conservation_{aco,dcm}.pdf and the drift table."""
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
from figstyle import repeats_band, equil_span, repeats_legend_handles, SD_ALPHA
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7.5, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.2,
                     'axes.titlesize': 8, 'pdf.fonttype': 42, 'axes.unicode_minus': True})
W = DATA + 'analysis/conservation_fp64_v2/'
INV = json.load(open(W + 'data/inventory.json'))
# JAX-MD NVE runs were made with commit 13880bf90, which passed dt in ps to jax-md (internal unit 1/98.2 ps): 0.0051 fs per step
# instead of 0.5 fs, so they cover only 5-102 fs of physical time. They are withdrawn from this figure (dt_bug_audit, 18 Nov 2026).
INV = [r for r in INV if (r['engine'] != 'JAX-MD' or r['id'].startswith('new_')) and 'slice' not in r['id']]  # keep only the corrected-dt 64-bit replicas of JAX-MD
# fixed order / colours (figstyle.ROLE: CHARMM engine brick + its lighter tint for the default-environment variant).  group key = (engine, precision class)
GROUPS = [('repC', 'float64, replicas: CHARMM/MLpot', ROLE['charmm']),
          ('repJ', 'float64, replicas: JAX-MD', ROLE['jaxmd']),
          ('charmmdef', 'CHARMM, default env (x64 in-process)', ROLE['charmm_def'])]
GCOL = {g[0]: g[2] for g in GROUPS}
PANELS = [(('repC', 'repJ'), 'float64, replicas (CHARMM/MLpot and JAX-MD)', None), ('charmmdef', 'CHARMM, default env (x64 in-process)', ROLE['charmm_def'])]; GLAB = {g[0]: g[1] for g in GROUPS}
# trajectories duplicated bit-for-bit in the bench series (same seed/start, deterministic JAX): keep the longest only
DUP = {'jaxmd_bench_f64_r2', 'jaxmd_bench_f64_warm', 'jaxmd_bench1_f64_0.5ps', 'jaxmd_bench1_f64_2.5ps'}
def group(r):
    if r['id'].startswith('new_'): return 'repC' if r['engine'] != 'JAX-MD' else 'repJ'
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

# Time-series panels (a)-(c) use the shared repeats convention of figstyle (20 Nov 2026): thin line per run, bold mean over the
# runs alive at t (drawn only where >= 2 runs exist), light band +-1 SD between runs, darker band +-SE of the mean, hatched span =
# discarded start of the run (tskip = min(50 ps, 10% of the run); per run, so the span shown is that of the runs filling the panel).
SAMPLE_PS = 0.25   # display only: JAX-MD energies (written every 0.05 ps) are taken every 0.25 ps, the CHARMM sampling, so that the
                   # running mean below averages the same number of samples (and the same noise reduction) for both engines
SMOOTH_PS = 1.25   # running mean (5 samples) applied to every series in (a, b) before plotting; drift/table use the full series

def draw_overlay(ax, mol, gk, c, minlen=1.0):
    gks = gk if isinstance(gk, tuple) else (gk,)
    rs = [r for r in usable(mol, minlen) if r['group'] in gks]
    if not rs:
        ax.text(0.5, 0.5, 'no explicit float64\nCHARMM trajectory\nin this snapshot', transform=ax.transAxes, ha='center', va='center', fontsize=6.5, color='0.35')
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        return rs, []
    tmax = min(110.0, max(r['length_ps'] for r in rs)); drawn = []
    for k in gks:
        rk = [r for r in rs if r['group'] == k]
        if not rk: continue
        S = []
        for r in rk:
            t, y = centred(r); st = max(1, int(round(SAMPLE_PS / np.median(np.diff(t))))); t, y = t[::st], y[::st]
            m = t <= tmax; S.append((t[m], y[m] * 1e3))
        dt = min(np.median(np.diff(t)) for t, _ in S); sm = max(1, int(round(SMOOTH_PS / dt)))
        grid = np.arange(0, tmax + dt / 2, dt)
        res = repeats_band(ax, S, GCOL[k], grid=grid, min_n=2, smooth=sm, zorder=3)
        drawn.append(res)
    # discarded start: the tskip of the runs that span the window (shorter runs discard less, see caption)
    full = [r for r in rs if r['length_ps'] >= 0.9 * tmax] or rs   # runs that span the window; hatch what all of them discard
    t_eq = min(r['tskip_ps'] for r in full)
    equil_span(ax, 0, t_eq)
    allv = np.concatenate([np.concatenate([d['mean'][np.isfinite(d['mean'])], (d['mean'] + d['sd'])[np.isfinite(d['sd'])], (d['mean'] - d['sd'])[np.isfinite(d['sd'])]]) for d in drawn])
    lines = [l.get_ydata() for l in ax.get_lines()]
    allv = np.concatenate([allv] + [np.asarray(y, float) for y in lines])
    lim = 1.15 * np.nanpercentile(np.abs(allv), 99.9); ax.set_ylim(-lim, lim)
    ax.axhline(0, color='0.5', lw=0.4, zorder=1); ax.set_xlim(0, tmax)
    ax.set_xlabel('t since NVE start (ps)')
    # run counts above the axes (right), coloured by engine, so that no label sits on the data
    parts = [(f"{'CHARMM/MLpot' if k != 'repJ' else 'JAX-MD'} n = {sum(r['group'] == k for r in rs)}", GCOL[k]) for k in gks]
    txt = None
    for s_, col in parts[::-1]:
        if txt is None: txt = ax.annotate(s_, xy=(1, 1), xycoords='axes fraction', xytext=(0, 2), textcoords='offset points', ha='right', va='bottom', fontsize=6, color=col)
        else: txt = ax.annotate(s_ + ',  ', xy=(0, 0), xycoords=txt, ha='right', va='bottom', fontsize=6, color=col)
    return rs, drawn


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
    ax.set_xticks(range(len(GROUPS))); ax.set_xticklabels(['CHARMM\nf64 repl.', 'JAX-MD\nf64 repl.', 'CHARMM\ndefault'], fontsize=5.8)
    ax.set_xlim(-0.5, len(GROUPS) - 0.35)
    ax.annotate('float64, replicas', xy=(0.5, 1.0), xycoords=('data', 'axes fraction'), xytext=(0, 1.5), textcoords='offset points', ha='center', va='bottom', fontsize=5.6, color=ROLE['ink'])
    ax.plot([-0.25, 1.25], [1.0, 1.0], transform=ax.get_xaxis_transform(), color=ROLE['ink'], lw=0.6, clip_on=False)
    if ylab: ax.set_ylabel('drift (kcal mol$^{-1}$ ns$^{-1}$ per mol.)', fontsize=6.5)
    return rs

def fig_liquid(mol):
    name = {'ACO': 'acetone', 'DCM': 'dichloromethane'}[mol]
    fig = plt.figure(figsize=(7.2, 5.6)); gs = fig.add_gridspec(2, 4, hspace=0.62, wspace=0.62)
    axs = [fig.add_subplot(gs[0, 2 * k:2 * k + 2]) for k in range(2)]
    for k, (gk, lab, c) in enumerate(PANELS):
        ax = axs[k]; rs, _ = draw_overlay(ax, mol, gk, c)
        ax.set_title(f'({"ab"[k]}) ' + ('float64 replicas' if k == 0 else 'CHARMM, default env (x64 in-process)'), loc='left', fontsize=6.3, fontweight='bold', color=ROLE['ink'], pad=11)
        if k == 0: ax.set_ylabel(r'$[E_{\rm tot}-\langle E_{\rm tot}\rangle]/N$ ($10^{-3}$ kcal mol$^{-1}$)')
    d = fig.add_subplot(gs[1, 0:2]); c = fig.add_subplot(gs[1, 2:4])
    for r in usable(mol, 500):
        if r['group'].startswith('rep'): continue
        t, y = centred(r); col = GCOL[r['group']]
        nb = 80; n = len(t) // nb; tb = t[:n * nb].reshape(n, nb).mean(1); yb = y[:n * nb].reshape(n, nb)
        # single run: the bin means are drawn as one repeat line; the light band is the within-bin SD (no between-run SD/SE exists)
        d.fill_between(tb, (yb.mean(1) - yb.std(1)) * 1e3, (yb.mean(1) + yb.std(1)) * 1e3, color=col, alpha=SD_ALPHA, lw=0, zorder=1)
        d.plot(tb, yb.mean(1) * 1e3, color=col, lw=0.9, alpha=0.9, zorder=3)
        m = t >= r['tskip_ps']; p = np.polyfit(t[m], y[m], 1)
        d.plot(t[m], np.polyval(p, t[m]) * 1e3, color='k', lw=0.8, ls='--', zorder=4)
        equil_span(d, 0, r['tskip_ps'])
        d.text(0.98, 0.95, rf"slope {r['slope_per_ns']:+.1e} $\pm$ {r['slope_se_per_ns']:.1e} kcal mol$^{{-1}}$ ns$^{{-1}}$ per mol. (MBB SE)".replace(' kcal', '\nkcal', 1),
               transform=d.transAxes, ha='right', va='top', fontsize=5.8)
    d.axhline(0, color='0.5', lw=0.4); d.set_xlim(0, 1000); d.set_xlabel('t since NVE start (ps)')
    d.set_ylabel(r'$[E-\langle E\rangle]/N$ ($10^{-3}$ kcal mol$^{-1}$)')
    d.set_title('(c) 1 ns CHARMM run (single run): 20 ps bin means,\nband $\\pm$ 1 SD within bin', loc='left', fontsize=6.3, fontweight='bold')
    draw_drift(c, mol); c.set_title('(d) drift slope per run (MBB SE)', loc='left', fontsize=6.5, fontweight='bold', pad=11)
    h = [Line2D([], [], color='k', marker='D', ls='', ms=3), Line2D([], [], color='0.3', marker='o', ls='', ms=3.6), Line2D([], [], color='0.3', marker='s', ls='', ms=3.6), Line2D([], [], color='0.3', marker='^', mfc='none', ls='', ms=3.6),
         Line2D([], [], color='k', lw=0.8, ls='--')]
    l = ['(d) group mean $\\pm$ SE of run slopes', '(d) run $\\geq$100 ps', '(d) run 20-100 ps', '(d) run 4.5-20 ps', '(c) linear fit after discarded start']
    hr, lr = repeats_legend_handles()
    lr = ['(a, b) ' + s if i < 4 else s for i, s in enumerate(lr)]; lr[0] += f' ({SMOOTH_PS:g} ps running mean)'
    hr.append(matplotlib.patches.Patch(facecolor='0.35', alpha=SD_ALPHA + 0.08, lw=0)); lr.append('(c) $\\pm$1 SD within 20 ps bin (single run)')
    fig.legend(hr + h, lr + l, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07), handlelength=1.5, columnspacing=1.0, fontsize=5.8)
    fig.suptitle(f'{name}: NVE energy conservation, every available run overlaid (thin lines), by precision', fontsize=7.2, y=0.99)
    fig.savefig(OUTD + f'figS14_conservation_{mol.lower()}.pdf', dpi=200, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    for mol in ('ACO', 'DCM'): fig_liquid(mol)
    for r in rows:
        if r['length_ps'] >= 5 and not r['dup']:
            print(f"{r['id']:36s} {r['group']:9s} T={r['length_ps']:7.1f} slope={r['slope_per_ns']:+.2e} +- {r['slope_se_per_ns']:.1e}  sd_resid={r['sd_resid']:.2e}")
