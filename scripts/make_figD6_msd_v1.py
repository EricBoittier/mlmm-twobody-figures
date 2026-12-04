"""Data-supplement Fig. D6, v1: centre-of-mass MSD of the NVT liquids from the final RI-MP2 ML/MM models (DCM, acetone).
Reads ONLY data/figdata/v1_figD6_msd/ (extract/v1/figD6_msd_build_figdata.py).  Output: out/figD6_msd_v1.pdf."""
import csv, os, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO))
from figstyle import ROLE, find_overlapping_text, apply_plot_style, apply_palette
import figstyle as _fst
apply_plot_style("nature"); apply_palette()
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7.5, 'xtick.labelsize': 6.6, 'ytick.labelsize': 6.6, 'legend.frameon': False, 'pdf.fonttype': 42}); _fst.apply_scientific()
ML, K = ROLE['mlmm'], ROLE['ref']
FD = REPO / 'data/figdata/v1_figD6_msd'
def load(n): return list(csv.DictReader(l for l in open(FD / n) if not l.startswith('#')))
M = {}
for r in load('msd.csv'): M.setdefault(r['mol'], []).append([float(r[k]) for k in ('lag_ps', 'msd_full', 'msd_w1', 'msd_w2', 'msd_w3')])
M = {k: np.array(v).T for k, v in M.items()}; F = {r['mol']: r for r in load('fits.csv')}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), constrained_layout=True)
for a, mol, nm, tag in ((axs[0], 'DCM', 'DCM, 600 ps', '(a)'), (axs[1], 'ACO', 'acetone, 900 ps', '(b)')):
    lag, full, *w = M[mol]; f = F[mol]; lo, hi = float(f['fit_lo_ps']), float(f['fit_hi_ps']); nseg = len(lag)
    W = np.array(w); se = W.std(0, ddof=1) / np.sqrt(3); mseg = lag <= lag.max()
    a.axvspan(lo, hi, color='0.93', lw=0, zorder=0)
    W = [y for y in W if not np.all(np.isnan(y))]
    for i, y in enumerate(W): a.plot(lag, y, color=ML, lw=0.5, alpha=0.5, label=f'{len(W)} segments' if i == 0 else None)
    a.fill_between(lag, full - se, full + se, color=ML, alpha=0.3, lw=0)
    a.plot(lag, full, color=ML, lw=1.2, label='whole trajectory')
    m = (lag >= lo) & (lag <= hi); a.plot(lag[m], float(f['slope_full']) * lag[m] + float(f['icpt_full']), color=K, ls='--', lw=0.8, label='linear fit')
    a.set(xlim=(0, lag.max()), ylim=(0, None), xlabel='lag (ps)', ylabel=r'centre-of-mass MSD (Å$^2$)')
    a.set_title(f'{tag}', loc='left', fontsize=8, fontweight='bold', pad=3); a.set_title(nm, loc='right', fontsize=6.8, pad=3, color='0.25')
    D, e = float(f['D_inf_full']), float(f['D_inf_se_windows'])
    a.text(0.97, 0.05, f'$D_\\infty$ = {D:.2f} $\\pm$ {e:.2f} $\\times10^{{-9}}$ m$^2$ s$^{{-1}}$\nfit {lo:.0f}–{hi:.0f} ps', transform=a.transAxes, ha='right', va='bottom', fontsize=6.6)
    a.legend(loc='upper left', fontsize=6.5)
os.makedirs(REPO / 'out', exist_ok=True); fig.savefig(REPO / 'out/figD6_msd_v1.pdf'); print('figD6 text overlaps:', find_overlapping_text(fig))
