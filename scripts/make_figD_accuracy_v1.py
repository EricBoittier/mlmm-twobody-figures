"""Data-supplement figures D1 (E_int parity), D2 (force parity), D3 (rigid dimer maps) of the FINAL RI-MP2 models: out/figD{1,2,3}_*_v1.pdf.
Reads only data/figdata/v1_figD/ (built by extract/v1/figD_build_figdata.py). Run: python scripts/make_figD_accuracy_v1.py"""
import sys, os, csv, json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from figstyle import apply_plot_style, find_overlapping_text, ROLE, apply_palette
import figstyle as _fst
OUT = str(REPO / 'out') + '/'; os.makedirs(OUT, exist_ok=True)
FD = REPO / 'data/figdata/v1_figD'
apply_plot_style('nature'); apply_palette()
plt.rcParams.update({'font.size': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
                     'axes.titlesize': 8, 'lines.linewidth': 1.0, 'pdf.fonttype': 42})
_fst.apply_scientific()
K = ROLE['ref']; NAME = {'dcm': 'DCM', 'aco': 'Acetone'}
KC = r'(kcal mol$^{-1}$)'; KCA = r'(kcal mol$^{-1}$ Å$^{-1}$)'
ST = json.load(open(FD / 'stats.json'))
rd = lambda n: list(csv.DictReader(l for l in open(FD / n) if not l.startswith('#')))
lab = lambda ax, s, dx=-0.2: ax.text(dx, 1.03, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='left')
stat = lambda ax, s, loc='tl': ax.text(0.04 if loc == 'tl' else 0.96, 0.96 if loc == 'tl' else 0.04, s, transform=ax.transAxes, fontsize=6.8,
                                       va='top' if loc == 'tl' else 'bottom', ha='left' if loc == 'tl' else 'right', linespacing=1.3)
figs = {}
from matplotlib.colors import ListedColormap
CAR = ListedColormap(plt.get_cmap('caramel')(np.linspace(0.12, 1, 256)), 'caramel_trunc')


def prune(fig):
    # drop tick positions outside the view (their hidden labels are what find_overlapping_text reports)
    for ax in fig.axes:
        for get, setf, lim in ((ax.get_xticks, ax.set_xticks, ax.get_xlim()), (ax.get_yticks, ax.set_yticks, ax.get_ylim())):
            lo, hi = sorted(lim); t = [x for x in get() if lo - 1e-9 <= x <= hi + 1e-9]
            if ax.get_xscale() == 'log' and get is ax.get_xticks: continue
            if ax.get_yscale() == 'log' and get is ax.get_yticks: continue
            setf(t)

# ---- D1: E_int parity (top) and signed error against R_AB (bottom), liquid test set ---------------------------------------
R1 = rd('eint_parity.csv')
fig, axs = plt.subplots(2, 2, figsize=(5.8, 5.2), constrained_layout=True, gridspec_kw={'height_ratios': [1.25, 1]})
for j, mol in enumerate(('dcm', 'aco')):
    r = [x for x in R1 if x['mol'] == mol]
    rc, a, b = (np.array([float(x[k]) for x in r]) for k in ('r_com_A', 'E_ref', 'E_ml'))
    o = np.argsort(-rc); ax = axs[0, j]
    lo, hi = a.min(), a.max(); pad = 0.06 * (hi - lo); lim = (lo - pad, hi + pad)
    sc = ax.scatter(a[o], b[o], c=rc[o], s=5, cmap=CAR, vmin=3, vmax=9, lw=0, rasterized=True)
    ax.plot(lim, lim, color=K, lw=0.5, zorder=0); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal')
    s_ = ST[mol]
    stat(ax, f"{NAME[mol]}\nMAE {s_['E_int_MAE']:.2f}, RMSE {s_['E_int_RMSE']:.2f}\nn = {s_['n_dimers']:,}")
    ax.set_xlabel(r'$E_{\rm int}$, RI-MP2 ' + KC); ax.set_ylabel(r'$E_{\rm int}$, ML ' + KC); lab(ax, '(' + 'ab'[j] + ')')
    cb = fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.02); cb.set_label(r'centroid distance $R_{AB}$ (Å)', fontsize=7)
    ax = axs[1, j]; d = b - a
    ax.axhline(0, color=K, lw=0.5); ax.scatter(rc, d, s=4, color=ROLE['mlmm'], lw=0, alpha=0.6, rasterized=True)
    ax.axvspan(4.5, 6.0, color='0.90', lw=0, zorder=0)
    ax.set_xlim(2.5, 12); lim_ = 1.05 * np.percentile(np.abs(d), 99.5); ax.set_ylim(-lim_, lim_)
    ax.set_xlabel(r'centroid distance $R_{AB}$ (Å)'); ax.set_ylabel(r'$\Delta E_{\rm int}$, ML $-$ RI-MP2 ' + KC); lab(ax, '(' + 'cd'[j] + ')')
    n_out = int((np.abs(d) > lim_).sum())
    if n_out: stat(ax, f'{n_out} points outside', 'br')
figs['figD1_eint_parity_v1'] = fig

# ---- D2: force parity ----------------------------------------------------------------------------------------------------
R2 = rd('force_hist2d.csv')
fig, axs = plt.subplots(2, 2, figsize=(5.6, 5.4), constrained_layout=True)
for i, mol in enumerate(('dcm', 'aco')):
    for j, kind in enumerate(('monomers', 'dimers')):
        r = [x for x in R2 if x['mol'] == mol and x['set'] == kind]
        H = np.array([[float(x[f'j{c}']) for c in range(120)] for x in sorted(r, key=lambda x: int(x['i_ref']))]); lim = float(r[0]['lim'])
        ax = axs[i, j]
        e = np.linspace(-lim, lim, 121)
        pc = ax.pcolormesh(e, e, np.ma.masked_where(H.T == 0, H.T), cmap=CAR, norm=LogNorm(1, H.max()), rasterized=True)
        ax.plot([-lim, lim], [-lim, lim], color=K, lw=0.5)
        ax.set_aspect('equal'); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        s = ST[mol]['forces'][kind]
        stat(ax, f"{NAME[mol]}, {kind}\nMAE {s['MAE']:.3f}, RMSE {s['RMSE']:.3f}\nn = {s['n']:,}")
        ax.set_xlabel(r'$F_{\rm ref}$ ' + KCA); ax.set_ylabel(r'$F_{\rm ML}$ ' + KCA); lab(ax, '(' + 'abcd'[2 * i + j] + ')')
        cb = fig.colorbar(pc, ax=ax, shrink=0.75, pad=0.02); cb.set_label('components per bin', fontsize=7)
figs['figD2_force_parity_v1'] = fig

# ---- D3: rigid dimer maps (axis y) ----------------------------------------------------------------------------------------
fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.3), constrained_layout=True)
for i, mol in enumerate(('dcm', 'aco')):
    r = [x for x in rd(f'scan_maps_{mol}.csv') if x['axis'] == 'y']
    g = lambda k: np.array([float(x[k]) for x in r])
    Rg, th, dm, ref, ml = g('R_A'), g('theta_deg'), g('dmin_A'), g('E_mp2'), g('E_ml')
    Ru, Tu = np.unique(Rg), np.unique(th)
    grid = lambda v: np.array([[v[(Rg == a) & (th == b)][0] for a in Ru] for b in Tu])
    Z = {'ref': grid(ref), 'ml': grid(ml), 'dm': grid(dm)}
    dR = (Ru[1] - Ru[0]) / 2; dT = (Tu[1] - Tu[0]) / 2
    Re = np.r_[Ru - dR, Ru[-1] + dR]; Te = np.r_[Tu - dT, Tu[-1] + dT]
    for j, (v, ttl, cm, nm) in enumerate(((Z['ref'], 'RI-MP2', 'caramel', Normalize(-6, 12)), (Z['ml'], 'ML', 'caramel', Normalize(-6, 12)),
                                          (Z['ml'] - Z['ref'], 'ML $-$ RI-MP2', 'teal_caramel', Normalize(-2, 2)))):
        ax = axs[i, j]; ax.set_facecolor('#C9C3BA')
        pc = ax.pcolormesh(Re, Te, np.ma.masked_where(Z['dm'] < 1.4, v), cmap=cm, norm=nm, rasterized=True)
        ax.set_xlabel(r'centroid distance $R$ (Å)'); ax.set_ylabel(r'rotation angle $\theta$ (deg)'); lab(ax, '(' + 'abcdef'[3 * i + j] + ')', dx=-0.24)
        ax.set_title(f'{NAME[mol]}, {ttl}')
        cb = fig.colorbar(pc, ax=ax, shrink=0.85, pad=0.02, extend='both'); cb.set_label((r'$E_{\rm int}$ ' + KC) if j < 2 else r'$\Delta E_{\rm int}$ ' + KC, fontsize=7)
figs['figD3_rotation_maps_v1'] = fig

for n, f in figs.items():
    f.canvas.draw(); prune(f)
    f.savefig(OUT + n + '.pdf'); f.savefig(OUT + n + '.png', dpi=150)
    print(n, 'overlapping text pairs:', find_overlapping_text(f))
