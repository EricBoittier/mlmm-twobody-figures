"""Fig. 7 (acetone IR, main text) and SI Figs. D8 / D9, v1: FINAL RI-MP2 models.  Reads ONLY data/figdata/v1_fig07_ir/ (cut by extract/v1/fig07_ir_build_figdata.py)
plus the schematic pictograms in data/renders/ir.  Output: out/fig07_ir_v1.{pdf,png}, out/figD8_ir_full_v1.{pdf,png}, out/figD9_ir_budget_v1.{pdf,png}.
Main figure: (a) spectra, (a') C=O window relative to the mean gas peak, (b) local C=O shift vs cohesive energy h=-E_i/2 (final-model local force constants, 480 molecules; OLS line + frame-bootstrap band), (c) shift vs dHvap,
(d) cumulative Kirkwood factor from the final-model NVT liquid.  D8: normalised IR spectra of DCM and acetone.  D9: (a) estimators, (b) gas peak vs T_vib, (c) budget.
Not drawn on purpose: learned-dipole (E3x) spectra/shifts of the ML/MM models (not recomputed for the final models).
D9(c) model-seed bar: SD of the bond-coordinate shift over 3 independently trained models (d9_seed.json), whisker = 95% CI of the SD (chi-square, n=3)."""
import csv, json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle, ConnectionPatch, PathPatch
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from figstyle import apply_plot_style, find_overlapping_text, ROLE, apply_palette
import figstyle as _fst
apply_plot_style("nature"); apply_palette()
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.5, 'axes.titlesize': 8,
                     'lines.linewidth': 1.0, 'axes.unicode_minus': True, 'pdf.fonttype': 42})
_fst.apply_scientific()
ML, MM, INK, INK2, GRID, MLg = ROLE['mlmm'], ROLE['cgenff'], ROLE['ink'], ROLE['ink2'], ROLE['grid'], ROLE['mlmm_gas']
FD = REPO / 'data/figdata/v1_fig07_ir'; OUT = REPO / 'out'; OUT.mkdir(exist_ok=True); REND = REPO / 'data/renders/ir'
MINUS = '−'
PRINT = []


def fmt(x, nd=1): return f'{x:.{nd}f}'.replace('-', MINUS)
def sg(x, nd=1): return (f'{x:+.{nd}f}').replace('-', MINUS)
def lab(ax, s, dx=0.0, dy=0.0): ax.text(dx, 1.0 + dy, s, transform=ax.transAxes, fontsize=8, fontweight='bold', ha='left', va='bottom')


def finish(fig, name):
    fig.savefig(OUT / f'{name}.pdf'); fig.savefig(OUT / f'{name}.png', dpi=220)
    print(f'[{name}] overlapping text pairs: {find_overlapping_text(fig)}')
    plt.close(fig)


def ticks_inside(ax):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    ax.set_xticks([t for t in ax.get_xticks() if x0 <= t <= x1]); ax.set_yticks([t for t in ax.get_yticks() if y0 <= t <= y1])


def table(name):
    with open(FD / name) as f:
        r = csv.reader(l for l in f if not l.startswith('#')); h = next(r); rows = list(r)
    return h, rows


def cols(name):
    h, rows = table(name); return {k: np.array([float(r[i]) if r[i] != '' else np.nan for r in rows]) for i, k in enumerate(h)}


def band_peak(w, I, lo, hi):
    m = (w >= lo) & (w <= hi); k = np.flatnonzero(m)[np.argmax(I[m])]
    y0, y1, y2 = I[k - 1], I[k], I[k + 1]; d = y0 - 2 * y1 + y2
    return float(w[k] + 0.5 * (y0 - y2) / d * (w[1] - w[0])) if d != 0 else float(w[k])


A = cols('aco_spectra.csv'); WN = A['wn_cm1']; PK = {k: float(v) for k, v in table('aco_peaks.csv')[1]}
CG = {}
for r in table('cgenff_spectra.csv')[1]: CG.setdefault(r[0], []).append((float(r[1]), float(r[2])))
CG = {k: np.array(v).T for k, v in CG.items()}
D9 = json.load(open(FD / 'd9.json')); GK = cols('gk_aco.csv'); GKN = json.load(open(FD / 'gk_aco_numbers.json'))
RUNS_DIP = np.array([PK[f'gas_run{k}_dip_peak'] for k in range(1, 10)]); REF_ML = RUNS_DIP.mean(); LIQ_PK = PK['liquid_dip_peak']; SH_ML = LIQ_PK - REF_ML
WIN_ML, WIN_CG = (1700., 1800.), (1660., 1780.)


def nrm_win(wn, I, lo, hi): return I / I[(wn >= lo) & (wn <= hi)].max()


# =====================================================================================================
def main_fig():
    fig = plt.figure(figsize=(7.1, 4.75))
    top = GridSpec(1, 2, figure=fig, width_ratios=[1.5, 1.0], left=0.075, right=0.990, top=0.955, bottom=0.575, wspace=0.17)
    bot = GridSpec(1, 3, figure=fig, width_ratios=[1.75, 0.80, 1.20], left=0.085, right=0.990, top=0.420, bottom=0.095, wspace=0.31)
    a = fig.add_subplot(top[0]); ia = fig.add_subplot(top[1]); OFF = 3.45
    cw, cwi = CG['aco_liquid'][0], CG['aco_liquid'][1]
    curves = (('liq', WN, A['liquid'], WIN_ML, OFF, ML, '-'), ('gas', WN, A['gas_pooled'], WIN_ML, OFF, ML, '--'),
              ('cl', CG['aco_liquid'][0], CG['aco_liquid'][1], WIN_CG, 0, MM, '-'), ('cg', CG['aco_gas'][0], CG['aco_gas'][1], WIN_CG, 0, MM, '--'))
    for k, w, I, win, off, col, ls in curves:
        y = nrm_win(w, I, *win); m = w <= 3500
        a.plot(w[m], y[m] + off, color=col, ls=ls, lw=0.9 if ls == '-' else 0.8, zorder=3 if ls == '-' else 2)
    a.set_xlim(0, 3400); a.set_ylim(-0.1, 6.7); a.set_xlabel(r'wavenumber (cm$^{-1}$)'); a.set_ylabel('IR intensity (arb. units)')
    a.set_yticks([0, 1, OFF, OFF + 1]); a.set_yticklabels(['0', '1', '0', '1'])
    a.text(60, OFF + 2.35, 'ML/MM', fontsize=7.5, color=ML, fontweight='bold', ha='left', va='bottom'); a.text(60, 2.3, 'CGenFF', fontsize=7.5, color=MM, fontweight='bold', ha='left', va='bottom')
    h = [Line2D([], [], color=INK2, ls='-'), Line2D([], [], color=INK2, ls='--')]
    a.legend(h, ['liquid', 'gas'], loc='lower left', bbox_to_anchor=(0.565, 0.555), frameon=False, handlelength=1.8, ncol=2, borderaxespad=0.2, columnspacing=1.0, fontsize=7)
    lab(a, '(a)', dx=-0.085)
    # ---- a': window relative to the mean of the nine gas-run peaks
    XL = (-58, 48); YT = 2.62; YB = (-0.06, 1.34)
    ref_cg = band_peak(CG['aco_gas'][0], CG['aco_gas'][1], *WIN_CG); pk_cg_liq = band_peak(CG['aco_liquid'][0], CG['aco_liquid'][1], *WIN_CG); sh_cg = pk_cg_liq - ref_cg
    for ref, off, col in ((REF_ML, OFF, ML), (ref_cg, 0, MM)):
        a.add_patch(Rectangle((ref + XL[0], off + YB[0]), XL[1] - XL[0], YB[1] - YB[0], fc=col, alpha=0.14, ec='none', zorder=1))
        a.add_patch(Rectangle((ref + XL[0], off + YB[0]), XL[1] - XL[0], YB[1] - YB[0], fill=False, ec=col, alpha=0.75, lw=0.7, zorder=1))
        a.text(ref - 5, off + YB[1] + 0.06, 'a′', fontsize=7, color=col, ha='center', va='bottom', fontweight='bold')
    for (xa, ya), (xb, yb) in ((((REF_ML + XL[1]), OFF + YB[1]), (0, 1)), (((REF_ML + XL[1]), OFF + YB[0]), (0, 0))):
        fig.add_artist(ConnectionPatch((xa, ya), (xb, yb), coordsA='data', coordsB='axes fraction', axesA=a, axesB=ia, color=ML, alpha=0.45, lw=0.6, zorder=5))
    runs = [np.array([float(r[1 + 1 + k]) for r in table('aco_spectra.csv')[1]]) for k in range(9)]       # gas_run1..9 columns (after wn, liquid, gas_pooled)
    runs = [A[f'gas_run{k}'] for k in range(1, 10)]
    xm = (WN >= REF_ML + XL[0]) & (WN <= REF_ML + XL[1])
    band = np.array([nrm_win(WN, r, REF_ML - 60, REF_ML + 60) for r in runs]); lo_, hi_ = band.min(0), band.max(0)
    ia.fill_between(WN[xm] - REF_ML, lo_[xm], hi_[xm], color=MLg, alpha=0.6, lw=0, zorder=1)
    ia.plot(WN[xm] - REF_ML, band.mean(0)[xm], color=ML, ls='--', lw=0.9, zorder=3)
    lm = nrm_win(WN, A['liquid'], REF_ML - 60, REF_ML + 60); ia.plot(WN[xm] - REF_ML, lm[xm], color=ML, lw=1.1, zorder=4)
    cwn = CG['aco_gas'][0]; xc = (cwn >= ref_cg + XL[0]) & (cwn <= ref_cg + XL[1])
    for key, ls in (('aco_gas', '--'), ('aco_liquid', '-')):
        w, I = CG[key]; y = nrm_win(w, I, ref_cg - 60, ref_cg + 60); ia.plot(w[xc] - ref_cg, y[xc], color=MM, ls=ls, lw=0.9 if ls == '--' else 1.1, zorder=3)
    ia.set_xlim(*XL); ia.set_ylim(0, YT); ia.set_yticks([0, 0.5, 1.0])
    ia.set_xlabel(r'wavenumber relative to the gas peak (cm$^{-1}$)'); ia.set_ylabel('IR intensity (C=O window = 1)')
    ia.axvline(0, ymax=1.0 / YT, color=INK2, lw=0.4, ls=':', zorder=0); ia.axvline(-19.0, ymax=1.0 / YT, color=INK, lw=0.7, zorder=0)
    ia.text(-21.5, 1.03, 'expt.', fontsize=6.8, color=INK, ha='right', va='bottom')
    ia.plot([sh_cg, sh_cg], [1.0, 1.08], color=MM, lw=0.6); ia.text(sh_cg + 1.5, 1.04, sg(sh_cg), fontsize=6.8, color=MM, ha='left', va='bottom', fontweight='bold')
    ia.text(-56, 0.74, 'ML/MM', fontsize=7, color=ML, ha='left', va='bottom', fontweight='bold'); ia.text(24, 0.80, 'CGenFF', fontsize=7, color=MM, ha='left', va='bottom', fontweight='bold')
    ri = json.load(open(REND / 'render_info.json')); yA = 1.22
    ia.annotate('', xy=(SH_ML, yA), xytext=(0, yA), arrowprops=dict(arrowstyle='-|>', color=ML, lw=1.1, mutation_scale=7, shrinkA=0, shrinkB=0), zorder=5)
    ia.plot([SH_ML, SH_ML], [1.0, yA], color=ML, lw=0.6, ls=':'); ia.plot([0, 0], [1.0, yA], color=ML, lw=0.6, ls=':')
    ia.text(0.5 * SH_ML, yA + 0.04, sg(SH_ML), fontsize=6.8, color=ML, ha='center', va='bottom', fontweight='bold')
    from matplotlib.offsetbox import OffsetImage, AnnotationBbox
    zl = 0.080; zg = zl * ri['aco_gas']['A_per_px'] / ri['aco_liquid']['A_per_px']
    for nm, xy, z in (('aco_liquid', (-40, 1.90), zl), ('aco_gas', (21, 1.88), zg)):
        ia.add_artist(AnnotationBbox(OffsetImage(plt.imread(REND / f'{nm}.png'), zoom=z, alpha=0.72, resample=True), xy, xycoords='data', frameon=False, pad=0, box_alignment=(0.5, 0.5), zorder=2))
    ia.text(-20, 2.24, 'liquid', fontsize=7, color=INK2, ha='left', va='center'); ia.text(33, 1.88, 'gas', fontsize=7, color=INK2, ha='left', va='center')
    ticks_inside(ia); lab(ia, "(a′)", dx=-0.18)
    print(f'  a: mean gas peak (9 runs) {REF_ML:.2f} (SD {RUNS_DIP.std(ddof=1):.2f}); liquid peak {LIQ_PK:.2f}; shift {SH_ML:+.2f}; CGenFF gas {ref_cg:.1f} liquid {pk_cg_liq:.1f} shift {sh_cg:+.2f}')
    # ---- (b) local C=O shift of single molecules vs CGenFF-form cohesive energy (final-model local force constants, 30 frames x 16 molecules; extract/v1/fig07b_localk_build_figdata.py)
    b = fig.add_subplot(bot[0]); T7 = table('fig7b_localk_energy_table.csv')[1]; S7 = json.load(open(FD / 'fig7b_summary.json'))
    fr7 = np.array([int(r[0]) for r in T7]); h7 = -np.array([float(r[2]) for r in T7]) / 2; d7 = np.array([float(r[5]) for r in T7]) - S7['nu_gas_local']
    b.scatter(h7, d7, s=4.5, color=ML, alpha=0.6, lw=0, zorder=2, rasterized=True)
    xx = np.linspace(h7.min(), h7.max(), 60); rng = np.random.default_rng(20261206); uf = np.unique(fr7); idxs = {u: np.flatnonzero(fr7 == u) for u in uf}; bl = []; bs = []
    for _ in range(2000):
        ix = np.concatenate([idxs[u] for u in rng.choice(uf, len(uf))]); pp = np.polyfit(h7[ix], d7[ix], 1); bs.append(pp[0]); bl.append(np.polyval(pp, xx))
    lo7, hi7 = np.percentile(bl, [2.5, 97.5], axis=0); p7 = np.polyfit(h7, d7, 1)
    b.fill_between(xx, lo7, hi7, color=INK2, alpha=0.35, lw=0, zorder=3); b.plot(xx, np.polyval(p7, xx), color=INK, lw=0.9, zorder=4)
    b.axhline(0, color=INK2, lw=0.4, ls=':', zorder=0)
    b.set_xlim(-0.5, 10.6); b.set_ylim(-330, 310); b.set_xticks([0, 2, 4, 6, 8, 10]); b.set_yticks([-300, -200, -100, 0, 100, 200])
    b.set_xlabel(r'cohesive energy $h=-E_i/2$ (kcal mol$^{-1}$)'); b.set_ylabel(r'C=O shift $\Delta\tilde\nu_i$ (cm$^{-1}$)', labelpad=2); lab(b, '(b)', dx=-0.15)
    print(f'  b: n {len(h7)} slope {p7[0]:.2f} (json {S7["slope_cm1_per_kcal"]:.2f}); frame-bootstrap CI here {np.percentile(bs, [2.5, 97.5]).round(1)} (json {np.round(S7["slope_ci95"], 1)}); r(h,dnu) {np.corrcoef(h7, d7)[0, 1]:.3f}')
    # ---- (c)
    c = fig.add_subplot(bot[1]); dh = D9['dhvap']
    for name, col, mk, (x, ex), (y, ey) in (('ML/MM', ML, 'o', dh['mlmm'], D9['mlmm']['bond']), ('CGenFF', MM, 's', dh['cgenff'], D9['cgenff']['bond coordinate'])):
        c.errorbar(x, y, ey, ex, fmt=mk, color=col, ms=5, capsize=1.8, lw=0.8, zorder=4); print(f'  c {name}: dHvap {x:.3f}+-{ex:.3f}  bond shift {y:.2f}+-{ey:.2f}')
    c.plot(dh['expt'], -19.0, 'D', color=INK, ms=4.6, zorder=5); c.axhline(0, color=INK2, lw=0.4, ls=':', zorder=0)
    c.set_xlim(7.33, 7.88); c.set_ylim(-26, 8); c.set_xticks([7.4, 7.6, 7.8])
    c.set_xlabel(r'$\Delta H_{\rm vap}$ (kcal mol$^{-1}$)'); c.set_ylabel(r'bond-coordinate shift (cm$^{-1}$)'); lab(c, '(c)', dx=-0.40)
    # ---- (d)
    d = fig.add_subplot(bot[2]); r = GK['r_A']; d.set_xlim(0, 15); d.set_ylim(-1.2, 2.3)
    dmax = max(np.abs(GK['GK_mlmm'] - 1).max(), np.abs(GK['GK_cgenff'] - 1).max())
    for key, col in (('cgenff', MM), ('mlmm', ML)): _gradient_fill(d, np.r_[0.0, r], np.r_[1.0, GK[f'GK_{key}']], 1.0, col, 0.45, dmax)
    for key, col in (('mlmm', ML), ('cgenff', MM)):
        m, e = GK[f'GK_{key}'], GK[f'GK_{key}_se']; d.fill_between(r, m - e, m + e, color=col, alpha=0.5, lw=0, zorder=2); d.plot(r, m, color=col, lw=1.1, ls='-' if key == 'mlmm' else (0, (3.5, 1.5)), zorder=3)
    d.axhline(1.0, color=INK2, lw=0.5, ls=':', zorder=1); d.axhline(0.0, color=INK2, lw=0.4, zorder=1)
    d.set_yticks([-1, 0, 1, 2]); d.set_xlabel(r'$r$ (Å)'); d.set_ylabel(r'cumulative Kirkwood $G_{\rm K}(r)$')
    d.text(8.8, 2.2, 'CGenFF', fontsize=7, color=MM, ha='left', va='top', fontweight='bold'); d.text(6.6, 1.95, 'ML/MM', fontsize=7, color=ML, ha='left', va='top', fontweight='bold')
    d.text(0.3, 1.85, '↑↑ parallel', fontsize=6.8, color=INK2, ha='left', va='bottom'); d.text(0.3, 0.80, '↑↓ antiparallel', fontsize=6.8, color=INK2, ha='left', va='top')
    lab(d, '(d)', dx=-0.22); print('  d', GKN)
    finish(fig, 'fig07_ir_v1')


def _gradient_fill(ax, x, y, base, color, amax, dmax, zorder=0):
    import matplotlib.colors as mc
    poly = ax.fill_between(x, base, y, color='none', lw=0); y0, y1 = ax.get_ylim(); ny = 400; yy = np.linspace(y0, y1, ny)
    a = amax * np.clip(np.abs(yy - base) / dmax, 0, 1) ** 0.8; rgba = np.zeros((ny, 2, 4)); rgba[..., :3] = mc.to_rgb(color); rgba[..., 3] = a[:, None]
    imh = ax.imshow(rgba, extent=(x.min(), x.max(), y0, y1), origin='lower', aspect='auto', interpolation='bilinear', zorder=zorder)
    path = poly.get_paths()[0]; poly.remove(); imh.set_clip_path(PathPatch(path, transform=ax.transData, fc='none', ec='none')); ax.set_ylim(y0, y1)


# =====================================================================================================
def figD8():
    ex = {}
    for r in table('expt_spectra.csv')[1]:
        if r[1] == 'liquid': ex.setdefault(r[0], []).append((float(r[3]), float(r[4])))
    ex = {k: np.array(v).T for k, v in ex.items()}
    S = {'DCM': cols('dcm_spectra.csv'), 'ACO': A}; cgk = {'DCM': 'dcm_liquid', 'ACO': 'aco_liquid'}
    fig, axs = plt.subplots(2, 1, figsize=(7, 4.8), sharex=True, gridspec_kw=dict(left=0.085, right=0.985, top=0.90, bottom=0.095, hspace=0.12))
    lo, hi = 500, 3200
    for ax, mol, tl, lt in zip(axs, ('DCM', 'ACO'), ('DCM', 'Acetone'), 'ab'):
        s = S[mol]; w = s['wn_cm1']; m = (w >= lo) & (w <= hi)
        nm = lambda y, ww: y[(ww >= lo) & (ww <= hi)].max()
        ax.plot(ex[mol][0][(ex[mol][0] >= lo) & (ex[mol][0] <= hi)], ex[mol][1][(ex[mol][0] >= lo) & (ex[mol][0] <= hi)], color=INK, lw=0.7, label='experiment (NIST, liquid)')
        cw, cI = CG[cgk[mol]]; ax.plot(cw[(cw >= lo) & (cw <= hi)], (cI / nm(cI, cw))[(cw >= lo) & (cw <= hi)], color=MM, ls='--', lw=0.7, label='CGenFF liquid')
        ax.plot(w[m], (s['liquid'] / nm(s['liquid'], w))[m], color=ML, lw=0.8, label='ML/MM liquid')
        ax.plot(w[m], (s['gas_pooled'] / nm(s['gas_pooled'], w))[m], color=MLg, ls=':', lw=0.9, label='ML/MM gas')
        ax.set(ylabel='normalised intensity', xlim=(lo, hi)); ax.set_ylim(0, 1.18); ax.set_yticks([0, 0.5, 1.0]); lab(ax, lt, dx=-0.06)
        ax.text(0.99, 0.95, tl, transform=ax.transAxes, ha='right', va='top', weight='bold', fontsize=7)
        pks = {nme: band_peak(w, s[nme], *rng) for nme, rng in ()}
    # VPT2 of the final model (C=O fundamental 1720.1, harmonic 1765.2) on the acetone panel
    for x, t_, ha in ((1720.1, 'VPT2 1720', 'right'), (1765.2, 'harm. 1765', 'left')):
        axs[1].plot([x, x], [1.04, 1.10], color=ML, lw=0.9); axs[1].text(x + (-6 if ha == 'right' else 6), 1.07, t_, fontsize=6.3, color=ML, ha=ha, va='center')
    h, l_ = axs[0].get_legend_handles_labels(); order = [l_.index(k) for k in ('experiment (NIST, liquid)', 'ML/MM liquid', 'ML/MM gas', 'CGenFF liquid')]
    fig.legend([h[i] for i in order], [l_[i] for i in order], loc='upper center', ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.995))
    axs[1].set_xlabel(r'wavenumber (cm$^{-1}$)')
    for mol, key in (('DCM', 'DCM'), ('ACO', 'ACO')):
        s = S[mol]; w = s['wn_cm1']
        print(f'  D8 {mol}: ML/MM liquid dipole maxima ', {nme: round(band_peak(w, s['liquid'], lo_, hi_), 1) for nme, (lo_, hi_) in (({'CCl':(650, 850), 'CH2 wag':(1200, 1330), 'CH2 sc':(1380, 1500)} if mol == 'DCM' else {'C=O': (1700, 1800), 'CH3 def': (1330, 1480)}).items())})
    finish(fig, 'figD8_ir_full_v1')


# =====================================================================================================
def figD9():
    fig = plt.figure(figsize=(7.1, 2.9)); gs = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.0, 1.0], left=0.075, right=0.985, top=0.90, bottom=0.24, wspace=0.75)
    a = fig.add_subplot(gs[0]); ml = D9['mlmm']; cg = D9['cgenff']
    est = [('peak', 'peak'), ('centroid', 'cent'), ('bond coordinate', 'bond'), ('learned dipole (peak)', None)]
    for name, col, dx, mk in (('ML/MM', ML, -0.17, 'o'), ('CGenFF', MM, 0.17, 's')):
        for k, (ec, em) in enumerate(est):
            if name == 'ML/MM':
                if em is None: continue
                y, er = ml[em]
            else: y, er = cg[ec]
            a.errorbar(k + dx, y, er, fmt=mk, color=col, ms=4, capsize=2, lw=0.8)
            a.text(k + dx, y + er + 1.2, fmt(y), fontsize=5.8, color=col, ha='center', va='bottom')
    a.text(3 - 0.17, -9, 'not yet\nrecomputed', fontsize=5.6, color=INK2, ha='center', va='center', linespacing=1.2)
    a.axhline(-19.0, color=INK, lw=0.8); a.axhline(0, color=GRID, lw=0.5, zorder=0); a.set_xlim(-0.5, 3.5); a.set_ylim(-36, 12)
    a.set_xticks(range(4)); a.set_xticklabels(['peak', 'cen-\ntroid', 'bond\ncoord.', 'learned\ndipole'], fontsize=6)
    a.set_ylabel(r'gas$\to$liquid shift (cm$^{-1}$)'); lab(a, '(a)', dx=-0.16); ticks_inside(a)
    a.legend([Line2D([], [], marker='o', ls='', color=ML, ms=4), Line2D([], [], marker='s', ls='', color=MM, ms=4), Line2D([], [], color=INK, lw=0.8)], ['ML/MM', 'CGenFF', 'expt.'], loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, handletextpad=0.2, columnspacing=0.8, fontsize=5.8)
    b = fig.add_subplot(gs[1]); g = D9['gas_runs']; T = np.array([x['Tvib'] for x in g]); P = np.array([x['bond_peak'] for x in g]); tm = D9['tmatch']
    b.plot(T, P, 'o', color=ML, ms=3.6, label='9 gas runs')
    xx = np.array([T.min() - 3, T.max() + 3]); b.plot(xx, tm['peak_at_Tliq'] + tm['slope'] * (xx - D9['T_liq']), color=INK, lw=0.7)
    # SE of the slope
    n = len(T); res = P - np.polyval(np.polyfit(T, P, 1), T); se_sl = np.sqrt((res ** 2).sum() / (n - 2) / ((T - T.mean()) ** 2).sum())
    b.set_xlabel(r'gas $T_{\rm vib}$ (K)'); b.set_ylabel(r'C=O bond-coordinate peak (cm$^{-1}$)'); lab(b, '(b)', dx=-0.22); b.set_yticks([1751.5, 1752.0, 1752.5, 1753.0]); b.set_yticklabels(['1751.5', '1752.0', '1752.5', '1753.0']); b.set_ylim(1751.1, 1753.1)
    b.legend(frameon=False, loc='upper right', handletextpad=0.3, borderaxespad=0.1, fontsize=6)
    print(f'  D9b: slope {tm["slope"]:.4f} +- {se_sl:.4f} cm-1/K, r {tm["r"]:.2f}; extrapolated to 0 K {tm["peak_at_Tliq"] - tm["slope"] * D9["T_liq"]:.1f} (harmonic 1765.2)')
    c = fig.add_subplot(gs[2]); bd = D9['budget']
    items = [('gas sampling', bd['gas']), ('liquid sampling', bd['liq']), ('estimator', bd['est']), ('gas $T$ offset', bd['temp'])]; ys = np.arange(len(items) + 1)[::-1]
    for y, (nme, v) in zip(ys, items): c.barh(y, v, color=ML, height=0.6); c.text(v + 0.012, y, f'{v:.2f}', fontsize=6, va='center')
    c.set_ylim(-0.7, len(items) + 0.6)
    sd = json.load(open(FD / 'd9_seed.json'))['D9c_model_seeds']; v, (cl, ch) = sd['value_sd'], sd['ci_sd']; XM = 1.5
    c.barh(0, v, color=ML, height=0.6); c.plot([cl, XM], [0, 0], color=INK, lw=0.8, zorder=4); c.plot([cl, cl], [-0.15, 0.15], color=INK, lw=0.8, zorder=4)
    c.annotate('', xy=(XM, 0), xytext=(XM - 0.12, 0), arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.8, mutation_scale=6, shrinkA=0, shrinkB=0), zorder=5, annotation_clip=False)
    c.text(XM, 0.42, f'{v:.2f}; 95% CI [{cl:.2f}, {ch:.2f}]', fontsize=6, va='bottom', ha='right', color=INK)
    c.set_yticks(ys); c.set_yticklabels([n for n, _ in items] + ['model seeds\n(SD of 3 models)'], fontsize=6); c.set_xlim(0, XM); c.set_xlabel(r'contribution (cm$^{-1}$)'); lab(c, '(c)', dx=-0.52)
    finish(fig, 'figD9_ir_budget_v1')


if __name__ == '__main__':
    which = sys.argv[1:] or ['main', 'D8', 'D9']
    for w in which: {'main': main_fig, 'D8': figD8, 'D9': figD9}[w]()
