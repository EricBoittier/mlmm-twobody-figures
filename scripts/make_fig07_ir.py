"""Fig. 5 (IR hero, fig07_ir.pdf) and SI Fig. S15 (ordering of liquid acetone, figS15_ir_ordering.pdf), from saved data only.
Data: data/figdata/ir_redesign/ (small bundle written by analysis/ir_figure_2026-11-18/scripts/s1..s5; no MD, no cluster access).
Panels of the main figure:
 (a) full IR spectrum 0-4000 cm-1, ML/MM (stacked above) and CGenFF, liquid (solid) vs gas (dashed); inset: C=O window, wavenumber relative to the gas peak,
     with the band of the 10 gas replicas (fixed-charge dipole, same estimator) and the shifts with their uncertainty budget.
 (b) per-molecule link: local C=O frequency of single molecules in the ML/MM liquid against the molecule's CGenFF-form nonbonded cohesive energy h = -E_i/2
     (mean of h + RT = Delta H_vap of that energy function); experiment dashed.
 (c) shift against Delta H_vap for ML/MM, CGenFF and experiment (lambda_eps-scaled ML/MM: Delta H_vap known, shift not simulated).
 (d) orientational ordering: cumulative Kirkwood G_K(r) of the NVT liquids (ML/MM vs CGenFF).
Usage: python scripts/make_fig07_ir.py [--bundle DIR] [--out DIR] [--ir-only main,si,budget]"""
import sys, os, json, csv, argparse
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle, ConnectionPatch
HERE = Path(__file__).resolve().parent
REPO = HERE if (HERE / 'figstyle.py').exists() else HERE.parent       # reproducer: scripts/ below the repo root; manuscript repo: next to figstyle.py
sys.path.insert(0, str(REPO))
from figstyle import apply_plot_style, find_overlapping_text, ROLE, apply_palette

ap = argparse.ArgumentParser()
def _first(*c):
    return next((str(p) for p in c if Path(p).exists()), str(c[0]))


ap.add_argument('--bundle', default=os.environ.get('IR_BUNDLE', _first(REPO / 'data' / 'figdata' / 'ir_redesign', REPO / 'figdata' / 'ir_redesign')))
ap.add_argument('--out', default=str(REPO / 'figures' / 'main') if (REPO / 'figures' / 'main').is_dir() else str(REPO / 'out'))
ap.add_argument('--shifts', default=os.environ.get('IR_SHIFTS_CSV', _first(REPO / 'data' / 'figdata' / 'pbc_charges_ir' / 'ir_b_shifts.csv', REPO / 'figdata' / 'pbc_charges_ir' / 'ir_b_shifts.csv')))
ap.add_argument('--ir-only', dest='ir_only', default='main,si,budget')
args, _ = ap.parse_known_args()
BD = Path(args.bundle); OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
OUT_SI = REPO / 'figures' / 'si' if (REPO / 'figures' / 'si').is_dir() and OUT == REPO / 'figures' / 'main' else OUT

apply_plot_style("nature"); apply_palette()
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.5, 'axes.titlesize': 8,
                     'lines.linewidth': 1.0, 'axes.unicode_minus': True, 'pdf.fonttype': 42})
ML, MM, INK, INK2, GRID = ROLE['mlmm'], ROLE['cgenff'], ROLE['ink'], ROLE['ink2'], ROLE['grid']
MLg = ROLE['mlmm_gas']
RT = 0.0019872043 * 302.45          # kcal/mol at the liquid temperature of the 300 K ML/MM run
RNG = np.random.default_rng(20261118)
MINUS = '−'


def fmt(x, nd=1):
    return f'{x:.{nd}f}'.replace('-', MINUS)


def sg(x, nd=1):
    return (f'{x:+.{nd}f}').replace('-', MINUS)


def lab(ax, s, dx=0.0, dy=0.0):
    ax.text(dx, 1.0 + dy, s, transform=ax.transAxes, fontsize=8, fontweight='bold', ha='left', va='bottom')


def finish(fig, name):
    fig.savefig((OUT_SI if name.startswith('figS') else OUT) / (name + '.pdf'))
    print(f'[{name}] overlapping text pairs: {find_overlapping_text(fig)}')
    plt.close(fig)


B = json.load(open(BD / 'ir_budget.json'))
S = np.load(BD / 'ir_full_spectra.npz')
WN = S['mlmm_liquid_wn']
# C=O windows of the dipole spectrum (ML/MM near 1.8e3, CGenFF near 1.72e3)
WIN = {'mlmm': (1740., 1860.), 'cgenff': (1660., 1780.)}


def band_peak(w, I, lo, hi, refine=True):
    m = (w >= lo) & (w <= hi); k = np.flatnonzero(m)[np.argmax(I[m])]
    if refine and 0 < k < len(w) - 1:          # parabola through three grid points
        y0, y1, y2 = I[k - 1], I[k], I[k + 1]; d = (y0 - 2 * y1 + y2)
        return float(w[k] + 0.5 * (y0 - y2) / d * (w[1] - w[0])) if d != 0 else float(w[k])
    return float(w[k])


def curve(key, model):
    return S[key + '_I'] / S[key + '_I'][(WN >= WIN[model][0]) & (WN <= WIN[model][1])].max()


# =====================================================================================================
# per-molecule coupling and ordering statistics (computed from the stored arrays on every run)
# =====================================================================================================
def coupling_stats():
    z = np.load(BD / 'coupling_mlmm.npz'); E = z['E'].astype(float); rc = z['r_CO'].astype(float)
    rows = list(csv.DictReader(open(BD / 'localk_energy_table.csv')))
    rco_i = np.array([float(r['r_CO_A']) for r in rows]); e = np.array([float(r['E_i_kcal']) for r in rows]); nu = np.array([float(r['nu_local_cm1']) for r in rows]); fr = np.array([int(r['frame']) for r in rows])
    nu_gas = float(z['nu_gas_local']); h = -e / 2; d = nu - nu_gas
    out = dict(h=h, dnu=d, rco_i=rco_i, frame=fr, h_all=(-E / 2).ravel(), rco_all=rc.ravel(), E=E, rc=rc, nu_gas=nu_gas, shift_local=float(z['shift_local']))
    uf = np.unique(fr); sl = []; cs = []; rs = []
    zc = np.load(BD / 'coupling_cgenff.npz'); Ec = zc['E'].astype(float); rcc = zc['r_CO'].astype(float)
    cc = []
    for _ in range(1000):
        s = RNG.choice(uf, len(uf)); idx = np.concatenate([np.flatnonzero(fr == u) for u in s]); sl.append(np.polyfit(h[idx], d[idx], 1)[0])
        f = RNG.integers(0, E.shape[0], E.shape[0]); rs.append(np.corrcoef(E[f].ravel(), rc[f].ravel())[0, 1])
        f = RNG.integers(0, Ec.shape[0], Ec.shape[0]); cc.append(np.corrcoef(Ec[f].ravel(), rcc[f].ravel())[0, 1])
    out.update(slope=np.polyfit(h, d, 1), slope_ci=np.percentile(sl, [2.5, 97.5]), r_E_rco=np.corrcoef(E.ravel(), rc.ravel())[0, 1], r_ci=np.percentile(rs, [2.5, 97.5]),
               r_sample=np.corrcoef(h, d)[0, 1], rco_mean=rc.mean(), E_mean=E.mean(), E_se=E.mean(1).std(ddof=1) / np.sqrt(E.shape[0]),
               r_cg=np.corrcoef(Ec.ravel(), rcc.ravel())[0, 1], r_cg_ci=np.percentile(cc, [2.5, 97.5]), E_cg=Ec.mean(), E_cg_se=Ec.mean(1).std(ddof=1) / np.sqrt(Ec.shape[0]),
               rco_cg=rcc.mean(), RT_cg=0.0019872043 * 303.0)
    return out


_ORD = {}


def ordering_stats():
    if _ORD:
        return _ORD
    res = _ORD
    for tag in ('mlmm', 'cgenff'):
        z = np.load(BD / f'ordering_frames_{tag}.npz'); n = z['com'].shape[1]; rho = n / float(np.prod(z['box'][0]))
        res[tag] = dict(zip(('rc', 'c', 'nfr', 'n'), _order(z, rho)))
        M2 = (z['mu'].astype(float).sum(1) ** 2).sum(-1); m2 = (z['mu'].astype(float) ** 2).sum(-1).mean(1)
        blk = [M2[i].mean() / (n * m2[i].mean()) for i in np.array_split(np.arange(len(M2)), 5)]
        res[tag]['GKbox'] = (float(M2.mean() / (n * m2.mean())), float(np.std(blk, ddof=1) / np.sqrt(5)))
    return res


EDGES = np.arange(0.0, 15.0 + 1e-9, 0.25)


def _frame_hist(com, mu, box):
    n = len(com); d = com[:, None] - com[None]; d -= box * np.round(d / box); iu = np.triu_indices(n, 1); r = np.linalg.norm(d, axis=-1)[iu]
    mag = np.linalg.norm(mu, axis=-1); dots = (mu @ mu.T)[iu]; c = dots / (mag[:, None] * mag[None])[iu]
    return np.array([2 * np.histogram(r, EDGES, weights=w)[0] for w in (np.ones_like(r), c, 1.5 * c ** 2 - 0.5, dots, (c < -0.5).astype(float), (c > 0.5).astype(float))]), float((mag ** 2).mean())


def _order(z, rho, nblk=5):
    com = z['com'].astype(float); mu = z['mu'].astype(float); box = z['box'].astype(float); n = com.shape[1]
    vol = 4 / 3 * np.pi * (EDGES[1:] ** 3 - EDGES[:-1] ** 3); rc = 0.5 * (EDGES[1:] + EDGES[:-1])
    cur = {k: [] for k in ('g', 'g1', 'g2', 'GK', 'anti_frac', 'par_frac', 'anti', 'par', 'nnb')}
    for idx in np.array_split(np.arange(len(com)), nblk):
        H = 0; m2 = 0
        for f in idx:
            h, m = _frame_hist(com[f], mu[f], box[f]); H = H + h; m2 += m
        H = H / len(idx); m2 /= len(idx); cnt = np.where(H[0] > 0, H[0], np.nan)
        cur['g'].append(H[0] / n / (rho * vol)); cur['g1'].append(H[1] / cnt); cur['g2'].append(H[2] / cnt); cur['GK'].append(1 + np.cumsum(H[3] / n) / m2)
        cur['anti_frac'].append(H[4] / cnt); cur['par_frac'].append(H[5] / cnt); cur['anti'].append(np.cumsum(H[4] / n)); cur['par'].append(np.cumsum(H[5] / n)); cur['nnb'].append(np.cumsum(H[0] / n))
    return rc, {k: np.array(v) for k, v in cur.items()}, len(com), n


def mse(a):
    return a.mean(0), a.std(0, ddof=1) / np.sqrt(len(a))


# =====================================================================================================
# main figure
# =====================================================================================================
def ticks_inside(ax):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    ax.set_xticks([t for t in ax.get_xticks() if x0 <= t <= x1]); ax.set_yticks([t for t in ax.get_yticks() if y0 <= t <= y1])


def main_fig():
    fig = plt.figure(figsize=(7.1, 5.1))
    top = GridSpec(1, 2, figure=fig, width_ratios=[1.5, 1.0], left=0.075, right=0.985, top=0.955, bottom=0.56, wspace=0.20)
    bot = GridSpec(1, 3, figure=fig, width_ratios=[1.45, 1.0, 1.2], left=0.075, right=0.985, top=0.40, bottom=0.095, wspace=0.40)
    a = fig.add_subplot(top[0]); ia = fig.add_subplot(top[1])
    OFF = 3.45
    for key, model, off, col, ls in (('mlmm_liquid', 'mlmm', OFF, ML, '-'), ('mlmm_gas', 'mlmm', OFF, ML, '--'), ('cgenff_liquid', 'cgenff', 0, MM, '-'), ('cgenff_gas', 'cgenff', 0, MM, '--')):
        y = curve(key, model); m = WN <= 3500
        a.plot(WN[m], y[m] + off, color=col, ls=ls, lw=0.9 if ls == '-' else 0.8, zorder=3 if ls == '-' else 2)
    a.set_xlim(0, 3400); a.set_ylim(-0.1, 6.7)
    a.set_xlabel(r'wavenumber (cm$^{-1}$)'); a.set_ylabel('IR intensity (arb. units;\neach curve scaled to its C=O band)')
    a.set_yticks([0, 1, OFF, OFF + 1]); a.set_yticklabels(['0', '1', '0', '1'])
    a.text(1385, OFF + 2.78, r'CH$_3$ def.', fontsize=6.3, color=INK2, ha='center', va='bottom')
    a.text(1075, OFF + 1.95, 'C$-$C', fontsize=6.3, color=INK2, ha='right', va='bottom')
    a.text(3110, OFF + 0.95, r'C$-$H', fontsize=6.3, color=INK2, ha='center', va='bottom')
    a.text(2935, 1.55, r'C$-$H', fontsize=6.3, color=INK2, ha='center', va='bottom')
    a.text(1480, 1.2, r'CH$_3$ def.', fontsize=6.3, color=INK2, ha='right', va='bottom')
    a.text(1720, 1.5, 'C=O (a\u2032)', fontsize=6.3, color=MM, ha='center', va='bottom', fontweight='bold')
    a.text(1800, OFF + 1.5, 'C=O (a\u2032)', fontsize=6.3, color=ML, ha='center', va='bottom', fontweight='bold')
    a.text(60, OFF + 2.35, 'ML/MM', fontsize=7, color=ML, fontweight='bold', ha='left', va='bottom')
    a.text(60, 2.3, 'CGenFF', fontsize=7, color=MM, fontweight='bold', ha='left', va='bottom')
    h = [Line2D([], [], color=INK2, ls='-'), Line2D([], [], color=INK2, ls='--')]
    a.legend(h, ['liquid', 'gas'], loc='upper right', frameon=False, handlelength=1.8, ncol=1, borderaxespad=0.2)
    lab(a, '(a)', dx=-0.085)
    zr = {}
    for model, off, col in (('mlmm', OFF, ML), ('cgenff', 0, MM)):
        lo, hi = WIN[model]; zr[model] = Rectangle((lo + 25, off - 0.06), hi - lo - 50, 1.40, fill=False, ec=col, lw=0.7, ls=':', zorder=1); a.add_patch(zr[model])

    # ---- zoom panel: C=O window relative to the gas peak (replica band, shifts, budget)
    repI = S['rep_I']; rwn = S['rep_wn']; mlw = WIN['mlmm']
    rpk = np.array([band_peak(rwn, r, *mlw) for r in repI]); ref_ml = rpk.mean()
    ref_cg = band_peak(WN, S['cgenff_gas_I'], *WIN['cgenff'])
    xm = (rwn >= ref_ml - 58) & (rwn <= ref_ml + 48)
    nrm = lambda I, w, ref: I / I[(w >= ref - 60) & (w <= ref + 60)].max()
    band = np.array([nrm(r, rwn, ref_ml) for r in repI]); lo_, hi_ = band.min(0), band.max(0)
    ia.fill_between(rwn[xm] - ref_ml, lo_[xm], hi_[xm], color=MLg, alpha=0.6, lw=0, zorder=1)
    ia.plot(rwn[xm] - ref_ml, band.mean(0)[xm], color=ML, ls='--', lw=0.9, zorder=3)
    lm = nrm(S['mlmm_liquid_I'], WN, ref_ml); ia.plot(WN[xm] - ref_ml, lm[xm], color=ML, lw=1.1, zorder=4)
    xc = (WN >= ref_cg - 58) & (WN <= ref_cg + 48)
    for key, ls in (('cgenff_gas', '--'), ('cgenff_liquid', '-')):
        y = nrm(S[key + '_I'], WN, ref_cg); ia.plot(WN[xc] - ref_cg, y[xc], color=MM, ls=ls, lw=0.9 if ls == '--' else 1.1, zorder=3)
    pk_ml_liq = band_peak(WN, S['mlmm_liquid_I'], *mlw); pk_cg_liq = band_peak(WN, S['cgenff_liquid_I'], *WIN['cgenff'])
    sh_ml = pk_ml_liq - ref_ml; sh_cg = pk_cg_liq - ref_cg
    ia.set_xlim(-58, 48); ia.set_ylim(0, 2.3); ia.set_yticks([0, 0.5, 1.0])
    ia.set_xlabel(r'wavenumber relative to the gas peak (cm$^{-1}$)'); ia.set_ylabel('IR intensity (C=O window = 1)')
    ia.axvline(0, ymax=0.50, color=INK2, lw=0.4, ls=':', zorder=0)
    ia.axvline(-19.0, ymax=0.50, color=INK, lw=0.7, zorder=0); ia.text(-20.3, 0.04, 'expt. $-$19.0', fontsize=5.8, color=INK, ha='right', va='bottom', rotation=90)
    for x0, col, ha, dx in ((sh_ml, ML, 'right', -1.5), (sh_cg, MM, 'left', 1.5)):
        ia.plot([x0, x0], [1.0, 1.10], color=col, lw=0.6); ia.text(x0 + dx, 1.10, sg(x0), fontsize=6.2, color=col, ha=ha, va='bottom', fontweight='bold')
    bud = [(ML, f'ML/MM  peak {sg(sh_ml)} $\\pm$ {rpk.std(ddof=1) / np.sqrt(len(rpk)):.1f} (gas only; band: 9 runs)'), (ML, f'bond coord. {sg(B["shift_pooled_raw"])} $\\pm$ {B["sampling_se_pooled"]:.2f} (sampling)'),
           (ML, f'  $\\pm$ {B["numerical_sd_all_variants"]:.2f} estimator; T-matched {sg(B["shift_Tmatched"])}'),
           (ML, f'  model: students $\\geq$ {B["epistemic_family_calibrated"]:.2f}; teacher'), (ML, f'  $-$ student {sg(B["teacher_cluster"]["teacher_minus_student"])} $\\pm$ {B["teacher_cluster"]["tms_se"]:.1f} (SI)'),
           (MM, f'CGenFF  peak {sg(sh_cg)} $\\pm$ 1.5; bond coord. {sg(B["tab_ir"]["CGenFF"]["bond coordinate"][0])} $\\pm$ 0.1')]
    for k, (col, t) in enumerate(bud):
        ia.text(-56, 2.21 - 0.150 * k, t, fontsize=5.6, color=col, ha='left', va='top')
    ia.text(-50, 0.52, 'ML/MM', fontsize=6.3, color=ML, ha='left', va='bottom', fontweight='bold'); ia.text(24, 0.80, 'CGenFF', fontsize=6.3, color=MM, ha='left', va='bottom', fontweight='bold')
    ticks_inside(ia); lab(ia, "(a\u2032)", dx=-0.18)
    print(f'  zoom: ref gas peak (mean of 9 replica dipole spectra) {ref_ml:.1f}  (replica SD {rpk.std(ddof=1):.2f}); liquid peak {pk_ml_liq:.1f} -> shift {sh_ml:+.1f}; CGenFF gas {ref_cg:.1f} liquid {pk_cg_liq:.1f} -> {sh_cg:+.1f}')

    # ---- (b) per-molecule link
    cp = coupling_stats(); st = cp
    b = fig.add_subplot(bot[0])
    from matplotlib.colors import LinearSegmentedColormap
    cm_r = LinearSegmentedColormap.from_list('rco', ['#00908F', '#E9E2D0', '#B4581B'])
    sc = b.scatter(cp['h'], cp['dnu'], s=4.5, c=cp['rco_i'], cmap=cm_r, alpha=0.85, lw=0, zorder=2, rasterized=True, vmin=np.percentile(cp['rco_i'], 2), vmax=np.percentile(cp['rco_i'], 98))
    cax = b.inset_axes([0.42, 1.10, 0.56, 0.045]); cb = fig.colorbar(sc, cax=cax, orientation='horizontal'); cb.ax.tick_params(labelsize=5.2, length=2, pad=1)
    cax.set_title(r'instantaneous $r_{\rm CO}$ of the molecule (Å)', fontsize=5.4, pad=2); cb.outline.set_linewidth(0.4)
    b.text(0.97, 0.20, r'$r(\Delta\tilde\nu_i,\,r_{\rm CO})=%.2f$' % np.corrcoef(cp['dnu'], cp['rco_i'])[0, 1] + '\n' + r'$r(\Delta\tilde\nu_i,\,h)=%.2f$' % np.corrcoef(cp['dnu'], cp['h'])[0, 1], transform=b.transAxes, fontsize=5.6, ha='right', va='bottom', color=INK)
    q = np.quantile(cp['h'], np.linspace(0, 1, 6)); xs, ys, es = [], [], []
    for lo, hi in zip(q[:-1], q[1:]):
        m = (cp['h'] >= lo) & (cp['h'] <= hi); xs.append(cp['h'][m].mean()); ys.append(cp['dnu'][m].mean()); es.append(cp['dnu'][m].std(ddof=1) / np.sqrt(m.sum()))
    b.errorbar(xs, ys, es, fmt='o', color=INK, mfc=ML, mec=INK, ms=4.2, capsize=1.8, lw=0.8, zorder=5)
    xx = np.array([cp['h'].min(), cp['h'].max()]); b.plot(xx, np.polyval(cp['slope'], xx), color=INK, lw=0.8, zorder=4)
    hm = -cp['E_mean'] / 2; dh_eq = hm + RT
    b.axvline(hm, color=ML, lw=0.9, ls='-', zorder=1); b.axvline(7.462 - RT, color=INK, lw=0.9, ls='--', zorder=1)
    b.set_xlim(0.5, 11.0); b.set_ylim(-175, 125); b.set_yticks([-150, -100, -50, 0, 50, 100])
    b.text(hm - 0.15, 118, r'$\langle h\rangle$ = ' + f'{hm:.2f}\n' + r'($+RT$: ' + f'{dh_eq:.2f})', fontsize=6, color=ML, ha='right', va='top')
    b.text(7.462 - RT + 0.15, 118, 'expt.\n' + f'{7.462 - RT:.2f}' + ' (7.46)', fontsize=6, color=INK, ha='left', va='top')
    b.set_xlabel(r'CGenFF-form cohesive energy, $h=-E_i/2$ (kcal mol$^{-1}$)'); b.set_ylabel(r'local C=O shift $\Delta\tilde\nu_i$ (cm$^{-1}$)')
    sl = st['slope'][0]; ci = st['slope_ci']
    b.text(0.03, 0.04, f'slope {sg(sl)} cm$^{{-1}}$/(kcal/mol)\n95% CI [{sg(ci[0])}, {sg(ci[1])}]', transform=b.transAxes, fontsize=5.7, ha='left', va='bottom', color=INK)
    lab(b, '(b)', dx=-0.20)
    print(f'  (b) <E_i> {cp["E_mean"]:.2f}+-{cp["E_se"]:.2f}; -<E>/2+RT {dh_eq:.3f}; slope dnu/dh {sl:.2f} CI {ci}; r(h,dnu) {st["r_sample"]:.3f}; r(E,rCO) all {st["r_E_rco"]:.3f} CI {st["r_ci"]}; CGenFF r {st["r_cg"]:.3f} CI {st["r_cg_ci"]}; CGenFF <E> {st["E_cg"]:.2f} -> {-st["E_cg"]/2+st["RT_cg"]:.3f}')

    # ---- (c) shift vs Delta H_vap
    c = fig.add_subplot(bot[1])
    dH = B['dhvap_kcal']; sh_bc = {'ML/MM': (B['shift_pooled_raw'], B['sampling_se_pooled']), 'CGenFF': tuple(B['tab_ir']['CGenFF']['bond coordinate'])}
    for name, col, mk in (('ML/MM', ML, 'o'), ('CGenFF', MM, 's')):
        x, ex = dH[name]; y, ey = sh_bc[name]
        c.errorbar(x, y, ey, ex, fmt=mk, color=col, ms=4.5, capsize=1.8, lw=0.8, zorder=4)
    c.plot(7.462, -19.0, 'D', color=INK, ms=4.2, zorder=5)
    c.set_xlim(7.30, 7.66); c.set_ylim(-30, 12); c.set_xticks([7.3, 7.4, 7.5, 7.6])
    c.text(7.567, -19.8 + 3.0, 'ML/MM', fontsize=6, color=ML, ha='center', va='bottom')
    c.text(7.416, 1.37 + 2.2, 'CGenFF', fontsize=6, color=MM, ha='center', va='bottom')
    c.text(7.462 - 0.006, -19.0 + 3.0, 'expt.', fontsize=6, color=INK, ha='center', va='bottom')
    c.text(7.30 + 0.005, -29.0, r'$\lambda_\epsilon$-scaled ML/MM:' + '\n' + 'shift not simulated', fontsize=5.6, color=ML, ha='left', va='bottom')
    c.set_xlabel(r'$\Delta H_{\rm vap}$ (kcal mol$^{-1}$)'); c.set_ylabel(r'bond-coordinate shift (cm$^{-1}$)')
    lab(c, '(c)', dx=-0.26)

    # ---- (d) ordering: cumulative Kirkwood factor
    d = fig.add_subplot(bot[2]); o = ordering_stats()
    for tag, col in (('mlmm', ML), ('cgenff', MM)):
        rc, cu = o[tag]['rc'], o[tag]['c']; m, e = mse(cu['GK'])
        d.fill_between(rc, m - e, m + e, color=col, alpha=0.3, lw=0); d.plot(rc, m, color=col, lw=1.1, ls='-' if tag == 'mlmm' else (0, (3.5, 1.5)))
    d.axhline(1.0, color=INK2, lw=0.4, ls=':'); d.axhline(0.0, color=INK2, lw=0.4)
    d.set_xlim(0, 15); d.set_ylim(-1.2, 2.3); d.set_yticks([-1, 0, 1, 2]); d.set_xlabel(r'$r$ (Å)'); d.set_ylabel(r'cumulative Kirkwood $G_{\rm K}(r)$')
    d.text(8.5, 2.2, 'CGenFF', fontsize=6.3, color=MM, ha='left', va='top'); d.text(5.9, 1.95, 'ML/MM', fontsize=6.3, color=ML, ha='left', va='top')
    d.plot([10.5, 10.5], [-1.2, -1.05], color=INK2, lw=0.6); d.text(10.7, -1.17, 'taper end', fontsize=5.6, color=INK2, ha='left', va='bottom')
    lab(d, '(d)', dx=-0.22)
    for tag in ('mlmm', 'cgenff'):
        rc = o[tag]['rc']; cu = o[tag]['c']; m, e = mse(cu['GK']); j5 = np.argmin(abs(rc - 5.125)); j11 = np.argmin(abs(rc - 11.125))
        a1, e1 = mse(cu['anti'][:, 23:24] / cu['nnb'][:, 23:24])
        print(f'  (d) {tag}: box G_K {o[tag]["GKbox"][0]:.3f} +- {o[tag]["GKbox"][1]:.3f}; G_K(5.1 A) {m[j5]:.2f}+-{e[j5]:.2f}  G_K(11.1 A) {m[j11]:.2f}+-{e[j11]:.2f}  G_K(15 A) {m[-1]:.2f}+-{e[-1]:.2f}; antiparallel(cos<-0.5) fraction r<6 A {a1[0]:.3f}+-{e1[0]:.3f}')
    finish(fig, 'fig07_ir')


# =====================================================================================================
# SI figure: ordering
# =====================================================================================================
def si_fig():
    o = ordering_stats(); fig, ax = plt.subplots(2, 3, figsize=(7.1, 4.4), gridspec_kw=dict(left=0.075, right=0.985, top=0.94, bottom=0.095, wspace=0.40, hspace=0.50))
    ax = ax.ravel(); nm = {'mlmm': 'ML/MM', 'cgenff': 'CGenFF'}; col = {'mlmm': ML, 'cgenff': MM}
    spec = [('g', r'$g(r)$ (centroids)', (0, 2.0), 1.0), ('g1', r'$g_1(r)=\langle\cos\theta_{ij}\rangle$', (-0.3, 0.45), 0.0), ('g2', r'$g_2(r)=\langle P_2(\cos\theta_{ij})\rangle$', (-0.1, 0.25), 0.0),
            ('anti_frac', r'antiparallel pairs, $\cos\theta<-0.5$ (fraction)', (0.1, 0.45), 0.25), ('GK', r'cumulative $G_{\rm K}(r)$', (-1.2, 2.2), 1.0)]
    for k, (key, yl, yr, base) in enumerate(spec):
        a = ax[k]
        for tag in ('mlmm', 'cgenff'):
            rc = o[tag]['rc']; m, e = mse(o[tag]['c'][key]); a.fill_between(rc, m - e, m + e, color=col[tag], alpha=0.3, lw=0); a.plot(rc, m, color=col[tag], lw=1.0, ls='-' if tag == 'mlmm' else (0, (3.5, 1.5)), label=nm[tag])
        a.axhline(base, color=INK2, lw=0.5, ls=':'); a.set_xlim(3.6 if key in ('g1', 'g2', 'anti_frac') else (2.5 if key == 'g' else 0), 15); a.set_ylim(*yr); a.set_xlabel(r'$r$ (Å)'); a.set_ylabel(yl, fontsize=6.8); ticks_inside(a)
        lab(a, f'({"abcdef"[k]})', dx=-0.03)
    ax[0].legend(frameon=False, loc='upper right', handlelength=1.4)
    # table-like panel (f): first-shell numbers
    a = ax[5]; a.axis('off'); lab(a, '(f)', dx=-0.03)
    lines = ['pair fractions: antiparallel (cos<$-$0.5),', 'parallel (cos>0.5); random 0.25 each']
    for tag in ('mlmm', 'cgenff'):
        cu = o[tag]['c']; rc = o[tag]['rc']; out = []
        for r1 in (6.0, 7.4):
            j = np.argmin(abs(rc + 0.125 - r1)); n_, ne = mse(cu['nnb'][:, j:j + 1]); a_, ae = mse(cu['anti'][:, j:j + 1] / cu['nnb'][:, j:j + 1]); p_, pe = mse(cu['par'][:, j:j + 1] / cu['nnb'][:, j:j + 1])
            out.append(f'r<{r1:.1f} Å: n {n_[0]:.1f}, anti {a_[0]:.3f}, par {p_[0]:.3f}')
        lines += [nm[tag] + ':'] + ['  ' + s_ for s_ in out]
    lines += ['block SE (5 blocks) <= 0.001 (lower bound)', 'box G_K, these frames:', f'  ML/MM {o["mlmm"]["GKbox"][0]:.2f}$\\pm${o["mlmm"]["GKbox"][1]:.2f}, CGenFF {o["cgenff"]["GKbox"][0]:.2f}$\\pm${o["cgenff"]["GKbox"][1]:.2f}', '  (SI S12, CGenFF-q: 0.31, 1.88)']
    a.text(0.0, 0.97, '\n'.join(lines), transform=a.transAxes, fontsize=5.6, va='top', ha='left', color=INK, linespacing=1.35)
    finish(fig, 'figS15_ir_ordering')


def si_budget():
    """SI Fig. S16: (a) shift estimators (formerly Fig. 7b), (b) gas-replica C=O bond-coordinate peak against T_vib, (c) uncertainty budget of the 300 K ML/MM shift."""
    fig = plt.figure(figsize=(7.1, 2.9))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.0, 1.0], left=0.075, right=0.985, top=0.90, bottom=0.24, wspace=0.62)
    a = fig.add_subplot(gs[0]); rows = [r for r in csv.DictReader(l for l in open(args.shifts) if not l.startswith('#'))]
    est = ['peak', 'centroid', 'bond coordinate', 'learned dipole (peak)']
    for m, c, dx, mk in (('ML/MM', ML, -0.17, 'o'), ('CGenFF', MM, 0.17, 's')):
        for k, e in enumerate(est):
            r = [r for r in rows if r['model'] == m and r['estimator'] == e][0]; y = float(r['shift_cm1']); er = float(r['err_cm1'])
            a.errorbar(k + dx, y, er, fmt=mk, color=c, ms=4, capsize=2, lw=0.8)
            a.text(k + dx, y + (-er - 1.2 if m == 'ML/MM' else er + 1.2), fmt(y) if True else '', fontsize=5.8, color=c, ha='center', va='top' if m == 'ML/MM' else 'bottom')
    a.axhline(-19.0, color=INK, lw=0.8); a.axhline(0, color=GRID, lw=0.5, zorder=0); a.set_xlim(-0.5, 3.5); a.set_ylim(-36, 12)
    a.set_xticks(range(4)); a.set_xticklabels(['peak', 'cen-\ntroid', 'bond\ncoord.', 'learned\ndipole$^\\dagger$'], fontsize=6)
    a.set_ylabel(r'gas$\to$liquid shift (cm$^{-1}$)'); lab(a, '(a)', dx=-0.16); ticks_inside(a)
    a.legend([Line2D([], [], marker='o', ls='', color=ML, ms=4), Line2D([], [], marker='s', ls='', color=MM, ms=4), Line2D([], [], color=INK, lw=0.8)], ['ML/MM', 'CGenFF', 'expt. $-$19.0'], loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, handletextpad=0.2, columnspacing=0.8, fontsize=5.8)
    b = fig.add_subplot(gs[1]); g = B['gas_peaks_bond_coordinate']
    T = np.array([g[k]['T_vib'] for k in g if 'peak' in g[k]]); P = np.array([g[k]['peak'] for k in g if 'peak' in g[k]]); names = [k for k in g if 'peak' in g[k]]
    f64 = np.array([n == 'f64_s21' for n in names]); dup = np.array([n == 's7' for n in names])
    ok = ~f64 & ~dup
    b.plot(T[ok], P[ok], 'o', color=ML, ms=3.6, label='9 f32 runs'); b.plot(T[f64], P[f64], 's', mfc='none', mec=ML, ms=4, label='f64 run')
    xx = np.array([T[ok].min() - 3, T[ok].max() + 3]); b.plot(xx, B['gas_peak_at_Tliq'] + B['gas_T_slope'] * (xx - B['T_liq'] if 'T_liq' in B else xx - 302.45), color=INK, lw=0.7)
    b.set_xlabel(r'gas $T_{\rm vib}$ (K)'); b.set_ylabel(r'C=O bond-coordinate peak (cm$^{-1}$)'); lab(b, '(b)', dx=-0.22); ticks_inside(b)
    b.text(0.04, 0.04, f'slope {sg(B["gas_T_slope"], 3)} $\\pm$ {B["gas_T_slope_se"]:.3f} cm$^{{-1}}$/K', transform=b.transAxes, fontsize=5.8, color=INK)
    b.legend(frameon=False, loc='upper right', handletextpad=0.3, borderaxespad=0.1, fontsize=6)
    c = fig.add_subplot(gs[2])
    items = [('gas sampling', 0.26), ('liquid sampling', 0.22), ('estimator', B['numerical_sd_all_variants']), ('students ($\\geq$)', B['epistemic_family_calibrated']), ('gas $T$ offset', abs(B['shift_pooled_raw'] - B['shift_Tmatched'])), ('teacher $-$ student', B['teacher_cluster']['teacher_minus_student'])]
    ys = np.arange(len(items))[::-1]
    for y, (nme, v) in zip(ys, items):
        c.barh(y, v, color=ML if v < 5 else ROLE['hybrid'], height=0.6); c.text(v + 0.3, y, f'{v:.2f}', fontsize=6, va='center')
    c.set_yticks(ys); c.set_yticklabels([n for n, _ in items], fontsize=6); c.set_xlim(0, 20); c.set_xlabel(r'contribution (cm$^{-1}$)'); lab(c, '(c)', dx=-0.52)
    finish(fig, 'figS16_ir_budget')


if __name__ == '__main__':
    if 'budget' in args.ir_only: print('== Fig. S16 (IR budget)'); si_budget()
    if 'main' in args.ir_only: print('== Fig. 5 (IR hero)'); main_fig()
    if 'si' in args.ir_only: print('== Fig. S15 (ordering)'); si_fig()
