"""Final Fig. 2 (PBC validation), Fig. 4 (acetone charges), Fig. 5 (IR).
Outputs (out/): fig01_pbc_validation.pdf (Fig. 2), fig09_dcmnet.pdf (Fig. 4), fig07_ir.pdf (Fig. 5).
Style: mmml 'nature' preset, Okabe-Ito semantic colours (ML/MM blue, CGenFF vermillion, reference black, hybrid/DCMnet green).
Run:  python scripts/make_figs_pbc_charges_ir.py [--only fig2,fig4,fig5]   (data: data/figdata/pbc_charges_ir, data/analysis/...)
Prints every annotated number."""
import sys, os
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'scripts'))
DATA = str(REPO / 'data') + '/'; OUTD = str(REPO / 'out') + '/'
os.makedirs(OUTD, exist_ok=True)
import sys, csv, os, argparse
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms
import matplotlib.ticker
from matplotlib.patches import Circle, Rectangle, Wedge
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from figstyle import apply_plot_style, find_overlapping_text, ROLE, apply_palette

ap = argparse.ArgumentParser()
ap.add_argument('--only', default='fig2,fig4,fig5', help='comma list of fig2,fig4,fig5 (fig2 also writes the NVE-drift panel: owned by another agent)')
args = ap.parse_args()
ROOT = str(REPO / 'scripts') + '/'
FD = DATA + 'figdata/pbc_charges_ir/'
OUT = OUTD
ESP = DATA + 'analysis/esp_polarization/data/'
DCMR = DATA + 'analysis/dcmnet_rescore/data/'
RENDER = DATA + 'renders/aco_dcmnet_sites.png'

apply_plot_style("nature")
apply_palette()
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 6.5, 'axes.titlesize': 8, 'lines.linewidth': 1.0, 'axes.unicode_minus': True,
                     'pdf.fonttype': 42})
ML, MM, REF, HY = ROLE['mlmm'], ROLE['cgenff'], ROLE['ref'], ROLE['hybrid']   # method colours only
GR = '0.65'


def load(f):
    return list(csv.DictReader(l for l in open(FD + f) if not l.startswith('#')))


def col(rows, k, sel=None):
    return np.array([float(r[k]) if r[k] != '' else np.nan for r in rows if (sel is None or sel(r))])


def lab(ax, s, dx=0.0):
    ax.set_title(s, loc='left', fontsize=8, fontweight='bold', x=dx, pad=3)


def legend_below(ax, handles=None, labels=None, ncol=2, dy=-0.20, **kw):
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    return ax.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, dy), ncol=ncol, frameon=False,
                     handletextpad=0.5, columnspacing=1.2, borderaxespad=0, **kw)


def finish(fig, name, notes):
    fig.savefig(OUT + name + '.pdf')
    ov = find_overlapping_text(fig)
    print(f'[{name}] overlapping text pairs: {ov}')
    plt.close(fig)


# =====================================================================================================
# FIG. 2  PBC validation
# =====================================================================================================
def fig2():
    fig = plt.figure(figsize=(7.0, 6.2))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[2.6, 1.0, 1.6], height_ratios=[1.25, 1.0], left=0.085, right=0.985, top=0.96, bottom=0.12, wspace=0.50, hspace=0.40)
    # ---------------- (a) schematic, to scale
    a = fig.add_subplot(gs[0, 0])
    L = 32.0
    R_ML, R_SW, R_DCM, R_ACO = 4.5, 6.0, 11.0, 10.5
    a.set_aspect('equal'); a.set_xlim(-14, 37); a.set_ylim(-4, 37.5)
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            c0 = (ix == 0 and iy == 0)
            a.add_patch(Rectangle((ix * L, iy * L), L, L, fill=False, ec='k' if c0 else '0.75', lw=0.9 if c0 else 0.5, zorder=1))
    i = np.array([3.0, 16.0])
    a.add_patch(Wedge(i, R_SW, 0, 360, width=R_SW - R_ML, fc='0.88', ec='none', zorder=0))
    for r, c, ls, lw in ((R_ML, ML, '--', 0.8), (R_SW, '0.35', '--', 0.8), (R_DCM, MM, '-', 0.8), (R_ACO, MM, ':', 0.9)):
        a.add_patch(Circle(i, r, fill=False, ec=c, lw=lw, ls=ls, zorder=1))
    # ring labels, placed on the rings at distinct angles
    for r, c, txt, ang, ha in ((R_ML, ML, '4.5', 218, 'center'), (R_SW, '0.25', '6.0', 125, 'center'),
                               (R_DCM, MM, '11 (DCM)', 52, 'left'), (R_ACO, MM, '10.5 (acetone)', -62, 'left')):
        p = i + r * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        if ha == 'center':
            a.text(p[0], p[1], txt, fontsize=6, color=c, ha='center', va='center', zorder=6, bbox=dict(fc='w', ec='none', pad=0.3))
        else:
            a.text(p[0], p[1], txt, fontsize=6, color=c, ha=ha, va='bottom' if ang > 0 else 'top', zorder=6)

    rng = np.random.default_rng(5)

    def glyph(p, image=False):
        ph = rng.uniform(0, 2 * np.pi)
        fc = 'none' if image else 'k'
        ec = '0.55' if image else 'k'
        for k in range(3):
            ang = ph + 2 * np.pi * k / 3
            q = p + 2.2 * np.array([np.cos(ang), np.sin(ang)])
            a.plot([p[0], q[0]], [p[1], q[1]], '-', color=ec, lw=0.5, zorder=4)
            a.plot(*q, 'o', ms=2.4, mfc=fc, mec=ec, mew=0.4, zorder=4)
        a.plot(*p, 'o', ms=4.0, mfc=fc, mec=ec, mew=0.6, zorder=5)

    def min_image(pj):
        d = pj - i
        d = d - L * np.round(d / L)          # whole-molecule shift by lattice vector, from COM
        return i + d, np.linalg.norm(d)

    def pair(pj, tag):
        pimg, d = min_image(pj)
        isimg = np.linalg.norm(pimg - pj) > 1e-9
        glyph(pj)
        if isimg:
            glyph(pimg, image=True)
        use_ml = d < R_SW
        use_mm = (d >= R_ML) and (d < R_ACO)
        dirn = (pimg - i) / d; nrm = np.array([-dirn[1], dirn[0]])
        if use_ml and use_mm:     # switching region: both calculators contribute
            a.plot(*zip(i + 0.2 * nrm, pimg + 0.2 * nrm), '-', color=ML, lw=1.1, zorder=3)
            a.plot(*zip(i - 0.2 * nrm, pimg - 0.2 * nrm), '-', color=MM, lw=1.1, zorder=3)
        elif use_ml:
            a.plot(*zip(i, pimg), '-', color=ML, lw=1.1, zorder=3)
        elif use_mm:
            a.plot(*zip(i, pimg), '-', color=MM, lw=1.1, zorder=3)
        kind = ('ML' if d < R_ML else 'ML+CGenFF (switch)' if d < R_SW else 'CGenFF' if d < R_ACO else 'none')
        print(f'  schematic pair {tag}: minimum-image d = {d:.2f} A  image={isimg}  -> {kind}')
        return d, kind

    glyph(i)
    a.plot(*i, 'o', ms=7, mfc='none', mec='k', mew=0.6, zorder=5)
    # in-cell partners, placed by distance from the focal molecule
    def at(d, ang):
        return i + d * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
    expect = {}
    for tag, pj, k in (('P1', at(3.9, 35), 'ML'), ('P2', at(5.3, -40), 'ML+CGenFF (switch)'), ('P3', at(8.0, 95), 'CGenFF'),
                       ('P4', at(10.0, -105), 'CGenFF'), ('P5', at(14.5, 20), 'none'),
                       ('F1 (across face, straddles x=L)', np.array([31.2, 17.5]), 'ML'),
                       ('F2 (across face)', np.array([27.5, 10.0]), 'CGenFF')):
        d, kind = pair(pj, tag)
        assert kind == k, (tag, d, kind)
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    a.annotate('', xy=(0, 34.0), xytext=(L, 34.0), arrowprops=dict(arrowstyle='<->', lw=0.5, color='0.3'))
    a.text(L / 2, 34.7, r'central cell, $L$ = 32 Å', fontsize=6, ha='center', va='bottom', color='0.2')
    lab(a, '(a)')
    h = [Line2D([], [], color=ML, lw=1.1), Line2D([], [], color=MM, lw=1.1),
         plt.Rectangle((0, 0), 1, 1, fc='0.88', ec='none'),
         Line2D([], [], marker='o', ls='', mfc='none', mec='0.55', ms=4),
         Line2D([], [], marker='o', ls='', mfc='k', mec='k', ms=3)]
    legend_below(a, h, ['ML pair', 'CGenFF-only pair', 'ML/MM switch 4.5-6.0 Å', 'periodic image (whole molecule)', 'molecule in cell'], ncol=2, dy=0.02)
    for pt in a.legend_.get_texts():
        pt.set_fontsize(6)

    # ---------------- (b) image invariance strip plot
    b = fig.add_subplot(gs[0, 1])
    I = load('pbc_b_image_invariance.csv')
    rng2 = np.random.default_rng(0)
    for k, (liq, name) in enumerate((('DCM', 'DCM'), ('acetone', 'acetone'))):
        v = col(I, 'absdE_per_mol_kcal', sel=lambda r: r['liquid'] == liq)
        y = k + rng2.uniform(-0.15, 0.15, len(v))
        b.plot(v, y, 'o', ms=3.2, mfc=ML, mec='none', alpha=0.85)
        im = int(np.argmax(v))
        b.plot(v[im], y[im], 'o', ms=5.5, mfc='none', mec='k', mew=0.6)
        b.text(0.97, k + 0.33, rf'max ${v[im] / 10 ** np.floor(np.log10(v[im])):.1f}\times10^{{{int(np.floor(np.log10(v[im])))}}}$', fontsize=6.5, ha='right', va='bottom', transform=matplotlib.transforms.blended_transform_factory(b.transAxes, b.transData))   # x in axes fraction: stays inside the panel
        print(f'  image invariance {liq}: n={len(v)} max={v.max():.3e} min={v.min():.3e}')
    b.set_xscale('log'); b.set_xlim(5e-8, 4e-5); b.set_ylim(-0.5, 1.75)
    b.set_xticks([1e-7, 1e-6, 1e-5]); b.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); b.tick_params(axis='x', labelsize=5.6, pad=1.5)
    b.set_yticks([0, 1]); b.set_yticklabels(['DCM', 'acetone'])
    b.set_xlabel(r'$|\Delta E|/N$ (kcal mol$^{-1}$)')
    lab(b, '(b)')

    # ---------------- (c) NVE drift
    c = fig.add_subplot(gs[0, 2])
    N = load('pbc_c_nve_drift.csv')
    rng3 = np.random.default_rng(1)
    txt = []; ylo, yhi = 0, 0
    for liq, ls, name, nm in (('DCM', '-', 'DCM', 308), ('acetone', '--', 'acetone', 266)):
        t = col(N, 't_ns', sel=lambda r: r['liquid'] == liq); y = col(N, 'dE_per_mol_kcal', sel=lambda r: r['liquid'] == liq)
        m = t >= 0.05
        tt, yy = t[m], y[m]
        p = np.polyfit(tt, yy, 1)
        # moving-block bootstrap of (t,y) pairs (block = 60 samples ~ 40 ps) for the slope SE (OLS SE would ignore autocorrelation)
        nb = 60; starts = np.arange(0, len(tt) - nb); sl = []
        for _ in range(1000):
            idx = np.concatenate([np.arange(s, s + nb) for s in rng3.choice(starts, int(np.ceil(len(tt) / nb)))])[:len(tt)]
            sl.append(np.polyfit(tt[idx], yy[idx], 1)[0])
        se = np.std(sl, ddof=1)
        nbin = 40; nn = len(tt) // nbin
        tb = tt[:nn * nbin].reshape(nn, nbin).mean(1); yb = ((yy - p[1]) * 1e3)[:nn * nbin].reshape(nn, nbin).mean(1)
        ylo = min(ylo, yb.min()); yhi = max(yhi, yb.max())
        c.plot(tb, yb, ls=ls, color=ML, lw=0.8)
        c.plot(tt, (np.polyval(p, tt) - p[1]) * 1e3, ls=ls, color='k', lw=0.9, zorder=5)
        e, ex = f'{p[0]:.2e}'.split('e'); ex = int(ex)
        es, esx = f'{se:.1e}'.split('e'); esx = int(esx)
        txt.append((ls, name, p[0], se, p[1], y[~m].max()))
        print(f'  NVE {liq}: slope={p[0]:.3e} +- {se:.1e} kcal/mol/ns/molecule (block bootstrap; OLS SE {np.sqrt(((yy-np.polyval(p,tt))**2).sum()/(len(tt)-2)/((tt-tt.mean())**2).sum()):.1e}); '
              f'intercept(initial offset)={p[1]:.4f}; residual sd={np.std(yy-np.polyval(p,tt)):.2e}; n_mol={nm}')
    span = yhi - ylo
    c.set_xlim(0, 1.0); c.set_ylim(ylo - 0.1 * span, yhi + 1.0 * span)
    c.set_xlabel('t (ns)')
    c.set_ylabel(r'$[E(t)-E_{\rm fit}(0)]/N$ ($10^{-3}$ kcal mol$^{-1}$)')
    ytxt = yhi + 0.95 * span
    c.text(0.03, ytxt, r'slope, kcal mol$^{-1}$ ns$^{-1}$ per molecule', fontsize=5.6, va='center', color='0.2')
    ytxt -= 0.2 * span
    for ls, name, s_, se, b0, _ in txt:
        c.plot([0.03, 0.12], [ytxt, ytxt], ls=ls, color=ML, lw=1.0)
        c.text(0.14, ytxt, rf'{name}: ${s_ * 1e4:+.1f}\pm{se * 1e4:.1f}\times10^{{-4}}$', fontsize=6.3, va='center')
        ytxt -= 0.2 * span
    lab(c, '(c)')

    # ---------------- (d) dimer scan
    d = fig.add_subplot(gs[1, :])
    D = load('pbc_d_dimer_scan_ref_ml.csv'); H = load('pbc_d_dimer_scan_cgenff_hybrid.csv')
    d.axvspan(4.5, 6.0, color='0.90', lw=0, zorder=0)
    d.axhline(0, color='0.8', lw=0.5, zorder=0)
    for mol, ls in (('DCM', '-'), ('acetone', '--')):
        sel = lambda x, mol=mol: x['molecule'] == mol
        r = col(D, 'R_centroid_A', sel); o = np.argsort(r)
        d.plot(r[o], col(D, 'E_ref_PET_OMol_L_min_over_angle', sel)[o], color=REF, ls=ls, lw=1.2, zorder=5)
        d.plot(r[o], col(D, 'E_ML_student_min_over_angle', sel)[o], color=ML, ls=ls, lw=1.0, zorder=4)
        rh = col(H, 'R_centroid_A', sel); oh = np.argsort(rh)
        d.plot(rh[oh], col(H, 'E_CGenFF_min_over_angle', sel)[oh], color=MM, ls=ls, lw=1.0, zorder=2)
        eh = col(H, 'E_hybrid_min_over_angle', sel)[oh]
        d.plot(rh[oh], eh, color=HY, ls=ls, lw=1.0, zorder=3)
        er = col(D, 'E_ref_PET_OMol_L_min_over_angle', sel); em = col(D, 'E_ML_student_min_over_angle', sel); ec = col(H, 'E_CGenFF_min_over_angle', sel)
        print(f'  dimer {mol}: ref min {er.min():.2f} at {r[np.argmin(er)]:.1f} A; ML min {em.min():.2f} at {r[np.argmin(em)]:.1f} A; CGenFF min {ec.min():.2f} at {rh[np.argmin(ec)]:.1f} A; hybrid min {eh.min():.2f} at {rh[oh][np.argmin(eh)]:.1f} A')
    d.set_xlim(3.0, 8.0); d.set_ylim(-5, 3)
    d.set_xlabel(r'centroid distance $R_{AB}$ (Å)'); d.set_ylabel(r'$E_{\rm int}$ (kcal mol$^{-1}$)')
    d.text(5.25, -4.85, 'switch', fontsize=6, ha='center', va='bottom', color='0.35')
    h = [Line2D([], [], color=REF, lw=1.2), Line2D([], [], color=ML, lw=1.0), Line2D([], [], color=MM, lw=1.0), Line2D([], [], color=HY, lw=1.0),
         Line2D([], [], color='0.3', ls='-'), Line2D([], [], color='0.3', ls='--')]
    legend_below(d, h, ['reference (PET-OMol-L)', 'ML', 'CGenFF', 'hybrid ML/MM', 'DCM', 'acetone'], ncol=6, dy=-0.2)
    lab(d, '(d)')
    finish(fig, 'fig01_pbc_validation', None)


# =====================================================================================================
# FIG. 5  IR
# =====================================================================================================
def fig5():
    """Fig. 5 (IR hero) is drawn by make_fig07_ir.py from figdata/ir_redesign (analysis/ir_figure_2026-11-18); the former two-panel figure is superseded,
    its estimator panel is SI Fig. S16a (make_fig07_ir.py --ir-only budget)."""
    sys.path.insert(0, ROOT)
    import make_fig07_ir
    make_fig07_ir.main_fig()


if __name__ == '__main__':
    only = args.only.split(',')
    if 'fig2' in only: print('== Fig. 2'); fig2()
    if 'fig4' in only: print('== Fig. 4'); hr, hf = fig4(); print('render used:', hr, ' finetuned file used:', hf)
    if 'fig5' in only: print('== Fig. 5'); fig5()
