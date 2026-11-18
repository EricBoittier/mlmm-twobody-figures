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
Q_FIX, C_REL, Q_FT3, C_FT4 = ROLE['q_fixed'], ROLE['q_released'], ROLE['q_ft3'], ROLE['q_ft4']   # charge models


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


def ticks_inside(ax):
    """Drop major ticks that fall outside the view. Those labels otherwise spill into the next panel."""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    ax.set_xticks([t for t in ax.get_xticks() if x0 <= t <= x1])
    ys = [t for t in ax.get_yticks() if y0 <= t <= y1]
    if ys:
        ax.set_yticks(ys)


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
        b.text(min(v[im] * 1.5, 3.8e-5), k + 0.33, rf'max' + '\n' + rf'${v[im] / 10 ** np.floor(np.log10(v[im])):.1f}\times10^{{{int(np.floor(np.log10(v[im])))}}}$', fontsize=6.5, ha='right', va='bottom', linespacing=1.0)
        print(f'  image invariance {liq}: n={len(v)} max={v.max():.3e} min={v.min():.3e}')
    b.set_xscale('log'); b.set_xlim(5e-8, 4e-5); b.set_ylim(-0.5, 1.75)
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
# FIG. 4  acetone charges
# =====================================================================================================
def fig4():
    fig = plt.figure(figsize=(7.0, 6.3))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.3, 1.55], left=0.02, right=0.985, top=0.96, bottom=0.60, wspace=0.32)
    # ---------------- (a)
    a = fig.add_subplot(gs[0])
    have_render = os.path.exists(RENDER)
    if have_render:
        import matplotlib.image as mpimg
        a.imshow(mpimg.imread(RENDER)); a.axis('off')
        print('  fig4a: POV-Ray render used')
    else:
        d = np.load(ESP + 'desp_aco_min.npz')
        Z = d['Z'][:10]; R = d['R'][:10]; q = d['q_dcm3_A'].reshape(10, 3) if False else d['q_dcm3_A']; pos = d['pos_dcm3_A']
        keep = np.abs(q) > 1e-6
        c0 = R.mean(0); u, s, vt = np.linalg.svd(R - c0)
        proj = lambda X: (X - c0) @ vt[:2].T
        P = proj(R); S = proj(pos)
        # bonds
        for ii in range(10):
            for jj in range(ii + 1, 10):
                dd = np.linalg.norm(R[ii] - R[jj])
                if dd < (1.25 if (Z[ii] == 1 or Z[jj] == 1) else 1.6):
                    a.plot(*zip(P[ii], P[jj]), '-', color='0.6', lw=1.2, zorder=1)
        for z_, ms, fc in ((6, 5, '0.35'), (8, 6, '0.35'), (1, 3, '0.85')):
            m = Z == z_
            a.plot(P[m, 0], P[m, 1], 'o', ms=ms, mfc=fc, mec='0.4', mew=0.5, zorder=2)
        sz = 14 + 140 * np.abs(q[keep]) / np.abs(q).max()
        pos_m = q[keep] > 0
        a.scatter(S[keep][pos_m, 0], S[keep][pos_m, 1], s=sz[pos_m], c='k', zorder=4, lw=0)
        a.scatter(S[keep][~pos_m, 0], S[keep][~pos_m, 1], s=sz[~pos_m], facecolors='none', edgecolors='k', linewidths=0.6, zorder=4)
        a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
        for s_ in a.spines.values():
            s_.set_visible(False)
        h = [Line2D([], [], marker='o', ls='', mfc='k', mec='k', ms=4), Line2D([], [], marker='o', ls='', mfc='none', mec='k', ms=4)]
        legend_below(a, h, [r'site $q>0$', r'site $q<0$'], ncol=2, dy=0.0)
        print(f'  fig4a: matplotlib fallback (no render yet); n sites {keep.sum()}, |q| max {np.abs(q).max():.2f} e')
    lab(a, '(a)')

    # ---------------- (b) histograms of per-conformer ESP RMSE
    b = fig.add_subplot(gs[1])
    base = np.genfromtxt(DCMR + 'esp_rmse_per_conformer.csv', delimiter=',', names=True)
    ft = np.genfromtxt(DCMR + 'esp_rmse_finetuned.csv', delimiter=',', names=True)
    assert np.array_equal(ft['conformer'], base['conformer'])
    models = [('CGenFF fixed charges', base['rmse_fixed'], Q_FIX, '-'), ('DCMnet released, n=3', base['rmse_dcmnet3'], C_REL, '--'),
              ('DCMnet fine-tuned, n=3', ft['rmse_dcmnet3'], Q_FT3, '-'), ('DCMnet fine-tuned, n=4', ft['rmse_dcmnet4'], C_FT4, '-')]
    edges = np.linspace(0.5, max(m[1].max() for m in models) * 1.02, 46)
    handles, labels = [], []
    for name, v, c, ls_ in models:
        b.hist(v, bins=edges, histtype='stepfilled', color=c, alpha=0.18, lw=0)
        b.hist(v, bins=edges, histtype='step', color=c, lw=1.0, ls=ls_)
        b.axvline(v.mean(), color=c, lw=0.8, ls=':')
        handles.append(Line2D([], [], color=c, lw=1.2, ls=ls_))
        short = name.replace('CGenFF fixed charges', 'CGenFF fixed').replace('DCMnet ', '')
        labels.append(rf'{short}: ${v.mean():.2f}\pm{v.std(ddof=1)/np.sqrt(len(v)):.2f}$')
        print(f'  {name}: {v.mean():.3f} +- {v.std(ddof=1)/np.sqrt(len(v)):.3f}; better than fixed on {100*np.mean(v<models[0][1]):.0f}%')
    b.set_xlabel(r'ESP RMSE (kcal mol$^{-1}$ e$^{-1}$)'); b.set_ylabel('conformers (n = 120)')
    b.set_xlim(0.5, edges[-1]); b.set_ylim(0, 78)
    # coloured direct labels in the empty upper right; a legend covered the peak or the panel below
    for i, lab_ in enumerate(labels):
        b.text(0.98, 0.96 - i * 0.072, lab_, transform=b.transAxes, ha='right', va='top',
               fontsize=6, color=ROLE['q_released_text'] if models[i][2] == C_REL else models[i][2])
    lab(b, '(b)')

    # ---------------- (c) dESP maps in the dimer plane
    sub = GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[2], height_ratios=[1, 0.07], hspace=0.12, wspace=0.05)
    d = np.load(ESP + 'desp_aco_min.npz')
    shp = tuple(d['plane_shape']); mask = d['plane_mask']; Zs, Rs = d['Z'], d['R']
    ax_, ay_, c0 = d['plane_axes'][0], d['plane_axes'][1], d['plane_origin']
    h = (shp[0] - 1) * 0.1 / 2
    # sanity: index (i,j) <-> position c0 + ((i-n/2)*ax + (j-n/2)*ay)*0.1
    gp = d['plane_ang']; Pp = np.stack([(gp - c0) @ ax_, (gp - c0) @ ay_], 1)
    ii = np.flatnonzero(mask)[:200]
    ij = np.stack([ii // shp[1], ii % shp[1]], 1)
    pred = (ij - (shp[0] - 1) / 2) * 0.1
    assert np.abs(pred - Pp[:200]).max() < 0.06, np.abs(pred - Pp[:200]).max()
    lim = float(np.ceil(np.abs(d['dESP_qm_plane']).max() * 10) / 10)
    cm = plt.get_cmap('teal_caramel').copy(); cm.set_bad('0.88')
    ims = None
    summ = [r for r in csv.DictReader(open(ESP + 'desp_summary.csv')) if r['dimer'] == 'aco_min']
    rms_plane = float([r for r in summ if r['grid'] == 'plane'][0]['rms_qm']); rms_surf = float([r for r in summ if r['grid'] == 'surf'][0]['rms_qm'])
    rms_cg_plane = float([r for r in summ if r['grid'] == 'plane'][0]['rms_cgenff'])
    eint = float(summ[0]['E_int_uncp_kcal'])
    for k, (key, title) in enumerate((('dESP_qm_plane', 'QM (PBE0/def2-TZVP)'), ('dESP_cgenff_plane', 'fixed CGenFF charges'))):
        ax = fig.add_subplot(sub[0, k])
        full = np.full(mask.shape, np.nan); full[mask] = d[key]
        ims = ax.imshow(full.reshape(shp).T, origin='lower', extent=[-h, h, -h, h], cmap=cm, vmin=-lim, vmax=lim, interpolation='nearest')
        Pa = np.stack([(Rs - c0) @ ax_, (Rs - c0) @ ay_], 1)
        for z_, ms, fc in ((6, 3.2, '0.25'), (8, 3.8, '0.25'), (1, 1.8, '0.8')):
            m = Zs == z_
            ax.plot(Pa[m, 0], Pa[m, 1], 'o', ms=ms, mfc=fc, mec='k', mew=0.3, zorder=3)
        ax.set_xlim(-5.2, 5.2); ax.set_ylim(-5.2, 5.2); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=6.5, pad=2)
        rms = rms_plane if k == 0 else rms_cg_plane
        ax.text(0.5, 0.03, (rf'RMS {rms:.2f}' if k == 0 else 'RMS 0\n(by construction)'), transform=ax.transAxes, fontsize=6.3, ha='center', va='bottom')
        if k == 0:
            ax.text(-0.02, 1.16, '(c)', transform=ax.transAxes, fontsize=8, fontweight='bold', ha='left', va='bottom')
            ax.plot([-4.8, -2.8], [-4.4, -4.4], '-', color='k', lw=0.8); ax.text(-3.8, -4.25, '2 Å', fontsize=5.5, ha='center', va='bottom')
    cax = fig.add_subplot(sub[1, :])
    cb = fig.colorbar(ims, cax=cax, orientation='horizontal')
    cb.set_label(r'$\Delta$ESP = ESP(AB) $-$ ESP(A) $-$ ESP(B)  (kcal mol$^{-1}$ e$^{-1}$)', fontsize=6.5, labelpad=1)
    cb.ax.tick_params(labelsize=6)
    print(f'  dESP aco_min: plane RMS QM {rms_plane:.3f} (fixed {rms_cg_plane:.1e}), surface RMS QM {rms_surf:.3f}; colour limit +-{lim}; max|QM| plane {np.abs(d["dESP_qm_plane"]).max():.3f}; E_int(uncp) {eint:.2f} kcal/mol')

    # ---------------- row 2: point-wise analysis (distance dependence, 1/r)
    P = np.load(DCMR + 'esp_points_distance.npz', allow_pickle=False)
    VQ = P['V_qm']
    keys = [('V_fixed', 'CGenFF fixed', Q_FIX, '-'), ('V_released3', 'released n=3', C_REL, '--'), ('V_ft3', 'fine-tuned n=3', Q_FT3, '-'), ('V_ft4', 'fine-tuned n=4', C_FT4, '-')]
    gs2 = GridSpec(1, 3, figure=fig, left=0.09, right=0.97, top=0.46, bottom=0.09, wspace=0.48)
    # (d) histogram of signed point errors
    d_ = fig.add_subplot(gs2[0]); ed = np.linspace(-14, 14, 113)
    for k, nm, c, ls_ in keys:
        e = P[k] - VQ
        d_.hist(e, bins=ed, histtype='step', color=c, lw=1.0, ls=ls_, density=True)
        print(f'  point error {nm}: mean {e.mean():+.2f}, SD {e.std():.2f}, 5-95% [{np.percentile(e,5):.1f},{np.percentile(e,95):.1f}], frac |e|<1: {100*np.mean(abs(e)<1):.0f}%')
    d_.set_yscale('log'); d_.set_ylim(3e-4, 2); d_.set_yticks([1e-3, 1e-2, 1e-1, 1]); d_.set_xlim(-14, 14)
    d_.set_xlabel(r'ESP error, model $-$ QM (kcal mol$^{-1}$ e$^{-1}$)'); d_.set_ylabel('density of grid points')
    d_.text(0.97, 0.97, f'{len(VQ):,} points', transform=d_.transAxes, ha='right', va='top', fontsize=6, color='0.35')
    lab(d_, '(d)', dx=-0.12)
    # (e) RMS error vs distance to nearest atom
    e_ = fig.add_subplot(gs2[1]); eb = np.array([0.7, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 4.0]); ctr = 0.5 * (eb[1:] + eb[:-1])
    ix = np.digitize(P['d_atom'], eb) - 1
    def binrms(x):
        return np.array([np.sqrt(np.mean(x[ix == q] ** 2)) if (ix == q).sum() > 200 else np.nan for q in range(len(ctr))])
    from esp_boot import binned_rms_boot
    cnt = np.array([(ix == q).sum() for q in range(len(ctr))]); okb = cnt > 200
    e_.plot(ctr, binrms(VQ), color='k', lw=1.2, ls=(0, (3, 1.5)), label='QM ESP (rms)')
    for k, nm, c, ls_ in keys:
        est, lo, hi, _ = binned_rms_boot(P['conf'], ix, P[k] - VQ, len(ctr))
        est[~okb] = np.nan; lo[~okb] = np.nan; hi[~okb] = np.nan
        e_.plot(ctr, est, color=c, ls=ls_, lw=1.1, marker='o', ms=2.5, label=nm); e_.fill_between(ctr, lo, hi, color=c, alpha=0.25, lw=0)
        print(f'  (e) {nm}: 95% conformer-bootstrap half-width / rms by bin: ' + ' '.join(f'{(h-l)/2/m:.2f}' for m, l, h in zip(est, lo, hi) if np.isfinite(m)))
    e_.set_yscale('log'); e_.set_xlabel(r'distance to nearest atom (Å)'); e_.set_ylabel(r'rms ESP (kcal mol$^{-1}$ e$^{-1}$)')
    e_.set_ylim(0.2, 120); e_.legend(frameon=False, fontsize=5.8, loc='upper right', handlelength=1.4, labelspacing=0.25)
    lab(e_, '(e)', dx=-0.12)
    print('  rms by d_atom: ' + '; '.join(f'{c:.2f}: ' + ' '.join(f'{nm.split()[0]}{binrms(P[k]-VQ)[n]:.2f}' for k, nm, _, _ in keys) for n, c in enumerate(ctr)))
    # (f) far field on QM radial shells (no vdW-shell confound), from make_fig09_farfield.py
    sys.path.insert(0, ROOT)
    from make_fig09_farfield import farfield_panel
    f_ = fig.add_subplot(gs2[2]); farfield_panel(f_); f_.set_xlabel(r'distance from centre of mass (Å)')
    lab(f_, '(f)', dx=-0.12)
    for ax_ in (d_, e_, f_):
        ticks_inside(ax_)
    finish(fig, 'fig09_dcmnet', None)
    return have_render, True


# =====================================================================================================
# FIG. 5  IR
# =====================================================================================================
def fig5():
    fig = plt.figure(figsize=(7.0, 3.6))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.25, 1.0], left=0.09, right=0.985, top=0.93, bottom=0.37, wspace=0.36)
    a = fig.add_subplot(gs[0])
    S = load('ir_a_spectra.csv')
    pk = {}
    for m, c in (('ML/MM', ML), ('CGenFF', MM)):
        for ph, ls in (('gas', '--'), ('liquid', '-')):
            sel = lambda r, m=m, ph=ph: r['model'] == m and r['phase'] == ph
            w = col(S, 'wavenumber_cm1', sel); y = col(S, 'intensity_norm', sel)
            a.plot(w, y, color=c, ls=ls, lw=1.1)
            k = int(np.argmax(y)); pk[(m, ph)] = (w[k], y[k])
    for (m, ph), (w, y) in pk.items():
        c = ML if m == 'ML/MM' else MM
        # gas label on the high-wavenumber side for ML/MM, low side for CGenFF; liquid on the opposite side
        right = (m == 'ML/MM') == (ph == 'gas')
        # both labels clear the band maximum (the liquid label used to sit on the peak)
        yt = 1.22 if ph == 'gas' else 1.10
        if m == 'ML/MM' and ph == 'liquid':
            a.text(w, yt, f'{w:.1f}', fontsize=6.3, color=c, ha='center', va='bottom')
        else:
            a.text(w + (8 if right else -8), yt, f'{w:.1f}', fontsize=6.3, color=c, ha='left' if right else 'right', va='bottom')
        a.plot([w, w], [y, yt - 0.02], '-', color=c, lw=0.4, alpha=0.6)
    sh_pk = {m: pk[(m, 'liquid')][0] - pk[(m, 'gas')][0] for m in ('ML/MM', 'CGenFF')}
    print('  IR peak positions (grid argmax):', {k: round(v[0], 1) for k, v in pk.items()}, ' difference gas->liquid:', {k: round(v, 1) for k, v in sh_pk.items()})
    a.set_xlim(1640, 1910); a.set_xticks([1650, 1700, 1750, 1800, 1850, 1900])
    a.set_ylim(-0.02, 1.38); a.set_xlabel(r'wavenumber (cm$^{-1}$)'); a.set_ylabel('IR intensity (fixed CGenFF-charge dipole,\nnormalised to band maximum)')
    a.set_yticks([0, 0.5, 1.0])
    lab(a, '(a)')
    h = [Line2D([], [], color=ML, ls='-'), Line2D([], [], color=ML, ls='--'), Line2D([], [], color=MM, ls='-'), Line2D([], [], color=MM, ls='--')]
    legend_below(a, h, ['ML/MM liquid', 'ML/MM gas', 'CGenFF liquid', 'CGenFF gas'], ncol=4, dy=-0.22)

    b = fig.add_subplot(gs[1])
    Sh = load('ir_b_shifts.csv')
    est = ['peak', 'centroid', 'bond coordinate', 'learned dipole (peak)']
    for m, c, dx, mk in (('ML/MM', ML, -0.17, 'o'), ('CGenFF', MM, 0.17, 's')):
        for k, e in enumerate(est):
            r = [r for r in Sh if r['model'] == m and r['estimator'] == e][0]
            y = float(r['shift_cm1']); er = float(r['err_cm1']) if r['err_cm1'] != '' else None
            if er is not None:
                b.errorbar(k + dx, y, er, fmt=mk, color=c, ms=4, capsize=2, lw=0.8)
            else:
                b.plot(k + dx, y, mk, color=c, ms=4)
            s = f'{y:+.1f}' + (rf'' + '\n' + rf'$\pm${er:.1f}' if er is not None else '')
            s = s.replace('-', '−')
            below = (m == 'ML/MM')
            ha_ = 'left' if (k == 0 and dx < 0) else ('right' if (k == len(est) - 1 and dx > 0) else 'center')   # keep the label inside the axes
            xt = k + dx + (-0.12 if ha_ == 'left' else (0.12 if ha_ == 'right' else 0))
            b.text(xt, y + (-(er or 0) - 1.2 if below else (er or 0) + 1.2), s, fontsize=6, color=c, ha=ha_, va='top' if below else 'bottom')
            print(f'  shift {m:7s} {e:22s} {y:+.2f}' + (f' +- {er:.2f}' if er is not None else '  (no SE)'))
    b.axhline(-19.0, color='k', lw=0.8)
    b.axhline(0, color='0.8', lw=0.5, zorder=0)
    b.set_xlim(-0.5, 3.5); b.set_ylim(-30, 12); b.set_yticks([-20, -10, 0, 10])
    b.set_xticks(range(4)); b.set_xticklabels(['peak', 'centroid', 'C=O bond\ncoordinate', 'learned\ndipole$^\\dagger$\n(peak)'], fontsize=6.5)
    b.set_ylabel(r'gas$\to$liquid shift $\Delta\tilde\nu$ (cm$^{-1}$)')
    lab(b, '(b)')
    h = [Line2D([], [], marker='o', ls='', color=ML, ms=4), Line2D([], [], marker='s', ls='', color=MM, ms=4), Line2D([], [], color='k', lw=0.8)]
    legend_below(b, h, ['ML/MM', 'CGenFF', 'experiment (−19.0)'], ncol=3, dy=-0.30)
    fig.text(0.01, 0.01,
             'Estimators: peak = maximum of the IR band; centroid = intensity-weighted band centroid; C=O bond coordinate = peak of the C=O length power spectrum;\n'
             'learned dipole = peak of the IR band from a learned dipole model. Error bars: bootstrap SE.\n'
             '† Different dipole models: E3x one-body dipole for ML/MM, MP2-clean E3x one-body dipole for CGenFF. (a), (b) other estimators use fixed CGenFF-charge dipoles.',
             fontsize=5.8, ha='left', va='bottom', color='0.2', linespacing=1.35)
    finish(fig, 'fig07_ir', None)
    return pk, sh_pk


if __name__ == '__main__':
    only = args.only.split(',')
    if 'fig2' in only: print('== Fig. 2'); fig2()
    if 'fig4' in only: print('== Fig. 4'); hr, hf = fig4(); print('render used:', hr, ' finetuned file used:', hf)
    if 'fig5' in only: print('== Fig. 5'); fig5()
