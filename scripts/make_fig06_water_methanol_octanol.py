"""Fig. 6 (water/methanol/octanol) and Fig. 7 (log Kow + LJ) from data/figdata/mwo_kow_lj/.
Style: mmml 'nature' preset, Okabe-Ito semantic colours. 
Fig. 6 (e) and (a): 5-frame K_ow numbers and the 13-state wet-octanol elec schedule from kowlj_ab_chains_elecv3_v2v3.csv, kowlj_c_logKow.csv, mwo_a_schedule_elecv3_wetoct.csv (scripts/export_kow_elecv3.py).
"""
import sys, os
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'scripts'))
DATA = str(REPO / 'data') + '/'; OUTD = str(REPO / 'out') + '/'
os.makedirs(OUTD, exist_ok=True)
import sys, csv, glob, json, os, collections
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, Circle, Rectangle
import figstyle
from figstyle import apply_plot_style, find_overlapping_text, ROLE, apply_palette
apply_plot_style("nature")
apply_palette()
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5,
                     'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'legend.frameon': False})
ML, MM, K, DEN = ROLE['mlmm'], ROLE['cgenff'], ROLE['ref'], ROLE['dens']
EL, VW = ROLE['stage_elec'], ROLE['stage_vdw']
LAM = ROLE['lam']   # lambda_eps-scaled (tuned) ML/MM
FD = DATA + 'figdata/mwo_kow_lj/'; OUT = OUTD
KT = 1.337  # 2.303RT kcal/mol at 292.15 K
KJ2KCAL = 1 / 4.184
# render scale: front face of the 39.84 A box measures ~840 px at 10 deg yaw -> 39.84*cos(10deg)=39.2 A -> 21.4 px/A (orthographic)
RENDER_ANGSTROM_PER_PX = 1 / 45.5  # inset render: FITTED (20 Nov) by projecting the 13 heavy atoms of the 4 ML molecules of
# $MLMM_ROOT/training/octanol/freeenergy/mlmm_inputs/wetoct40_r0/model.crd with the render rotation (-70x, 10y) onto the opaque-atom
# blobs of the PNG (median residual 0.8 px); the earlier 1/58 was an estimate from bond lengths
# projected centroids (px, col/row) and centroid distances R from the methanol, same fit:
RENDER_ML_MOLS = {'MEOH': (583.5, 505.9, 0.0), 'TIP3 a': (503.3, 399.8, 3.40), 'OCOH': (719.3, 461.1, 3.91), 'TIP3 b': (637.8, 314.8, 5.59)}


def load(f):
    return list(csv.DictReader(l for l in open(FD + f) if not l.startswith('#')))


def letter(ax, s, x=-0.2, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='right')


def save(fig, n):
    fig.canvas.draw(); ov = find_overlapping_text(fig); print(n, 'text overlaps:', ov)
    fig.savefig(OUT + n + '.pdf'); plt.close(fig)


# =====================================================================  FIG 7 (manuscript): mixed liquids and octanol-water partitioning
def fig6():
    """Merged figure (30 Nov 2026; was Figs 7 and 8): (a) solvation free energies, (b) slab mixing, (c) ML/MM/MM partitioning,
    (d) methanol in water and wet octanol, final protocol, (e) log Kow. Schedule, cycle, overlap matrix and window variants are no longer drawn."""
    FW, FH = 7.0, 5.3
    fig = plt.figure(figsize=(FW, FH))
    gt = GridSpec(1, 2, figure=fig, left=0.075, right=0.972, top=0.955, bottom=0.60, wspace=0.2, width_ratios=[1.0, 1.75])
    def axin(x, y, w, h):   # axes placed in inches (bottom row)
        return fig.add_axes([x / FW, y / FH, w / FW, h / FH])
    # ---- (a) dG_solv bars
    ax = fig.add_subplot(gt[0, 0]); letter(ax, 'a')
    B = [r for r in load('mwo_b_dGsolv_dHvap.csv') if r['quantity'] == 'dG_solv']
    meths = [('ML/MM', ML), ('TIP3P/CGenFF', MM), ('experiment', K)]
    w = 0.25
    for si, sp in enumerate(('water', 'methanol')):
        for mi, (m, c) in enumerate(meths):
            r = [x for x in B if x['species'] == sp and x['method'] == m][0]
            v = float(r['value_kcal_mol']); x = si + (mi - 1.0) * w
            ax.bar(x, v, w * 0.9, color=c, label=m if si == 0 else None)
            if r['sem_kcal_mol'] != '': ax.errorbar(x, v, yerr=float(r['sem_kcal_mol']), color='k', lw=0.8, capsize=1.8, capthick=0.8)
            dag = 'source not traced' in r['verification']
            ax.text(x, 0.25, f'{v:.2f}' + (r'$^\dagger$' if dag else ''), ha='center', va='bottom', fontsize=6.3,
                    rotation=90, color=c)
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['water', 'methanol']); ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-9.6, 2.9); ax.set_ylabel(r'$\Delta G_\mathrm{solv}$ (kcal mol$^{-1}$)')
    ax.tick_params(axis='x', length=0)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.11), ncol=2, columnspacing=0.8, handlelength=0.8, handletextpad=0.3,
              labelcolor=[c for _, c in meths], fontsize=6.5)
    # ---- (b) mixing
    ax = fig.add_subplot(gt[0, 1]); letter(ax, 'b')
    A = load('mwo_c_mixing_At.csv')
    runs = collections.OrderedDict()
    for r in A:
        runs.setdefault((r['run'], r['model_label']), []).append((float(r['t_ps']), float(r['A'])))
    # every run is drawn to its end (25 ps bins); mean and bands only where all runs of the model are present
    models = [('classical TIP4P/2005+OPLS', 'TIP4P/2005+OPLS', MM, '-', True),
              ('ML/MM Kow student', r'ML/MM, $K_\mathrm{ow}$ model', ML, '-', True),
              ('ML/MM original student', 'ML/MM, original', ML, (0, (1, 1)), False),
              ('ML/MM guard fine-tune', 'ML/MM, fine-tuned', ML, (0, (3, 1.2)), False)]
    BIN, T_SHOW = 25.0, 1500.0
    handles = []
    for lab, short, c, ls, band in models:
        ys, n = [], 0
        for (run, ml), d in runs.items():
            if ml != lab: continue
            d = np.array(sorted(d)); n += 1
            ib = np.floor((d[:, 0] - 1e-9) / BIN).astype(int); ub = np.unique(ib)
            tb = np.array([d[ib == k, 0].mean() for k in ub]); yb = np.array([d[ib == k, 1].mean() for k in ub])
            ax.plot(tb, yb, color=c, lw=figstyle.REP_LW if band else 0.7, alpha=figstyle.REP_ALPHA if band else 0.55, ls=ls)
            ys.append((ub, yb))
        if band:
            m = min(len(y) for _, y in ys); Y = np.array([y[:m] for _, y in ys]); x = (np.arange(m) + 0.5) * BIN
            mu, sd = Y.mean(0), Y.std(0, ddof=1); se = sd / np.sqrt(len(Y))
            ax.fill_between(x, mu - sd, mu + sd, color=c, alpha=figstyle.SD_ALPHA, lw=0)
            ax.fill_between(x, mu - se, mu + se, color=c, alpha=figstyle.SE_ALPHA, lw=0)
            ax.plot(x, mu, color=c, lw=1.5, ls=ls)
            print(f'  fig6b {short}: n={n}, A(50) {np.interp(50, x, mu):.2f}, A(1000) {np.interp(1000, x, mu):.3f}, A(1475) {np.interp(1475, x, mu):.3f}')
        else:
            print(f'  fig6b {short}: n={n}, bins per run {[len(y) for _, y in ys]}')
        handles.append(ax.plot([], [], color=c, lw=1.5 if band else 0.9, ls=ls, label=f'{short} ($n={n}$)')[0])
    ax.axhline(0.052, color='0.6', lw=0.6, ls=':')   # ideal random mixture of 270 + 317 molecules: 0.052 +- 0.019
    ax.set_xlabel('t (ps)'); ax.set_ylabel('mixing order parameter $A$'); ax.set_xlim(0, T_SHOW); ax.set_ylim(0, 0.66)
    ax.set_xticks([0, 500, 1000, 1500])
    leg = ax.legend(handles=handles, loc='upper right', ncol=1, handlelength=1.6, fontsize=6.2, borderaxespad=0.4, labelspacing=0.25)
    for t_, m_ in zip(leg.get_texts(), models): t_.set_color(m_[2])
    # ---- (c) ML/MM/MM partitioning: render + pair-treatment key (scheme: karml KARML_ML_SOLUTE solute mode, Sec. octanol)
    ax = axin(0.03, 0.22, 1.68, 1.68 * 1133 / 1100)
    for t_, xin in (('c', 0.14),):   # bottom-row letters on one baseline
        fig.text(xin / FW, 2.42 / FH, t_, fontsize=9, fontweight='bold', va='bottom', ha='right')
    rend = sorted(glob.glob(DATA + 'renders/*octanol*inset*.png'))
    raw = plt.imread(rend[-1]); alpha = raw[..., 3]
    img = raw[..., :3] * alpha[..., None] + (1 - alpha[..., None])      # composite the transparent background on white
    h, wd = img.shape[:2]; cx, cy = RENDER_ML_MOLS['MEOH'][:2]   # projected methanol centroid (see RENDER_ML_MOLS)
    ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values(): sp_.set_visible(False)
    pxA = 1 / RENDER_ANGSTROM_PER_PX
    from matplotlib.patches import Wedge
    ax.add_patch(Wedge((cx, cy), 6.0 * pxA, 0, 360, width=1.5 * pxA, fc=ROLE['ink2'], alpha=0.16, lw=0))   # switching shell
    ax.add_patch(Circle((cx, cy), 4.5 * pxA, fc=ML, alpha=0.13, lw=0))                                      # ML pairs
    ax.add_patch(Circle((cx, cy), 4.5 * pxA, fill=False, ec=ML, lw=0.9, ls=(0, (3, 1.5))))
    ax.add_patch(Circle((cx, cy), 6.0 * pxA, fill=False, ec=ROLE['ink2'], lw=0.9, ls=(0, (3, 1.5))))
    import matplotlib.patheffects as pe
    HALO = [pe.withStroke(linewidth=1.6, foreground='w')]
    for r_, c_, t_, ang in ((4.5, ML, '4.5 Å', -125), (6.0, ROLE['ink2'], '6 Å', -60)):   # radius labels just outside each circle
        rr = r_ * pxA + 30; ax.text(cx + rr * np.cos(np.radians(ang)), cy - rr * np.sin(np.radians(ang)), t_, color=c_, fontsize=6.5,
                                    ha='center', va='center', fontweight='bold', path_effects=HALO)
    for k_, (px_, py_, R_) in RENDER_ML_MOLS.items():   # centroid distance of each ML neighbour, coloured by its pair treatment
        if R_ == 0: continue
        dx_, dy_ = {'TIP3 a': (-75, -10), 'OCOH': (85, 40), 'TIP3 b': (85, -5)}[k_]
        ax.text(px_ + dx_, py_ + dy_, f'{R_:.1f}', color=ML if R_ < 4.5 else ROLE['ink2'], fontsize=6.3,
                ha='center', va='center', fontweight='bold', path_effects=HALO)
    ax.text(0.5, 1.01, 'methanol in wet octanol;\nML neighbours labelled with $R$ (Å)', transform=ax.transAxes, ha='center', va='bottom', fontsize=6.5)
    ax.text(0.98, 0.0, 'classical\nsolvent', transform=ax.transAxes, ha='right', va='bottom', fontsize=6.5, color=MM)
    L = 5.0 * pxA; x0 = wd * 0.03; y0 = h * 0.97
    ax.plot([x0, x0 + L], [y0, y0], color='k', lw=2, solid_capstyle='butt')
    ax.text(x0 + L / 2, y0 - h * 0.015, '5 Å', ha='center', va='bottom', fontsize=6.5)
    ax.set_xlim(0, wd); ax.set_ylim(h, 0)
    # pair-treatment key, text in the colour of its region (ML caramel, switching shell grey, classical teal; as Fig. 2a)
    kx = axin(1.74, 0.02, 1.5, 2.45); kx.axis('off'); kx.set_xlim(0, 1); kx.set_ylim(0, 1)
    SH = ROLE['ink2']
    key = [('pair terms by distance $R$', 'k', 'bold'),
           ('methanol–solvent, $R$ < 4.5 Å:\nML pair term', ML, 'normal'),
           ('methanol–solvent, 4.5–6 Å:\nML switched to\nCGenFF/TIP3P LJ + Coulomb', SH, 'normal'),
           ('methanol–solvent, $R$ > 6 Å:\nCGenFF/TIP3P LJ + Coulomb', MM, 'normal'),
           ('solvent–solvent, all $R$\n(also between ML neighbours):\nCGenFF/TIP3P LJ + Coulomb', MM, 'normal'),
           ('intramolecular terms', 'k', 'bold'),
           ('methanol: ML', ML, 'normal'),
           ('solvent: CGenFF, flexible TIP3P', MM, 'normal')]
    KF = 6.8; LH = KF * 1.18 / 72 / 2.45   # one text line in axes fraction (2.45 in tall)
    y_ = 1.0
    for k_, (t_, c_, fw) in enumerate(key):
        if k_ in (1, 2, 3, 4, 5): y_ -= 0.55 * LH
        kx.text(0.0, y_, t_, color=c_, fontsize=KF, fontweight=fw, ha='left', va='top', linespacing=1.1)
        y_ -= LH * (t_.count('\n') + 1)
    # ---- (d) methanol in water and wet octanol: ML/MM/MM final protocol (wet octanol 13 electrostatic states, weak windows 400 ps), chains per frame
    ax = axin(3.72, 0.42, 1.75, 1.95); fig.text(3.45 / FW, 2.42 / FH, 'd', fontsize=9, fontweight='bold', va='bottom', ha='right')
    CL = load('kowlj_ab_classical_replicas.csv'); CH = load('kowlj_ab_chains_elecv3_v2v3.csv'); FR = sorted({int(r['frame']) for r in CH}); n = len(FR)
    def ch(v, box, d):
        return np.array([float(r['dG_MBAR']) for f in FR for r in CH if r['elec'] == v and r['box'] == box and r['direction'] == d and int(r['frame']) == f])
    jit = np.linspace(-0.07, 0.11, n)
    for x, box, v in ((0, 'water', 'v3'), (1, 'wetoct', 'v3ext')):
        fw, rv = ch(v, box, 'fwd'), ch(v, box, 'rev'); m_f = 0.5 * (fw + rv); m = m_f.mean(); se = m_f.std(ddof=1) / np.sqrt(n); xb = x - 0.19
        ax.bar(xb, m, 0.34, color=ML, zorder=1); ax.errorbar(xb - 0.12, m, se, color='k', lw=1.6, zorder=4)
        for k in range(n): ax.plot([xb + jit[k]] * 2, [fw[k], rv[k]], color='k', lw=0.5, zorder=3)
        ax.plot(xb + jit, fw, '^', ms=2.8, mfc='w', mec='k', mew=0.5, ls='', zorder=4); ax.plot(xb + jit, rv, 'v', ms=2.8, mfc='k', mec='k', mew=0.5, ls='', zorder=4)
        ax.text(xb, 0.12, f'{m:.2f}', ha='center', va='bottom', fontsize=6.3, color=ML)
        cv = np.array([float(r['dG_MBAR']) for r in CL if r['leg'] == box]); mu = cv.mean(); sc = cv.std(ddof=1) / np.sqrt(len(cv)); xc = x + 0.19
        ax.bar(xc, mu, 0.34, color=MM); ax.errorbar(xc, mu, sc, color='k', lw=1.0, capsize=2, zorder=4); ax.text(xc, 0.12, f'{mu:.2f}', ha='center', va='bottom', fontsize=6.3, color=MM)
        print(f'  fig6d {box}: ML/MM/MM {m:.3f} +- {se:.3f} ({n} frames); classical {mu:.3f} +- {sc:.3f}')
    ax.axhline(0, color='k', lw=0.5); ax.set_xticks([0, 1]); ax.set_xticklabels(['water', 'wet octanol']); ax.tick_params(axis='x', length=0)
    ax.set_ylim(-7.4, 0.9); ax.set_xlim(-0.5, 1.5); ax.set_ylabel(r'$\Delta G_\mathrm{solv}$ of methanol (kcal mol$^{-1}$)', labelpad=1)
    ax.text(0.97, 0.10, '$\\triangle$ forward', transform=ax.transAxes, fontsize=6, ha='right'); ax.text(0.97, 0.03, '$\\blacktriangledown$ reverse', transform=ax.transAxes, fontsize=6, ha='right')
    # ---- (e) log Kow
    ax = axin(6.0, 0.42, 0.95, 1.95); fig.text(5.72 / FW, 2.42 / FH, 'e', fontsize=9, fontweight='bold', va='bottom', ha='right')
    C = {r['method']: r for r in load('kowlj_c_logKow.csv')}
    lk = (0.5 * (ch('v3', 'water', 'fwd') + ch('v3', 'water', 'rev')) - 0.5 * (ch('v3ext', 'wetoct', 'fwd') + ch('v3ext', 'wetoct', 'rev'))) / KT
    for x, (key, col) in enumerate((('ML/MM/MM elec v3 + ext (5 frames)', ML), ('CGenFF classical', MM))):
        r = C[key]; val = float(r['logKow']); xe = x - 0.15 if x == 0 else x
        ax.bar(x, val, 0.7, color=col); ax.errorbar(xe, val, float(r['err_stat']), color='k', lw=1.8, zorder=4)
        if r.get('err_tot'): ax.errorbar(xe, val, float(r['err_tot']), color='k', lw=0.7, capsize=2.5, zorder=4)
        ax.text(x, 0.04, f'{val:.2f}', ha='center', va='bottom', fontsize=6.3, color=col)
        print(f'  fig6e {key}: {val:.3f} +- {float(r["err_stat"]):.3f} (total {r.get("err_tot")})')
    ax.plot(np.linspace(0.02, 0.26, n), lk, 'o', color='w', ms=2.8, mec='k', mew=0.5, zorder=5)
    ax.axhline(-0.824, color=K, lw=0.9); ax.axhline(0, color='k', lw=0.5); ax.text(1.45, -0.88, 'exp. $-$0.82', ha='right', va='top', fontsize=6, color=K)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['ML/MM\n/MM', 'classical'], fontsize=6); ax.tick_params(axis='x', length=0); ax.set_xlim(-0.5, 1.5); ax.set_ylim(-1.9, 0.25); ax.set_ylabel(r'$\log K_\mathrm{ow}$', labelpad=1)
    save(fig, 'fig06_water_methanol_octanol')


if __name__ == '__main__':
    fig6()   # fig07_kow_lj (window variants) is produced by make_fig07_simple.py
    print('fig06_water_methanol_octanol ok')
