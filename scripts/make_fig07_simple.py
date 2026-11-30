"""Fig. 7 (log Kow, out/fig07_kow_lj.pdf; manuscript Fig. 8) and Fig. S13 (out/figS13_lj_tuning.pdf) from data/figdata/mwo_kow_lj/.
Style: mmml 'nature' preset, Okabe-Ito semantic colours. 
K_ow: 5 frames (v2; v3 100 ps; v3ext = weak windows extended to 400 ps, 24 Nov) from kowlj_ab_chains_elecv3_v2v3.csv / kowlj_c_logKow.csv (scripts/export_kow_elecv3.py). Run only Fig. 8: python3 scripts/make_fig07_simple.py fig7
"""
import sys, os
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'scripts'))
DATA = str(REPO / 'data') + '/'; OUTD = str(REPO / 'out') + '/'
os.makedirs(OUTD, exist_ok=True)
import sys, csv, glob, json, os, collections, re
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, Circle, Rectangle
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
RENDER_ANGSTROM_PER_PX = 1 / 58.0  # inset: ESTIMATED from longest projected C-C bonds (1.53 A ~ 88-90 px); full box would be 1/21.4


def load(f):
    return list(csv.DictReader(l for l in open(FD + f) if not l.startswith('#')))


def letter(ax, s, x=-0.2, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='right')


def save(fig, n):
    fig.canvas.draw(); ov = find_overlapping_text(fig); print(n, 'text overlaps:', ov)
    fig.savefig(OUT + n + '.pdf'); plt.close(fig)



from PIL import Image
RENDER = DATA + 'renders/octanol_kow_inset_meoh.png'


def white(path):
    im = Image.open(path).convert('RGBA'); bg = Image.new('RGBA', im.size, 'white'); bg.alpha_composite(im)
    return np.asarray(bg.convert('RGB'))


def lighten(c, a):
    from matplotlib.colors import to_rgb
    r = np.array(to_rgb(c)); return tuple(r + (1 - r) * a)


def fig7():
    """Fig. 8 (manuscript numbering): (a) solvation free energies of methanol, (b) log Kow, (c) where the wet-octanol
    forward/reverse difference sits. ML/MM/MM: 5 frames, wet-octanol electrostatic segment with the 13-state (v3) schedule,
    the 5-state (v2) schedule alongside (same analysis code, kowlj_ab_chains_elecv3_v2v3.csv; export_kow_elecv3.py). 'v3ext' = the 13-state chains
    with the weak windows (elec 0.9-0.5, S1) extended from 100 to 400 ps (24 Nov); v2 and v3 (all windows 100 ps) are kept alongside."""
    FS = 7.0
    ML2 = ROLE['mlmm_gas']   # v2 elec schedule (old data): light caramel
    ML3 = '#CB804B'          # v3, all windows 100 ps: mid caramel (between ROLE mlmm_gas and mlmm); v3 + 400 ps weak windows: ROLE mlmm
    fig = plt.figure(figsize=(7, 2.95))
    g = GridSpec(1, 3, figure=fig, width_ratios=[1.5, 1.3, 1.25], left=0.07, right=0.995, top=0.93, bottom=0.30, wspace=0.42)
    CL = load('kowlj_ab_classical_replicas.csv'); CH = load('kowlj_ab_chains_elecv3_v2v3.csv')
    FR = sorted({int(r['frame']) for r in CH}); n = len(FR)

    def ch(v, box, d, key='dG_MBAR'):
        return np.array([float(r[key]) for f in FR for r in CH if r['elec'] == v and r['box'] == box and r['direction'] == d and int(r['frame']) == f])
    # ---- (a) dG_solv: chain mean per frame (bar = mean over frames +- SE), fwd (up) / rev (down) triangles per frame
    b = fig.add_subplot(g[0]); letter(b, 'a', x=-0.13, y=1.0)
    W = 0.25; jit = np.linspace(-0.045, 0.105, n); XSE = -0.085   # frames right of centre, SE bar left of centre
    bars = [(-0.17, 'water', 'v3', ML), (0.62, 'wetoct', 'v2', ML2), (0.92, 'wetoct', 'v3', ML3), (1.22, 'wetoct', 'v3ext', ML)]
    for xb, box, v, col in bars:
        fw, rv = ch(v, box, 'fwd'), ch(v, box, 'rev'); m_f = 0.5 * (fw + rv); m = m_f.mean(); se = m_f.std(ddof=1) / np.sqrt(n)
        b.bar(xb, m, W, color=col, zorder=1); b.errorbar(xb + XSE, m, se, color='k', lw=1.8, capsize=0, zorder=4)
        for k in range(n):
            b.plot([xb + jit[k]] * 2, [fw[k], rv[k]], color='k', lw=0.5, zorder=3)
        b.plot(xb + jit, fw, '^', ms=2.8, mfc='w', mec='k', mew=0.5, ls='', zorder=4)
        b.plot(xb + jit, rv, 'v', ms=2.8, mfc='k', mec='k', mew=0.5, ls='', zorder=4)
        b.text(xb, 0.12, f'{m:.2f}', ha='center', va='bottom', fontsize=FS - 0.8, color=col if col not in (ML2, ML3) else ROLE['dens_edge'], rotation=90)
        print(f'  fig07 (a) ML/MM/MM {box} elec {v}: {m:.3f} +- {se:.3f} (SE, {n} frames)')
    for xb, box in ((0.17, 'water'), (1.55, 'wetoct')):
        cv = np.array([float(r['dG_MBAR']) for r in CL if r['leg'] == box]); mu = cv.mean(); sc = cv.std(ddof=1) / np.sqrt(len(cv))
        b.bar(xb, mu, W, color=MM); b.errorbar(xb, mu, sc, color='k', lw=1.2, capsize=2, zorder=4)
        b.text(xb, 0.12, f'{mu:.2f}', ha='center', va='bottom', fontsize=FS - 0.8, color=MM, rotation=90)
    b.axhline(0, color='k', lw=0.5); b.set_xticks([0, 0.92]); b.set_xticklabels(['water', 'wet octanol'], fontsize=FS); b.tick_params(axis='x', length=0)
    b.tick_params(axis='y', labelsize=FS - 0.5)
    b.set_ylim(-7.6, 1.3); b.set_xlim(-0.42, 1.8); b.set_ylabel(r'$\Delta G_\mathrm{solv}$ of methanol (kcal mol$^{-1}$)', fontsize=FS)
    hs = [Rectangle((0, 0), 1, 1, fc=ML), Rectangle((0, 0), 1, 1, fc=ML3), Rectangle((0, 0), 1, 1, fc=ML2), Rectangle((0, 0), 1, 1, fc=MM),
          plt.Line2D([], [], marker='^', mfc='w', mec='k', ls='', ms=3), plt.Line2D([], [], marker='v', mfc='k', mec='k', ls='', ms=3)]
    b.legend(handles=hs, labels=['ML/MM/MM, 13 elec. states, 400 ps', 'ML/MM/MM, 13 elec. states, 100 ps', 'ML/MM/MM, 5 elec. states, 100 ps',
                                 'TIP3P/CGenFF replicas', 'forward, per frame', 'reverse, per frame'],
             loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=FS - 1.2, handlelength=1.0, columnspacing=0.6,
             handletextpad=0.4, labelcolor=[ML, ROLE['dens_edge'], ROLE['dens_edge'], MM, 'k', 'k'])
    # ---- (b) log Kow
    c = fig.add_subplot(g[1]); letter(c, 'b', x=-0.2, y=1.0)
    C = {r['method']: r for r in load('kowlj_c_logKow.csv')}
    items = [('ML/MM/MM elec v2 (5 frames)', ML2, 'v2'), ('ML/MM/MM elec v3 (5 frames)', ML3, 'v3'),
             ('ML/MM/MM elec v3 + ext (5 frames)', ML, 'v3ext'), ('CGenFF classical', MM, None)]
    for x, (key, col, v) in enumerate(items):
        r = C[key]; val = float(r['logKow']); se = float(r['err_stat'])
        xe = x - 0.13 if v else x
        c.bar(x, val, 0.62, color=col); c.errorbar(xe, val, se, color='k', lw=1.8, capsize=0, zorder=4)
        if r.get('err_tot'): c.errorbar(xe, val, float(r['err_tot']), color='k', lw=0.7, capsize=2.5, zorder=4)   # SE (+) mean half fwd/rev diff.
        c.text(x, 0.05, f'{val:.2f}', ha='center', va='bottom', fontsize=FS - 0.5, color=col if col not in (ML2, ML3) else ROLE['dens_edge'])
        if v:
            lk = (0.5 * (ch(v, 'water', 'fwd') + ch(v, 'water', 'rev')) - 0.5 * (ch(v, 'wetoct', 'fwd') + ch(v, 'wetoct', 'rev'))) / KT
            c.plot(x + np.linspace(-0.02, 0.22, n), lk, 'o', color='w', ms=3, mec='k', mew=0.5, zorder=5)
            print(f'  fig07 (b) elec {v}: logKow {val:.3f} +- {se:.3f} (SE), +- {float(r["err_tot"]):.3f} (total), per frame {np.round(lk, 2)}')
    c.axhline(-0.824, color=K, lw=0.9); c.axhline(0, color='k', lw=0.5)
    c.text(3.0, -0.9, 'experiment\n$-$0.82', ha='center', va='top', fontsize=FS - 0.8, color=K, linespacing=1.0)
    c.set_xticks([0, 1, 2, 3]); c.set_xticklabels(['5 st.,\n100 ps', '13 st.,\n100 ps', '13 st.,\n400 ps', 'TIP3P/\nCGenFF'], fontsize=FS - 1.0, linespacing=1.0)
    c.tick_params(axis='x', length=0)
    for t_, col_ in zip(c.get_xticklabels(), (ROLE['dens_edge'], ROLE['dens_edge'], ML, MM)): t_.set_color(col_)
    c.tick_params(axis='y', labelsize=FS - 0.5)
    c.set_xlim(-0.5, 3.8); c.set_ylim(-3.0, 0.35); c.set_ylabel(r'$\log K_\mathrm{ow}$ (methanol)', labelpad=1, fontsize=FS)
    c.legend(handles=[plt.Line2D([], [], color='k', lw=1.8), plt.Line2D([], [], color='k', lw=0.7, marker='_', ms=4),
                      plt.Line2D([], [], marker='o', mfc='w', mec='k', ls='', ms=3)],
             labels=['SE over frames or replicas', 'total, incl. fwd/rev difference', 'individual frames'], loc='upper center',
             bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=FS - 0.8, handlelength=1.4)
    # ---- (c) wet octanol forward - reverse dF by segment and frame (BAR sums); dG_fwd - dG_rev = -(sum)
    d = fig.add_subplot(g[2]); letter(d, 'c', x=-0.2, y=1.0)
    # columns: old data open/light, extended (400 ps) filled; 13-state elec appears with and without the extension
    segs = [('S1', 'dF_S1', 'v3', ROLE['stage_ml'], 'light', 0.0), ('S1', 'dF_S1', 'v3ext', ROLE['stage_ml'], True, 0.6),
            ('elec 5', 'dF_elec', 'v2', EL, False, 1.7), ('elec 13', 'dF_elec', 'v3', EL, 'light', 2.4), ('elec 13', 'dF_elec', 'v3ext', EL, True, 3.0),
            ('vdW', 'dF_vdW', 'v3', VW, True, 4.0)]
    for lab, key, v, col, filled, x in segs:
        dd = ch(v, 'wetoct', 'fwd', key) - ch(v, 'wetoct', 'rev', key)
        mfc = col if filled is True else ('w' if filled is False else lighten(col, 0.55))
        d.plot(x + np.linspace(-0.16, 0.16, n), dd, 'o', ms=3.4, mfc=mfc, mec=col if filled is False else 'k', mew=0.9 if filled is False else 0.5, ls='', zorder=4)
        d.plot([x - 0.24, x + 0.24], [dd.mean()] * 2, color='k', lw=1.0, zorder=3)
        d.text(x, 4.05, f'{np.abs(dd).mean():.2f}', ha='center', va='bottom', fontsize=FS - 1.4, color='k')
        print(f'  fig07 (c) {lab!r} {v}: fwd-rev {np.round(dd, 2)} mean {dd.mean():+.2f} mean|.| {np.abs(dd).mean():.2f}')
    d.text(-0.4, 4.55, r'mean $|\cdot|$:', ha='left', va='bottom', fontsize=FS - 0.8)
    d.axhline(0, color='k', lw=0.5)
    d.set_xticks([0.3, 2.4, 4.0]); d.set_xticklabels(['ML to MM', 'electrostatics', 'vdW'], fontsize=FS - 0.5); d.tick_params(axis='x', length=0)
    d.tick_params(axis='y', labelsize=FS - 0.5)
    d.set_xlim(-0.45, 4.45); d.set_ylim(-2.0, 5.2)
    d.set_ylabel(r'wet octanol $\Delta F_\mathrm{fwd}-\Delta F_\mathrm{rev}$ (kcal mol$^{-1}$)', fontsize=FS, labelpad=1)
    d.legend(handles=[plt.Line2D([], [], marker='o', mfc='w', mec='0.3', mew=0.9, ls='', ms=3.4), plt.Line2D([], [], marker='o', mfc=lighten('0.4', 0.55), mec='k', mew=0.5, ls='', ms=3.4),
                      plt.Line2D([], [], marker='o', mfc='0.4', mec='k', mew=0.5, ls='', ms=3.4), plt.Line2D([], [], color='k', lw=1.0)],
             labels=['5 elec states, 100 ps', '100 ps windows', '400 ps weak windows', 'mean over frames'], loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=1,
             fontsize=FS - 0.8, handlelength=1.4)
    save(fig, 'fig07_kow_lj')


def fig_si_lj():
    fig = plt.figure(figsize=(7, 2.9))
    g = GridSpec(1, 2, figure=fig, left=0.09, right=0.98, top=0.90, bottom=0.30, wspace=0.38)
    # ---- (d) DCM dHvap(T)
    ax = fig.add_subplot(g[0, 0]); letter(ax, 'a', x=-0.12)
    D = load('kowlj_d_dcm_dHvap_T.csv')
    # fitted lambda_eps and reference density are read from the CSV header written by the lambda_eps refit (update_figdata_1300.py)
    hdr = open(FD + 'kowlj_d_dcm_dHvap_T.csv').readline()
    lam_fit = float(re.search(r'paper lambda_eps=([0-9.]+)', hdr).group(1)); rho_ref = float(re.search(r'rho=([0-9.]+) g/cm3', hdr).group(1))
    T = np.array([float(r['T_K']) for r in D]); st = np.array([float(r['dHvap_stock']) for r in D]) * KJ2KCAL
    ft = np.array([float(r['dHvap_fit']) for r in D]) * KJ2KCAL; tg = np.array([float(r['dHvap_target']) for r in D]) * KJ2KCAL
    rm_s = np.sqrt(np.mean((st - tg) ** 2)); rm_f = np.sqrt(np.mean((ft - tg) ** 2))
    print(f'RMSE vs target (kcal/mol): stock {rm_s:.3f}  fit {rm_f:.4f}  (lambda_eps {lam_fit}, rho {rho_ref})')
    o = np.argsort(T)
    ax.plot(T[o], tg[o], '-', color=K, lw=1.0, label='target')
    SE = {round(float(r['T_K']), 1): float(r['se_stock_kcal']) for r in load('kowlj_d_dcm_dHvap_T_se.csv')}
    se = np.array([SE[round(t, 1)] for t in T])
    ax.fill_between(T[o], (st - se)[o], (st + se)[o], color=ML, alpha=0.25, lw=0)
    ax.errorbar(T[o], st[o], yerr=se[o], fmt='none', ecolor=ML, elinewidth=0.8, capsize=1.5)
    ax.plot(T[o], st[o], 'o--', color=ML, mfc='w', ms=3.5, lw=0.9, label=r'stock ($\lambda_\epsilon$ = 1) $\pm$ SE')
    ax.plot(T[o], ft[o], 's-.', color=LAM, ms=3, lw=0.9, label=rf'fit ($\lambda_\epsilon$ = {lam_fit:.3f})')
    ax.set_xlim(255, 348); ax.set_xticks([260, 280, 300, 320, 340])
    ax.set_xlabel('T (K)'); ax.set_ylabel(r'$\Delta H_\mathrm{vap}$ (kcal mol$^{-1}$)')
    ax.text(0.03, 0.04, f'RMSE vs target\nstock {rm_s:.2f} kcal mol$^{{-1}}$\nfit {rm_f:.3f} kcal mol$^{{-1}}$\n'
            f'fit at the NpT density\n({rho_ref:.3f} g cm$^{{-3}}$)', transform=ax.transAxes, ha='left', va='bottom', fontsize=6)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=3, columnspacing=1.2)
    # ---- (e) B2 vs lambda
    ax = fig.add_subplot(g[0, 1]); letter(ax, 'b', x=-0.16)
    E = load('kowlj_e_B2_vs_lambda_eps.csv')
    xs = {}
    for mol, mk, lab in (('dcm', 'o', 'DCM'), ('aco', 's', 'acetone')):
        rows = [r for r in E if r['molecule'] == mol and r['lambda_eps'] != '']
        lam = [float(r['lambda_eps']) for r in rows]; b2 = [float(r['B2_300K_cm3mol']) for r in rows]; se = [float(r['se']) for r in rows]
        ax.errorbar(lam, b2, se, fmt='none', ecolor=ROLE['ink2'], lw=0.8, capsize=1.5)
        ax.plot(lam[0], b2[0], mk, color=ML, ms=4, mfc='w'); ax.plot(lam[1], b2[1], mk, color=LAM, ms=4)
        ax.annotate('', xy=(lam[1], b2[1]), xytext=(lam[0], b2[0]), arrowprops=dict(arrowstyle='-|>', color=ROLE['ink2'], lw=0.9,
                    shrinkA=3, shrinkB=3))
        d = b2[1] - b2[0]
        ax.text((lam[0] + lam[1]) / 2, (b2[0] + b2[1]) / 2 + (30 if mol == 'dcm' else 90), f'{lab}: {b2[0]:.0f} $\\to$ {b2[1]:.0f}\n({d:+.0f} cm$^3$ mol$^{{-1}}$)',
                ha='center', va='bottom', fontsize=6, color=ROLE['ink'])
        for r in E:
            if r['molecule'] == mol and r['label'].startswith('experiment'):
                ls = '-' if 'NH1970' in r['label'] else ':'
                ax.axhline(float(r['B2_300K_cm3mol']), color=K, lw=0.8, ls=ls)
                up = 'LS2006' not in r['label'] and not (mol == 'aco')
                ax.text(1.38, float(r['B2_300K_cm3mol']) + (18 if up or 'LS2006' in r['label'] else -18), f"{lab} {r['label'].split()[1]}: {float(r['B2_300K_cm3mol']):.0f}", ha='right', va='bottom' if (up or 'LS2006' in r['label']) else 'top', fontsize=6)
    ax.set_xlim(0.78, 1.40); ax.set_ylim(-2100, -280)
    ax.set_xticks([0.8, 1.0, 1.2, 1.4]); ax.set_yticks([-2000, -1600, -1200, -800, -400])
    ax.set_xlabel(r'$\lambda_\epsilon$ (LJ well-depth scale)'); ax.set_ylabel(r'$B_2$(300 K) (cm$^3$ mol$^{-1}$)')
    ax.plot([], [], 'o', color=ML, mfc='w', ms=4, label='stock ($\\lambda_\\epsilon$ = 1)')
    ax.plot([], [], 'o', color=LAM, ms=4, label='tuned')
    ax.plot([], [], '-', color=K, lw=0.8, label='experiment (NH1970)')
    ax.plot([], [], ':', color=K, lw=0.8, label='acetone EOS (LS2006)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2, columnspacing=1.0, handletextpad=0.3)
    save(fig, 'figS13_lj_tuning')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'fig7': fig7()
    else: fig7(); fig_si_lj()
