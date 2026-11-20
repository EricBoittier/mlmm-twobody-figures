"""Fig. 7 (log Kow, out/fig07_kow_lj.pdf; manuscript Fig. 8) and Fig. S13 (out/figS13_lj_tuning.pdf) from data/figdata/mwo_kow_lj/.
Style: mmml 'nature' preset, Okabe-Ito semantic colours. 
Frames 1-4 of the Kow chains are DUMMY (see MANIFEST.csv) unless real ones are present in the multiframe json.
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


def fig7():
    """Fig. 8 (manuscript numbering): (a) solvation free energies of methanol, (b) log Kow. Frame 0 only.
    The POV-Ray render of the former panel (a) was removed (review round 1); the same render is Fig. 7(d)."""
    FS = 7.5   # text size; the figure is two bar panels across the full page width
    fig = plt.figure(figsize=(7, 2.75))
    g = GridSpec(1, 2, figure=fig, width_ratios=[1.25, 1.0], left=0.085, right=0.985, top=0.93, bottom=0.27, wspace=0.3)
    CL = load('kowlj_ab_classical_replicas.csv')
    js = json.load(open(DATA + 'training/octanol/freeenergy/mlmm_chain/ft3sol_100/kow_results_multiframe.json'))
    fr = sorted(int(k) for k in js['frames_complete']); n = len(fr); PF = js['per_frame']
    b = fig.add_subplot(g[0]); letter(b, 'a', x=-0.11, y=1.0)
    for box, xb, key in (('water', 0, 'dG_water'), ('wetoct', 1, 'dG_wetoct')):
        v = np.array([PF[str(f)][key] for f in fr]); m = v.mean(); se = v.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        b.bar(xb - 0.2, m, 0.36, color=ML)
        if n > 1: b.errorbar(xb - 0.2, m, se, color='k', lw=0.8, capsize=1.5)
        else:   # single frame: MBAR statistical error of the chain mean (thick) and half forward/reverse hysteresis (thin), as in (b)
            es = float(PF[str(fr[0])]['err_' + box]); hy = float(PF[str(fr[0])]['half_hyst_' + box])
            b.errorbar(xb - 0.2, m, es, color='k', lw=1.8, capsize=0, zorder=4); b.errorbar(xb - 0.2, m, hy, color='k', lw=0.7, capsize=2.5, zorder=4)
            print(f'  fig07 (a) ML/MM/MM {box}: {m:.3f} stat {es:.3f} half-hyst {hy:.3f}')
        b.plot([xb - 0.2] * n, v, 'o', color='w', ms=3, mec='k', mew=0.5, zorder=4)
        b.text(xb - 0.2, 0.12, f'{m:.2f}', ha='center', va='bottom', fontsize=FS - 0.5, color=ML)
        cv = np.array([float(r['dG_MBAR']) for r in CL if r['leg'] == box]); mu = cv.mean(); sc = cv.std(ddof=1) / np.sqrt(len(cv))
        b.bar(xb + 0.2, mu, 0.36, color=MM); b.errorbar(xb + 0.2, mu, sc, color='k', lw=0.8, capsize=1.5)
        b.text(xb + 0.2, 0.12, f'{mu:.2f}', ha='center', va='bottom', fontsize=FS - 0.5, color=MM)
    b.axhline(0, color='k', lw=0.5); b.set_xticks([0, 1]); b.set_xticklabels(['water', 'wet octanol'], fontsize=FS); b.tick_params(axis='x', length=0)
    b.tick_params(axis='y', labelsize=FS - 0.5)
    b.set_ylim(-7.0, 0.8); b.set_xlim(-0.55, 1.55); b.set_ylabel(r'$\Delta G_\mathrm{solv}$ of methanol (kcal mol$^{-1}$)', fontsize=FS)
    leg = b.legend(handles=[Rectangle((0, 0), 1, 1, fc=ML), Rectangle((0, 0), 1, 1, fc=MM), plt.Line2D([], [], marker='o', mfc='w', mec='k', ls='', ms=3)],
                   labels=[f'ML/MM/MM ({n} frame' + ('s' if n > 1 else '') + ')', 'TIP3P/CGenFF (mean $\\pm$ SE, replicas)', 'individual frames'],
                   loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=FS - 0.5, handlelength=1.0, columnspacing=1.0,
                   handletextpad=0.4, labelcolor=[ML, MM, 'k'])
    c = fig.add_subplot(g[1]); letter(c, 'b', x=-0.15, y=1.0)
    C = load('kowlj_c_logKow.csv'); lk = np.array([PF[str(f)]['logKow'] for f in fr])
    ml_v = lk.mean(); ml_se = lk.std(ddof=1) / np.sqrt(n) if n > 1 else float(PF[str(fr[0])]['logKow_err_stat'])
    ml_h = float(np.mean([PF[str(f)]['logKow_err_hyst'] for f in fr]))
    for x, (v, se, hy, col_) in enumerate(((ml_v, ml_se, ml_h, ML), (float(C[1]['logKow']), float(C[1]['err_stat']), None, MM))):
        c.bar(x, v, 0.6, color=col_); c.errorbar(x, v, se, color='k', lw=1.8, capsize=0, zorder=4)
        if hy is not None: c.errorbar(x, v, hy, color='k', lw=0.7, capsize=2.5, zorder=4)
        c.text(x, 0.05, f'{v:.2f}', ha='center', va='bottom', fontsize=FS - 0.5, color=col_)
    if n > 1: c.plot([0] * n, lk, 'o', color='w', ms=3, mec='k', mew=0.5, zorder=5)
    c.axhline(-0.824, color=K, lw=0.9); c.axhline(0, color='k', lw=0.5)
    c.set_xticks([0, 1]); c.set_xticklabels(['ML/MM/MM', 'TIP3P/CGenFF'], fontsize=FS); c.tick_params(axis='x', length=0)
    for t_, col_ in zip(c.get_xticklabels(), (ML, MM)): t_.set_color(col_)
    c.tick_params(axis='y', labelsize=FS - 0.5)
    c.set_xlim(-0.5, 2.0); c.set_ylim(-1.85, 0.3); c.set_ylabel(r'$\log K_\mathrm{ow}$ (methanol)', labelpad=1, fontsize=FS)
    c.text(1.97, -0.80, 'experiment\n$-$0.82', ha='right', va='bottom', fontsize=FS - 0.5, color=K, linespacing=1.0)
    c.legend(handles=[plt.Line2D([], [], color='k', lw=1.8), plt.Line2D([], [], color='k', lw=0.7, marker='_', ms=4)],
             labels=['SE over frames' if n > 1 else 'statistical error', 'half fwd/rev hysteresis (mean)'], loc='upper center',
             bbox_to_anchor=(0.5, -0.12), ncol=1, fontsize=FS - 0.5, handlelength=1.4, columnspacing=1.0)
    print(f'fig07: n frames {n}, logKow {ml_v:.3f} +- {ml_se:.3f} (hyst {ml_h:.2f})')
    save(fig, 'fig07_kow_lj')


def fig_si_lj():
    fig = plt.figure(figsize=(7, 2.9))
    g = GridSpec(1, 2, figure=fig, left=0.09, right=0.98, top=0.90, bottom=0.30, wspace=0.38)
    # ---- (d) DCM dHvap(T)
    ax = fig.add_subplot(g[0, 0]); letter(ax, 'a', x=-0.12)
    D = load('kowlj_d_dcm_dHvap_T.csv')
    T = np.array([float(r['T_K']) for r in D]); st = np.array([float(r['dHvap_stock']) for r in D]) * KJ2KCAL
    ft = np.array([float(r['dHvap_fit']) for r in D]) * KJ2KCAL; tg = np.array([float(r['dHvap_target']) for r in D]) * KJ2KCAL
    rm_s = np.sqrt(np.mean((st - tg) ** 2)); rm_f = np.sqrt(np.mean((ft - tg) ** 2))
    print(f'RMSE vs target (kcal/mol): stock {rm_s:.3f}  fit {rm_f:.4f}  (manuscript 0.39 / 0.011)')
    o = np.argsort(T)
    ax.plot(T[o], tg[o], '-', color=K, lw=1.0, label='target')
    SE = {round(float(r['T_K']), 1): float(r['se_stock_kcal']) for r in load('kowlj_d_dcm_dHvap_T_se.csv')}
    se = np.array([SE[round(t, 1)] for t in T])
    ax.fill_between(T[o], (st - se)[o], (st + se)[o], color=ML, alpha=0.25, lw=0)
    ax.errorbar(T[o], st[o], yerr=se[o], fmt='none', ecolor=ML, elinewidth=0.8, capsize=1.5)
    ax.plot(T[o], st[o], 'o--', color=ML, mfc='w', ms=3.5, lw=0.9, label=r'stock ($\lambda_\epsilon$ = 1) $\pm$ SE')
    ax.plot(T[o], ft[o], 's-.', color=LAM, ms=3, lw=0.9, label=r'fit ($\lambda_\epsilon$ = 1.142)')
    ax.set_xlim(255, 348); ax.set_xticks([260, 280, 300, 320, 340])
    ax.set_xlabel('T (K)'); ax.set_ylabel(r'$\Delta H_\mathrm{vap}$ (kcal mol$^{-1}$)')
    ax.text(0.03, 0.04, f'RMSE vs target\nstock {rm_s:.2f} kcal mol$^{{-1}}$\nfit {rm_f:.3f} kcal mol$^{{-1}}$\n'
            'fit at the 1 ns NVT density\n(1.290 g cm$^{-3}$)', transform=ax.transAxes, ha='left', va='bottom', fontsize=6)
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
    fig7(); fig_si_lj()
