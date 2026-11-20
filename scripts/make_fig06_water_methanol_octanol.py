"""Fig. 6 (water/methanol/octanol) and Fig. 7 (log Kow + LJ) from data/figdata/mwo_kow_lj/.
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
RENDER_ANGSTROM_PER_PX = 1 / 58.0  # inset: ESTIMATED from longest projected C-C bonds (1.53 A ~ 88-90 px); full box would be 1/21.4


def load(f):
    return list(csv.DictReader(l for l in open(FD + f) if not l.startswith('#')))


def letter(ax, s, x=-0.2, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='right')


def save(fig, n):
    fig.canvas.draw(); ov = find_overlapping_text(fig); print(n, 'text overlaps:', ov)
    fig.savefig(OUT + n + '.pdf'); plt.close(fig)


# =====================================================================  FIG 6
def fig6():
    fig = plt.figure(figsize=(7, 5.9))
    g = GridSpec(2, 3, figure=fig, left=0.085, right=0.925, top=0.86, bottom=0.07, hspace=0.78, wspace=0.62)
    # ---- (a) schedule
    ax = fig.add_subplot(g[0, 0]); letter(ax, 'a')
    S = load('mwo_a_schedule_v2.csv')
    i = np.array([int(r['state_index']) for r in S])
    for key, c, lab, lw, mk, ms in (('lambda_ML', ML, r'$\lambda_\mathrm{ML}$', 3.0, 'o', 0),
                                    ('lambda_elec', EL, r'$\lambda_\mathrm{elec}$', 1.8, 's', 0),
                                    ('lambda_vdW', VW, r'$\lambda_\mathrm{vdW}$', 0.8, '^', 2.2)):
        y = np.array([float(r[key]) for r in S])
        ax.plot(i, y, color=c, lw=lw, marker=mk, ms=ms, label=lab, solid_capstyle='butt')
    ax.set_xlabel('state index'); ax.set_ylabel(r'coupling parameter $\lambda$')
    ax.set_xlim(-1, 32); ax.set_ylim(-0.1, 1.12); ax.set_xticks([0, 5, 9, 15, 20, 25, 31])
    # the middle bracket is only four states wide; its label sits on a second row so it does not run into the neighbours
    stg = [('S1 · 6', -0.4, 5.4, 1.02), ('elec · 4', 5.6, 9.4, 1.18), ('vdW · 22', 9.6, 31.4, 1.02)]
    for k, (lab, x0, x1, yb) in enumerate(stg):
        ax.annotate('', xy=(x1, yb), xytext=(x0, yb), xycoords=('data', 'axes fraction'),
                    textcoords=('data', 'axes fraction'), annotation_clip=False,
                    arrowprops=dict(arrowstyle='-', lw=0.8, color='k', shrinkA=0, shrinkB=0))
        for xx in (x0, x1):
            ax.plot([xx, xx], [yb - 0.025, yb], transform=ax.get_xaxis_transform(), color='k', lw=0.8, clip_on=False)
        ax.text((x0 + x1) / 2, yb + 0.015, lab, transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                fontsize=6)
    ax.set_ylim(-0.1, 1.1)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, columnspacing=0.8, handlelength=1.4)
    # ---- (b) dG_solv bars
    ax = fig.add_subplot(g[0, 1]); letter(ax, 'b')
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
            ax.text(x, 0.25, f'{v:.2f}' + (r'$^\dagger$' if dag else ''), ha='center', va='bottom', fontsize=5.8,
                    rotation=90)
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['water', 'methanol']); ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-9.6, 2.8); ax.set_ylabel(r'$\Delta G_\mathrm{solv}$ (kcal mol$^{-1}$)')
    ax.tick_params(axis='x', length=0)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, columnspacing=0.8, handlelength=1.0)
    # ---- (c) mixing
    ax = fig.add_subplot(g[0, 2]); letter(ax, 'c')
    A = load('mwo_c_mixing_At.csv')
    runs = collections.OrderedDict()
    for r in A:
        runs.setdefault((r['run'], r['model_label'], r['end_status']), []).append((float(r['t_ps']), float(r['A'])))
    models = [('classical TIP4P/2005+OPLS', 'classical', MM, '-'),
              ('ML/MM original student', 'ML/MM original', ML, '-'),
              ('ML/MM guard fine-tune', 'ML/MM guard', ML, (0, (3, 1.2)))]
    grid = np.arange(0, 1501, 2.0)
    notes = []; lines = []
    for mi, (lab, short, c, ls) in enumerate(models):
        ys = []; tc = []; fin = []; ncr = 0; nr = 0
        for (run, ml, st), d in runs.items():
            if ml != lab: continue
            d = np.array(sorted(d)); nr += 1
            ax.plot(d[:, 0], d[:, 1], color=c, lw=figstyle.REP_LW, alpha=figstyle.REP_ALPHA, ls=ls)
            y = np.interp(grid, d[:, 0], d[:, 1], right=np.nan); y[grid > d[-1, 0]] = np.nan; ys.append(y)
            if st == 'crashed_at_end':
                ncr += 1; ax.plot(d[-1, 0], d[-1, 1], 'x', color=c, ms=3.5, mew=0.9)
            fin.append(d[-1, 1])
            below = np.where(d[:, 1] < 0.5)[0]
            if len(below): tc.append(d[below[0], 0])
        ys = np.array(ys); n_alive = np.sum(~np.isnan(ys), 0); mean = np.nanmean(np.where(n_alive >= 2, ys, np.nan), 0)
        ysm = np.where(n_alive >= 3, ys, np.nan); se = np.nanstd(ysm, 0, ddof=1) / np.sqrt(np.maximum(n_alive, 1))   # SE over runs still alive at t (n_alive >= 3)
        sd = np.nanstd(ysm, 0, ddof=1)
        ax.fill_between(grid, mean - sd, mean + sd, where=n_alive >= 3, color=c, alpha=figstyle.SD_ALPHA, lw=0)   # repeats convention: light +-1 SD between runs
        ax.fill_between(grid, mean - se, mean + se, where=n_alive >= 3, color=c, alpha=figstyle.SE_ALPHA, lw=0)   # darker +-SE of the mean
        print(f'  fig6c {short}: n runs {nr}, n alive at 0/500/1000/1500 ps = {[int(n_alive[int(t/2)]) for t in (0,500,1000,1500)]}')
        lines.append(ax.plot(grid, mean, color=c, lw=1.5, ls=ls)[0])
        notes.append((short, c, tc, nr, np.mean(fin), ncr))
    ax.axhline(0.5, color='0.6', lw=0.5, ls=':')
    ax.set_xlabel('t (ps)'); ax.set_ylabel('mixing order parameter $A$'); ax.set_xlim(0, 1500); ax.set_ylim(0, 0.66)
    for k, (short, c, tc, nr, fm, ncr) in enumerate(notes):
        t = (f'$t_{{A=0.5}}$ = {np.median(tc):.0f} ps ({len(tc)}/{nr})' if len(tc) else
             f'final $A$ = {fm:.2f}')
        t += f'; {ncr} crashed' if ncr else ''
        lines[k].set_label(f'{short}: {t}'.replace('ML/MM original','ML/MM orig.').replace('ML/MM guard','ML/MM guard').replace('; ',', '))
    ax.plot([], [], 'x', color='0.3', ms=3.5, mew=0.9, label='run ended early')
    ax.fill_between([], [], [], color='0.35', alpha=figstyle.SD_ALPHA + 0.08, lw=0, label='$\\pm$1 SD / $\\pm$SE between runs (light/dark)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.27), ncol=1, handlelength=1.6, fontsize=5.6, bbox_transform=ax.transAxes, borderaxespad=0)
    # ---- (d) scheme
    ax = fig.add_subplot(g[1, 0]); letter(ax, 'd')
    rend = sorted(glob.glob(DATA + 'renders/*octanol*inset*.png')) or sorted(glob.glob(DATA + 'renders/*octanol*.png'))
    if rend:
        img = plt.imread(rend[-1])
        if img.shape[2] == 4:  # composite transparent background on white
            a_ = img[..., 3:4]; img = img[..., :3] * a_ + (1 - a_)
        ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        if RENDER_ANGSTROM_PER_PX:
            L = 5.0 / RENDER_ANGSTROM_PER_PX; h, wd = img.shape[:2]
            x0 = wd * 0.05; y0 = h * 0.95
            ax.plot([x0, x0 + L], [y0, y0], color='k', lw=2, solid_capstyle='butt')
            ax.text(x0 + L / 2, y0 - h * 0.015, '5 Å', ha='center', va='bottom', fontsize=6.5)
    else:
        ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-8.4, 16.5); ax.set_ylim(-9.2, 8.4)
        ax.add_patch(Circle((0, 0), 8.0, fc=ROLE['panel_fill2'], ec='k', lw=0.6))
        ax.add_patch(Circle((0, 0), 6.0, fc=ROLE['snapshot_ml'], ec='k', lw=0.6))
        ax.add_patch(Circle((0, 0), 4.5, fc=ML, ec='k', lw=0.6, alpha=0.9))
        ax.add_patch(Circle((0, 0), 0.6, fc='w', ec='k', lw=0.5))
        for (rx, ry, ty, t) in ((3.2, 3.2, 5.2, 'ML  (< 4.5 \u00c5)'), (4.24, 4.24, 1.2, 'switched\n(4.5\u20136 \u00c5)'),
                                (5.66, -5.66, -4.0, 'classical MM\n(> 6 \u00c5)')):
            if ty == 5.2: rx, ry = 3.0, 2.5
            if ty == 1.2: rx, ry = 5.4, 0.0
            ax.plot([rx, 9.2], [ry, ty], color='k', lw=0.5); ax.plot(rx, ry, 'o', color='k', ms=1.5)
            ax.text(9.5, ty, t, fontsize=6, va='center')
        ax.plot([-8, -3], [-8.8, -8.8], color='k', lw=2, solid_capstyle='butt')
        ax.text(-5.5, -8.5, '5 \u00c5', ha='center', va='bottom', fontsize=6)
    # ---- (e) thermodynamic cycle
    ax = fig.add_subplot(g[1, 1]); letter(ax, 'e'); ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    def box(x, y, t):
        ax.text(x, y, t, ha='center', va='center', fontsize=6.5,
                bbox=dict(boxstyle='round,pad=0.35', fc='w', ec='k', lw=0.6))
    box(5, 9.0, 'solute, decoupled\n(gas-like)')
    box(1.5, 3.7, 'solute in\nwater'); box(8.5, 3.7, 'solute in\nwet octanol')
    def arr(p, q, c, **kw):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, lw=1.0, color=c,
                                     shrinkA=2, shrinkB=2, **kw))
    arr((4.1, 8.0), (2.0, 4.9), ML); arr((5.9, 8.0), (8.0, 4.9), ML)
    arr((3.35, 3.7), (6.65, 3.7), K)
    ax.text(2.4, 6.5, r'$\Delta G_\mathrm{w}$ = $-$6.00' + '\nML$\\to$elec$\\to$vdW\n32 states', ha='right', va='center',
            fontsize=6.3, color=ML)
    ax.text(7.6, 6.5, r'$\Delta G_\mathrm{o}$ = $-$4.57' + '\nML$\\to$elec$\\to$vdW\n32 states', ha='left', va='center',
            fontsize=6.3, color=ML)
    ax.text(5, 4.05, 'transfer', ha='center', fontsize=6.3)
    ax.text(5, 1.5, r'$\log K_\mathrm{ow}=\dfrac{\Delta G_\mathrm{w}-\Delta G_\mathrm{o}}{2.303\,RT}$',
            ha='center', va='center', fontsize=8)
    ax.text(5, 0.1, r'$2.303RT$ = 1.337 kcal mol$^{-1}$ (292.15 K); frame 0: $-$1.07', ha='center', va='center', fontsize=6)
    # ---- (f) overlap
    ax = fig.add_subplot(g[1, 2]); letter(ax, 'f')
    M = np.full((32, 32), np.nan)
    for r in load('mwo_f_overlap_water_fwd.csv'):
        if r['overlap'] != '': M[int(r['state_i']), int(r['state_j'])] = float(r['overlap'])
    cm = plt.get_cmap('caramel').copy(); cm.set_bad(ROLE['panel_fill'])
    im = ax.imshow(M, cmap=cm, vmin=0, vmax=0.5, origin='upper', interpolation='nearest')
    adj = np.array([M[k, k + 1] for k in range(31)]); km = int(np.nanargmin(adj))
    ax.add_patch(Rectangle((-0.5, -0.5), 6, 6, fill=False, ec=ML if False else K, lw=0.8))
    ax.add_patch(Rectangle((4.5, 4.5), 27, 27, fill=False, ec=K, lw=0.8))
    for (a_, b_) in ((km, km + 1), (km + 1, km)):
        ax.add_patch(Rectangle((b_ - 0.5, a_ - 0.5), 1, 1, fill=False, ec=MM, lw=1.1))
    ax.annotate(f'min adjacent\n{adj[km]:.3f}\n(states {km}, {km+1})', xy=(km - 0.5, km + 1), xytext=(13, 27.5),
                fontsize=6, color=MM, ha='center', arrowprops=dict(arrowstyle='-', color=MM, lw=0.6))
    ax.text(2.5, 8.2, 'S1', ha='center', va='center', fontsize=6)
    ax.text(22, 12, 'S2', ha='center', va='center', fontsize=6)
    ax.set_xlabel('state $j$'); ax.set_ylabel('state $i$')
    ax.set_xticks([0, 5, 10, 15, 20, 25, 31]); ax.set_yticks([0, 5, 10, 15, 20, 25, 31])
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, shrink=0.85); cb.set_label('MBAR overlap'); cb.outline.set_linewidth(0.4)
    save(fig, 'fig06_water_methanol_octanol')


# =====================================================================  FIG 7
def fig7():
    fig = plt.figure(figsize=(7, 5.9))
    g = GridSpec(2, 6, figure=fig, left=0.085, right=0.985, top=0.95, bottom=0.13, hspace=0.95, wspace=1.2)
    F0 = load('kowlj_ab_chains_frame0.csv'); DM = load('kowlj_ab_classical_replicas.csv')
    dummy = load('kowlj_ab_chains_frames1to4_dummy.csv')
    # real frames from json (frame 0 always; more if complete)
    js = json.load(open(DATA + 'training/octanol/freeenergy/mlmm_chain/ft3sol_100/kow_results_multiframe.json'))
    real_frames = sorted(int(k) for k in js['frames_complete'])
    CL = load('kowlj_ab_classical_replicas.csv')
    boxes = [('water40', 'water', 'a'), ('wetoct40', 'wet octanol', 'b')]
    axs = []
    for bi, (box, title, let) in enumerate(boxes):
        ax = fig.add_subplot(g[0, 2 * bi:2 * bi + 2], sharey=axs[0] if axs else None); axs.append(ax); letter(ax, let)
        leg_ = 'water' if bi == 0 else 'wetoct'
        cv = np.array([float(r['dG_MBAR']) for r in CL if r['leg'] == leg_]); mu = cv.mean(); se = cv.std(ddof=1) / np.sqrt(len(cv))
        ax.axhspan(mu - se, mu + se, color=MM, alpha=0.25, lw=0)
        ax.axhline(mu, color=MM, lw=0.8)
        ax.text(0.03, 0.96, f'{title}; classical {mu:.2f}$\\pm${se:.2f}', color='k', fontsize=6.3,
                transform=ax.transAxes, ha='left', va='top')
        for fr in range(5):
            for di, d in enumerate(('fwd', 'rev')):
                x = 2 * fr + di
                if fr in real_frames:
                    r = [q for q in F0 if int(q['frame']) == fr and q['box'] == box and q['direction'] == d][0]
                    m, e, bar, ti, real = float(r['dG_MBAR']), float(r['dG_MBAR_err']), float(r['dG_BAR']), float(r['dG_TI_cubic']), True
                else:
                    r = [q for q in dummy if int(q['frame']) == fr and q['box'] == box and q['direction'] == d][0]
                    m, e, bar, ti, real = float(r['dG_MBAR']), float(r['dG_MBAR_err']), float(r['dG_BAR']), float(r['dG_TI_cubic']), False
                c = ML if real else '0.55'
                ax.errorbar(x, m, e, fmt='o', color=c, ms=3.8, mfc=c if real else 'w', mew=0.8, lw=0.8, capsize=1.5, zorder=3)
                ax.plot(x + 0.2, bar, 'D', color=c, ms=2, zorder=3); ax.plot(x - 0.2, ti, '+', color=c, ms=3.2, mew=0.8, zorder=3)
        ax.axvspan(1.5, 9.6, color='0.5', alpha=0.08, lw=0)
        ax.text(5.5, 0.04, 'DUMMY (frames 1–4)', transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                color='0.35', fontsize=6.3, weight='bold')
        ax.set_xticks(range(10)); ax.set_xticklabels(['f', 'r'] * 5)
        for fr in range(5):
            ax.text(2 * fr + 0.5, -0.1, f'{fr}', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=6.5)
        ax.set_xlim(-0.7, 9.7); ax.set_ylim(-7.4, -1.9)
        ax.set_xlabel('frame', labelpad=9)
        ax.set_ylabel(r'$\Delta G_\mathrm{solv}$ (kcal mol$^{-1}$)' if bi == 0 else '')
        if bi == 1: ax.tick_params(labelleft=False)
    h = [plt.Line2D([], [], marker='o', color=ML, ls='', ms=3.8, label='MBAR $\\pm$ err'),
         plt.Line2D([], [], marker='D', color=ML, ls='', ms=2, label='BAR'),
         plt.Line2D([], [], marker='+', color=ML, ls='', ms=3.2, mew=0.8, label='TI'),
         plt.Line2D([], [], marker='o', color='0.55', mfc='w', ls='', ms=3.8, label='dummy'),
         Rectangle((0, 0), 1, 1, fc=MM, alpha=0.25, ec=MM, lw=0.8, label='classical mean $\\pm$ SE')]
    axs[1].legend(handles=h, loc='upper center', bbox_to_anchor=(-0.1, -0.33), ncol=3, columnspacing=1.0, handletextpad=0.3, title='f = forward, r = reverse chain', title_fontsize=6.3)
    # ---- (c) log Kow
    ax = fig.add_subplot(g[0, 4:6]); letter(ax, 'c')
    C = load('kowlj_c_logKow.csv')
    ml, cl, e1, e2 = C[0], C[1], C[2], C[3]
    for x, r, c in ((0, ml, ML), (1, cl, MM)):
        v = float(r['logKow']); ax.bar(x, v, 0.6, color=c)
        s = float(r['err_stat']); ax.errorbar(x, v, s, color='k', lw=1.8, capsize=0, zorder=4)
        if r['err_hyst'] != '':
            hh = float(r['err_hyst']); ax.errorbar(x, v, hh, color='k', lw=0.7, capsize=2.5, zorder=4)
        ax.text(x, 0.05, f'{v:.2f}', ha='center', va='bottom', fontsize=6.5)
    ax.axhline(-0.824, color=K, lw=0.9, label='experiment, 292 K ($-$0.82)')
    ax.axhline(-0.77, color=K, lw=0.9, ls='--', label='Hansch–Leo, 298 K ($-$0.77)')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['ML/MM/MM\n(frame 0 only)', 'TIP3P/\nCGenFF'])
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(-1.85, 0.3); ax.tick_params(axis='x', length=0)
    ax.set_ylabel(r'$\log K_\mathrm{ow}$ (methanol)', labelpad=1)
    ax.plot([], [], color='k', lw=1.8, label='statistical error (classical: SE)')
    ax.plot([], [], color='k', lw=0.7, marker='_', ms=4, label='half fwd/rev hysteresis')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1, handlelength=1.8, fontsize=5.8)
    # ---- (d) DCM dHvap(T)
    ax = fig.add_subplot(g[1, 0:3]); letter(ax, 'd', x=-0.11)
    D = load('kowlj_d_dcm_dHvap_T.csv')
    T = np.array([float(r['T_K']) for r in D]); st = np.array([float(r['dHvap_stock']) for r in D]) * KJ2KCAL
    ft = np.array([float(r['dHvap_fit']) for r in D]) * KJ2KCAL; tg = np.array([float(r['dHvap_target']) for r in D]) * KJ2KCAL
    rm_s = np.sqrt(np.mean((st - tg) ** 2)); rm_f = np.sqrt(np.mean((ft - tg) ** 2))
    print(f'RMSE vs target (kcal/mol): stock {rm_s:.3f}  fit {rm_f:.4f}  (manuscript 0.41 / 0.012)')
    o = np.argsort(T)
    ax.plot(T[o], tg[o], '-', color=K, lw=1.0, label='target')
    ax.plot(T[o], st[o], 'o--', color=ML, mfc='w', ms=3.5, lw=0.9, label=r'stock ($\lambda_\epsilon$ = 1)')
    ax.plot(T[o], ft[o], 's-.', color=LAM, ms=3, lw=0.9, label=r'fit ($\lambda_\epsilon$ = 1.151)')
    ax.set_xlabel('T (K)'); ax.set_ylabel(r'$\Delta H_\mathrm{vap}$ (kcal mol$^{-1}$)')
    ax.text(0.03, 0.04, 'RMSE vs target\nstock 0.41 kcal mol$^{-1}$\nfit 0.012 kcal mol$^{-1}$\n'
            'fit at as-simulated volume', transform=ax.transAxes, ha='left', va='bottom', fontsize=6)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=3, columnspacing=1.2)
    # ---- (e) B2 vs lambda
    ax = fig.add_subplot(g[1, 3:6]); letter(ax, 'e')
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
                ax.text(1.415, float(r['B2_300K_cm3mol']) + (14 if up or 'LS2006' in r['label'] else -14), f"{lab} {r['label'].split()[1]}: {float(r['B2_300K_cm3mol']):.0f}", ha='right', va='bottom' if (up or 'LS2006' in r['label']) else 'top', fontsize=5.6)
    ax.set_xlim(0.75, 1.42); ax.set_ylim(-2150, -300)
    ax.set_xlabel(r'$\lambda_\epsilon$ (LJ well-depth scale)'); ax.set_ylabel(r'$B_2$(300 K) (cm$^3$ mol$^{-1}$)')
    ax.plot([], [], 'o', color=ML, mfc='w', ms=4, label='stock ($\\lambda_\\epsilon$ = 1)')
    ax.plot([], [], 'o', color=LAM, ms=4, label='tuned')
    ax.plot([], [], '-', color=K, lw=0.8, label='experiment (NH1970)')
    ax.plot([], [], ':', color=K, lw=0.8, label='acetone EOS (LS2006)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2, columnspacing=1.0, handletextpad=0.3)
    save(fig, 'fig07_kow_lj')


if __name__ == '__main__':
    fig6()   # fig07_kow_lj is produced by make_fig07_simple.py (this script's fig7() is superseded and stale)
    print('fig06_water_methanol_octanol ok')
