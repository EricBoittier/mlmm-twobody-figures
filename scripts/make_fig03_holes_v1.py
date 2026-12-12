"""Fig. 3 (v1): spurious minima of the intermediate RI-MP2 models and their repair with bond-stretch / bead labels.
(a) DCM rigid C-H stretch on the held-out RI-MP2 scan (holescan_2026-12-02/final_dcm/stretch_test.json)
(b) acetone symmetric H-C-H bend on the held-out RI-MP2 bend-collapse geometries (extract/v1/compute/holes_data_v1.py)
(d) gas-phase DCM bead r_CH distributions, classical vs PIMD at 300 K, earlier (prod s1) vs final (32/1/2 s1) driver
(e) replicas with a dissociated hydrogen (centroid r_CH > 2 A)
(c) DMC monomer ZPE of the final DCM 32/1/2 s2 model vs harmonic
Data: data/figdata/v1_fig03/*.csv (cut by extract/v1/fig03_build_figdata.py; the PIMD trajectories are stored as the bead r_CH
densities on the figure's bin edges and per-replica maximum centroid r_CH).  Output: out/fig03_holes_v1.pdf (Fig. 3 of manuscript v1).
Run: python scripts/make_fig03_holes_v1.py"""
import csv
import sys, os, json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.gridspec import GridSpec
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from figstyle import apply_plot_style, find_overlapping_text, ROLE, apply_palette, repeats_band
import figstyle as _fst

OUT = str(REPO / 'out') + '/'
os.makedirs(OUT, exist_ok=True)
FD = REPO / 'data/figdata/v1_fig03'


def table(name):
    return list(csv.DictReader(open(FD / name)))


def columns(name):
    rows = table(name)
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
apply_plot_style('nature'); apply_palette()
plt.rcParams.update({'font.size': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.titlesize': 8, 'lines.linewidth': 1.0, 'pdf.fonttype': 42})
_fst.apply_scientific()
NEW, OLD, OLD2, REF = ROLE['mlmm'], ROLE['flag'], '0.55', ROLE['ref']     # final orange, earlier red / grey, RI-MP2 black
JULY = (1.013, 1.167)      # r_CH range of the July normal-mode training monomers (DCM)
SHADE = '0.90'


def lab(ax, s, title='', dx=-0.13):
    ax.text(dx, 1.03, s, transform=ax.transAxes, fontsize=8, fontweight='bold', ha='left', va='bottom')
    if title:
        ax.text(0.0, 1.03, title, transform=ax.transAxes, fontsize=7.5, ha='left', va='bottom')


OVL = REPO / 'figures/main/fig03_overlays'     # POV-Ray renders (extract/v1/compute/povray/render_fig03_overlays.py)


def overlay(ax, png, box, text=None, color='0.25'):
    """Place a transparent render in axes-fraction box (x0, y0, w, h); optional caption under it."""
    import matplotlib.image as mpimg
    ia = ax.inset_axes(box, zorder=6)
    ia.imshow(mpimg.imread(OVL / png), interpolation='lanczos'); ia.set_axis_off()
    if text:
        ax.text(box[0] + box[2] / 2, box[1] - 0.01, text, transform=ax.transAxes, ha='center', va='top', fontsize=6.5, color=color, zorder=7)


def band(ax, x, ys, c, label=None):
    Y = np.array(ys)
    for y in Y:
        ax.plot(x, y, color=c, lw=_fst.REP_LW, alpha=_fst.REP_ALPHA, zorder=3)
    m, s = Y.mean(0), Y.std(0, ddof=1)
    ax.fill_between(x, m - s, m + s, color=c, alpha=_fst.SD_ALPHA, lw=0, zorder=2)
    ax.plot(x, m, color=c, lw=1.4, zorder=4, label=label)


fig = plt.figure(figsize=(7.0, 5.0))
# right 0.980 (manuscript copy of 3 Dec 12:04: 0.985, which clips the last ZPE tick label '6600' of (c) at the canvas edge by 1.1 pt)
gs = GridSpec(2, 3, figure=fig, width_ratios=[1.0, 1.0, 0.62], height_ratios=[1, 1], left=0.075, right=0.980,
              top=0.955, bottom=0.085, wspace=0.42, hspace=0.42)

# ---------------- (a) DCM C-H stretch, held-out RI-MP2 scan
a = fig.add_subplot(gs[0, 0])
S = columns('stretch_CH.csv')
cur = {k: (S['r_A'], S[k], S['RI-MP2']) for k in S if k not in ('r_A', 'RI-MP2')}   # same layout as stretch_test.json curves['CH:0-2']
a.axvspan(*JULY, color=SHADE, lw=0, zorder=0)
fin = [k for k in cur if k.startswith('final')]
r = np.array(cur[fin[0]][0]); ref = np.array(cur[fin[0]][2])
band(a, r, [cur[k][1] for k in fin], NEW)
a.plot(r, cur['r1 s0'][1], color=OLD2, lw=1.0, ls='--', zorder=3)
a.plot(r, cur['old prod s1 (July)'][1], color=OLD, lw=1.2, zorder=3)
a.plot(r, ref, 'o', color=REF, ms=2.2, zorder=5)
a.set_xlim(0.85, 2.4); a.set_ylim(-14, 110); a.set_yticks([0, 20, 40, 60, 80, 100])
a.set_xlabel(r'$r_{\rm CH}$ (Å)', labelpad=1); a.set_ylabel(r'$\Delta E$ (kcal mol$^{-1}$)')
for x_, y_, t_, c_, ha_ in ((1.98, 100, 'RI-MP2', REF, 'right'), (1.98, 91, 'final models (6)', NEW, 'right'),
                           (1.80, -8.5, 'normal-mode model', OLD, 'center'), (2.38, 45, 'round-1 model', '0.35', 'right')):
    a.text(x_, y_, t_, color=c_, ha=ha_, va='center', fontsize=7)        # direct labels next to each curve
lab(a, '(a)', 'DCM, rigid C–H stretch')
overlay(a, 'dcm_eq.png', (0.02, 0.48, 0.19, 0.31), '1.09 Å')
overlay(a, 'dcm_well.png', (0.22, 0.48, 0.19, 0.29), '1.78 Å', OLD)
old = np.array(cur['old prod s1 (July)'][1]); i_b = np.argmax(old[(r > 1.2) & (r < 1.9)]); rb = r[(r > 1.2) & (r < 1.9)][i_b]
print(f'(a) prod s1 barrier {old[(r > 1.2) & (r < 1.9)][i_b]:.1f} kcal/mol at {rb:.2f} A; final MAE vs RI-MP2 (<100): ',
      [round(float(np.abs(np.array(cur[k][1]) - ref)[ref < 100].mean()), 3) for k in fin])

# ---------------- (b) acetone symmetric H-C-H bend, held-out RI-MP2 geometries
b = fig.add_subplot(gs[0, 1])
B_ = columns('aco_bend_HCHsym.csv')
B = {'theta': B_['theta_deg'], 'mp2': B_['RI-MP2']}
th = np.array(B['theta']); mods = {k: v for k, v in B_.items() if k not in ('theta_deg', 'RI-MP2')}
for k, v in mods.items():
    if k.startswith('prod_aco'):
        c_ = OLD; ls_ = '-' if 'l1t2' in k else '--'
        b.plot(th, v, color=c_, lw=0.9, ls=ls_, zorder=3)
band(b, th, [v for k, v in mods.items() if k.startswith('prod_final')], NEW)
b.plot(th, B['mp2'], 'o', color=REF, ms=2.2, zorder=5)
b.axhline(0, color='0.75', lw=0.5, zorder=0)
b.set_xlim(28, 112); b.set_ylim(-22, 100)
b.set_xlabel(r'H–C–H angle (°)', labelpad=1); b.set_ylabel(r'$\Delta E$ (kcal mol$^{-1}$)')
h = [Line2D([], [], color=OLD, lw=0.9), Line2D([], [], color=OLD, lw=0.9, ls='--')]
leg = b.legend(h, ['normal-mode models, smaller', 'normal-mode models, larger'], loc='upper right', frameon=False, handlelength=1.5,
               borderaxespad=0.2, labelspacing=0.25)
for t_, c_ in zip(leg.get_texts(), [OLD, OLD]):
    t_.set_color(c_)
lab(b, '(b)', 'acetone, methyl H–C–H bend')
overlay(b, 'aco_46.png', (0.43, 0.475, 0.25, 0.29), '46°')
overlay(b, 'aco_106.png', (0.72, 0.475, 0.25, 0.29), '106°')
print('(b) earlier minima:', {k.split('aco_')[1][:14]: round(min(v), 1) for k, v in mods.items() if k.startswith('prod_aco')},
      ' final MAE vs RI-MP2:', [round(float(np.mean(np.abs(np.array(v) - np.array(B['mp2'])))), 2) for k, v in mods.items() if k.startswith('prod_final')])

# ---------------- (e) DMC monomer ZPE (final DCM 32/1/2 s2)
e = fig.add_subplot(gs[0, 2])
ZP = table('dcm_zpe.csv')
Hm = {'zpe_harm_cm': [float(q['zpe_cm']) for q in ZP if q['kind'] == 'harmonic_model'][0]}
z = np.array([float(q['zpe_cm']) for q in ZP if q['kind'] == 'dmc']); se = np.array([float(q['se_cm']) for q in ZP if q['kind'] == 'dmc'])
y = np.arange(3)[::-1]
e.plot([6560.0], [y[0]], 's', mfc='none', mec=REF, ms=4.5)
e.plot([Hm['zpe_harm_cm']], [y[1]], 's', mfc='none', mec=NEW, ms=4.5)
jit = np.linspace(-0.18, 0.18, len(z))
e.errorbar(z, y[2] + jit, xerr=se, fmt='o', color=NEW, ms=2.6, elinewidth=0.7, capsize=0)
e.set_yticks(y); e.set_yticklabels(['RI-MP2\nharmonic', 'final model\nharmonic', 'final model\nDMC'])
e.set_ylim(-0.6, 2.6); e.set_xlim(6440, 6600); e.set_xticks([6450, 6525, 6600])
e.set_xlabel(r'ZPE (cm$^{-1}$)', labelpad=1); e.grid(axis='y', visible=False)
lab(e, '(c)', 'DCM monomer ZPE', dx=-0.50)
print(f'(e) DMC ZPE seeds {np.round(z, 1)} (SE {np.round(se, 1)}), mean {z.mean():.1f} +- {z.std(ddof=1):.1f}; model harmonic {Hm["zpe_harm_cm"]:.1f}; RI-MP2 harmonic 6560')

# ---------------- (c) bead r_CH distributions (gas phase, 300 K)
c = fig.add_subplot(gs[1, 0:2])
c.axvspan(*JULY, color=SHADE, lw=0, zorder=0)
edges = np.linspace(0.80, 1.80, 101); mid = 0.5 * (edges[1:] + edges[:-1])


DEN = columns('pimd_rch_density.csv')    # np.histogram(bead r_CH, edges, density=True), t >= 1000 fs
assert np.allclose(DEN['edge_lo_A'], edges[:-1]) and np.allclose(DEN['edge_hi_A'], edges[1:])
ST = {(q['tag'], q['kind']): (float(q['frac_above_1.167A']), float(q['max_rch_A'])) for q in table('pimd_rch_stats.csv')}
stats = {}
for tag, col_ in (('s1', OLD), ('f1', NEW)):
    for kind, ls_, lw_ in (('cls_H_300', '--', 1.0), ('pimd32_H_300', '-', 1.3)):
        hh = DEN[f'{tag}_{kind}']
        c.plot(mid, np.where(hh > 0, hh, np.nan), color=col_, ls=ls_, lw=lw_, zorder=3)
        stats[(tag, kind)] = ST[(tag, kind)]
c.axvline(rb, color=OLD, ls=':', lw=0.9, zorder=2)
c.text(rb - 0.012, 20, 'C–H barrier,\nnormal-mode model', color=OLD, fontsize=6.8, ha='right', va='top', rotation=90)
c.set_yscale('log'); c.set_ylim(1e-4, 30); c.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10]); c.set_xlim(0.8, 2.05)
c.set_xlabel(r'bead $r_{\rm CH}$ (Å)', labelpad=1); c.set_ylabel(r'probability density (Å$^{-1}$)')
h = [Line2D([], [], color=OLD, lw=1.3), Line2D([], [], color=NEW, lw=1.3), Line2D([], [], color='0.3', lw=1.3),
     Line2D([], [], color='0.3', lw=1.0, ls='--'), Patch(facecolor=SHADE, lw=0)]
c.legend(h, ['normal-mode model', 'final model', 'ring polymer ($P$ = 32)', 'classical', 'normal-mode training range'],
         loc='upper right', frameon=False, handlelength=1.8, borderaxespad=0.3, labelspacing=0.3)
lab(c, '(d)', 'DCM, gas phase, 300 K', dx=-0.065)
overlay(c, 'rp_nm.png', (0.70, 0.10, 0.13, 0.30), 'normal-mode', OLD)
overlay(c, 'rp_final.png', (0.85, 0.10, 0.13, 0.30), 'final', NEW)
print('(c) frac beyond July max, max r_CH:', {f'{k[0]} {k[1]}': (round(v[0] * 100, 2), round(v[1], 3)) for k, v in stats.items()})

# ---------------- (d) replicas with a dissociated hydrogen
dd = fig.add_subplot(gs[1, 2])


DIS = table('pimd_dissociation.csv')     # per replica: max centroid r_CH over t >= 1000 fs and both H


def broken(tag, kind):
    r_ = np.array([float(q['max_centroid_rch_A']) for q in DIS if q['tag'] == tag and q['kind'] == kind])
    return int((r_ > 2.0).sum()), len(r_)


runs = [('PIMD\n300 K', 'pimd32_H_300'), ('PIMD\n600 K', 'pimd16_H_600'), ('classical\n1000 K', 'cls_H_1000')]
yy = np.arange(len(runs))[::-1].astype(float)
for i, (nm, kind) in enumerate(runs):
    for tag, col_, dy in (('s1', OLD, 0.17), ('f1', NEW, -0.17)):
        n, N = broken(tag, kind)
        dd.barh(yy[i] + dy, n / N, height=0.30, color=col_, lw=0)
        dd.text(max(n / N, 0) + 0.03, yy[i] + dy, f'{n}/{N}', va='center', ha='left', fontsize=6.8, color=col_)
        print(f'(d) {tag} {kind}: {n}/{N} replicas with centroid r_CH > 2 A')
dd.set_yticks(yy); dd.set_yticklabels([r[0] for r in runs]); dd.set_xlim(0, 1.45); dd.set_xticks([0, 0.5, 1])
dd.set_ylim(-0.6, len(runs) - 0.4)
dd.set_xlabel('fraction of replicas', labelpad=1); dd.grid(axis='y', visible=False)
lab(dd, '(e)', 'H dissociation', dx=-0.50)
overlay(dd, 'rp_nm600.png', (0.50, 0.76, 0.40, 0.22))
dd.annotate('', xy=(0.80, yy[1] + 0.34), xytext=(0.80, yy[0] - 0.05), arrowprops=dict(arrowstyle='->', color=OLD, lw=0.8))   # snapshot belongs to the 600 K row

fig.savefig(OUT + 'fig03_holes_v1.pdf')
print('[fig03_holes_v1] overlapping text pairs:', find_overlapping_text(fig))
