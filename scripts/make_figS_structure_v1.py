"""SI Fig. si:fig:structure, v1: structure of the NVT liquids from the final RI-MP2 ML/MM models vs full CGenFF.
(a-f) COM and site RDFs of DCM and acetone, (g-l) dipolar orientation of acetone.  Reads ONLY data/figdata/v1_figS_structure/
(cut by extract/v1/figS_structure_build_figdata.py).  Output: out/figS_structure_v1.pdf."""
import csv, os, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO))
from figstyle import ROLE, find_overlapping_text, apply_plot_style, apply_palette
import figstyle as _fst
apply_plot_style("nature"); apply_palette()
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.frameon': False, 'pdf.fonttype': 42})
_fst.apply_scientific()
ML, MM = ROLE['mlmm'], ROLE['cgenff']
FD = REPO / 'data/figdata/v1_figS_structure'
def load(n): return list(csv.DictReader(l for l in open(FD / n) if not l.startswith('#')))
RDF = {}
for r in load('rdf.csv'): RDF.setdefault((r['model'], r['pair']), []).append((float(r['r_A']), float(r['g']), float(r['se'])))
RDF = {k: np.array(v).T for k, v in RDF.items()}
OC = {}
for r in load('orient_curves.csv'): OC.setdefault(r['model'], []).append({k: float(v) if k != 'model' else v for k, v in r.items()})
OC = {m: {k: np.array([x[k] for x in v]) for k in v[0] if k != 'model'} for m, v in OC.items()}
BARS = load('orient_bars.csv'); BOX = {r['model']: r for r in load('orient_box.csv')}
fig, axs = plt.subplots(4, 3, figsize=(7.0, 8.0)); fig.subplots_adjust(left=0.075, right=0.985, top=0.965, bottom=0.05, wspace=0.34, hspace=0.46)
ax = axs.ravel()
def letter(a, k): a.set_title(f'({"abcdefghijkl"[k]})', loc='left', fontsize=8, fontweight='bold', pad=3, x=-0.02)
def rdf(a, pair, ls=('-', '--')):
    for t, c, l in (('mlmm', ML, ls[0]), ('cgenff', MM, ls[1])):
        r, g, e = RDF[(t, pair)]; m = r <= 15.0
        a.plot(r[m], g[m], color=c, ls=l, lw=1.0); a.fill_between(r[m], (g - e)[m], (g + e)[m], color=c, alpha=0.3, lw=0)
P = [(0, [('DCM_com', '-', '--', None)], 'DCM, centre of mass', (2, 15)), (1, [('DCM_CC', '-', '--', ('C$\\cdots$C', 6.0, 1.52, 'left')), ('DCM_ClCl', '-', '--', ('Cl$\\cdots$Cl', 2.15, 1.55, 'left'))], 'DCM', (2, 12)),
     (2, [('DCM_HCl', '-', '--', ('H$\\cdots$Cl', 6.5, 1.13, 'left'))], 'DCM', (2, 12)), (3, [('ACO_com', '-', '--', None)], 'acetone, centre of mass', (2, 15)),
     (4, [('ACO_CC', '-', '--', ('C(O)$\\cdots$C(O)', 6.4, 1.8, 'left')), ('ACO_OO', '-.', (0, (4, 1.5, 1, 1.5)), ('O$\\cdots$O (dash-dot)', 6.4, 1.45, 'left'))], 'acetone', (2, 12)),
     (5, [('ACO_OH', '-', '--', ('O$\\cdots$H(methyl)', 11.8, 0.55, 'right'))], 'acetone', (2, 12))]
for k, keys, tit, xl in P:
    a = ax[k]; letter(a, k); a.set_title(tit, fontsize=6.8, loc='right', pad=3, color='0.25')
    for pair, l1, l2, t in keys:
        rdf(a, pair, (l1, l2))
        if t: a.text(t[1], t[2], t[0], fontsize=6.3, ha=t[3], va='center')
    a.axhline(1, color='0.75', lw=0.5, zorder=0); a.set(xlim=xl, xlabel='$r$ (Å)', ylabel='$g(r)$')
ax[0].plot([], [], color=ML, label='ML/MM'); ax[0].plot([], [], color=MM, ls='--', label='CGenFF'); ax[0].legend(loc='lower right', fontsize=6.5)
spec = [(6, 'g1', r'$g_1(r)=\langle\cos\theta_{ij}\rangle$', (-0.3, 0.45), 0.0), (7, 'g2', r'$g_2(r)=\langle P_2(\cos\theta_{ij})\rangle$', (-0.1, 0.25), 0.0), (8, 'anti_frac', 'antiparallel fraction', (0.1, 0.45), 0.25), (9, 'GK', r'cumulative $G_\mathrm{K}(r)$', (-1.2, 2.2), 1.0)]
for k, key, yl, yr, base in spec:
    a = ax[k]; letter(a, k); a.set_title('acetone', fontsize=6.8, loc='right', pad=3, color='0.25')
    for tag, c, ls in (('mlmm', ML, '-'), ('cgenff', MM, '--')):
        rc = OC[tag]['r_A']; m = OC[tag][key]; e = OC[tag]['se_' + key]; a.fill_between(rc, m - e, m + e, color=c, alpha=0.3, lw=0); a.plot(rc, m, color=c, lw=1.0, ls=ls)
    a.axhline(base, color='0.5', lw=0.5, ls=':'); a.set(xlim=(3.6 if key != 'GK' else 0, 15), ylim=yr, xlabel='$r$ (Å)', ylabel=yl)
a = ax[10]; letter(a, 10); a.set_title('acetone', fontsize=6.8, loc='right', pad=3, color='0.25'); x = 0; tick = []
for kind in ('anti', 'par'):
    for r1 in (6.0, 7.4):
        for d, (tag, c) in enumerate((('mlmm', ML), ('cgenff', MM))):
            b = [r for r in BARS if r['model'] == tag and r['kind'] == kind and float(r['rcut_A']) == r1][0]
            a.bar(x + d * 0.38, float(b['frac']), 0.36, color=c); a.errorbar(x + d * 0.38, float(b['frac']), float(b['se']), color='k', lw=0.8)
        tick.append((x + 0.19, f'{r1:.1f} Å')); x += 1
    x += 0.35
a.axhline(0.25, color='0.4', lw=0.7, ls=':'); a.set_xticks([t[0] for t in tick]); a.set_xticklabels([t[1] for t in tick]); a.set_ylim(0, 0.40); a.set_ylabel('pair fraction, $r<$ cutoff'); a.tick_params(axis='x', length=0)
a.text(0.69, 0.375, 'antiparallel', ha='center', fontsize=6.5); a.text(3.04, 0.375, 'parallel', ha='center', fontsize=6.5)
a = ax[11]; letter(a, 11); a.set_title('acetone', fontsize=6.8, loc='right', pad=3, color='0.25')
for d, (tag, c) in enumerate((('mlmm', ML), ('cgenff', MM))):
    g, ge = float(BOX[tag]['GK']), float(BOX[tag]['se']); a.bar(d, g, 0.55, color=c); a.errorbar(d, g, ge, color='k', lw=1.0, capsize=2); a.text(d, g + ge + 0.05, f'{g:.2f}', ha='center', fontsize=6.5, color=c)
a.axhline(1, color='0.4', lw=0.7, ls=':'); a.set_xticks([0, 1]); a.set_xticklabels(['ML/MM', 'CGenFF']); a.tick_params(axis='x', length=0); a.set_xlim(-0.6, 1.6); a.set_ylim(0, 2.3); a.set_ylabel(r'$G_\mathrm{K}$ of the box')
for a in ax[:10]:
    x0, x1 = a.get_xlim(); y0, y1 = a.get_ylim(); a.set_xticks([t for t in a.get_xticks() if x0 <= t <= x1]); a.set_yticks([t for t in a.get_yticks() if y0 <= t <= y1])
os.makedirs(REPO / 'out', exist_ok=True); fig.savefig(REPO / 'out/figS_structure_v1.pdf'); print('figS_structure_v1 text overlaps:', find_overlapping_text(fig))
