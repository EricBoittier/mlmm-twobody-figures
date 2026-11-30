"""SI Fig. S2 (figS_structure): site RDFs of DCM and acetone (was figS07_site_rdfs) and orientational order of liquid acetone (was figS15_ir_ordering), with the former
text panel drawn as bars. Data: analysis/figure_uq_audit/data/rdf_blocks_{ml,cg}.npz; figdata/ir_redesign/ordering_frames_{mlmm,cgenff}.npz (statistics from make_fig07_ir)."""
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'scripts'))
sys.argv = [sys.argv[0]]
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import make_fig07_ir as IR
from figstyle import ROLE, find_overlapping_text
ML, MM, K = ROLE['mlmm'], ROLE['cgenff'], ROLE['ref']
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.frameon': False, 'pdf.fonttype': 42})
import figstyle as _fst; _fst.apply_scientific()
BL = {t: np.load(REPO / f'data/analysis/figure_uq_audit/data/rdf_blocks_{t}.npz') for t in ('ml', 'cg')}
o = IR.ordering_stats(); mse = IR.mse
fig, axs = plt.subplots(4, 3, figsize=(7.0, 8.0)); fig.subplots_adjust(left=0.075, right=0.985, top=0.965, bottom=0.05, wspace=0.34, hspace=0.46)
ax = axs.ravel()
def letter(a, k): a.set_title(f'({"abcdefghijkl"[k]})', loc='left', fontsize=8, fontweight='bold', pad=3, x=-0.02)
def rdf(a, mol, key, ls=('-', '--')):
    for t, c, l in (('ml', ML, ls[0]), ('cg', MM, ls[1])):
        r, g, e = (BL[t][f'{t}_{mol}_{q}'] for q in ('r', f'{key}_g', f'{key}_se')); a.plot(r, g, color=c, ls=l, lw=1.0); a.fill_between(r, g - e, g + e, color=c, alpha=0.3, lw=0)
P = [(0, 'DCM', [('com', '-', '--', None)], 'DCM, centre of mass', (2, 16)), (1, 'DCM', [('C-C', '-', '--', ('C$\\cdots$C', 6.0, 1.52, 'left')), ('Cl-Cl', '-', '--', ('Cl$\\cdots$Cl', 2.15, 1.55, 'left'))], 'DCM', (2, 12)),
     (2, 'DCM', [('H-Cl', '-', '--', ('H$\\cdots$Cl', 6.5, 1.13, 'left'))], 'DCM', (2, 12)), (3, 'ACO', [('com', '-', '--', None)], 'acetone, centre of mass', (2, 16)),
     (4, 'ACO', [('C(O)-C(O)', '-', '--', ('C(O)$\\cdots$C(O)', 6.4, 1.8, 'left')), ('O-O', '-.', (0, (4, 1.5, 1, 1.5)), ('O$\\cdots$O (dash-dot)', 6.4, 1.45, 'left'))], 'acetone', (2, 12)), (5, 'ACO', [('O-H(methyl)', '-', '--', ('O$\\cdots$H(methyl)', 11.8, 0.55, 'right'))], 'acetone', (2, 12))]
for k, mol, keys, tit, xl in P:
    a = ax[k]; letter(a, k); a.set_title(tit, fontsize=6.8, loc='right', pad=3, color='0.25')
    for key, l1, l2, t in keys:
        rdf(a, mol, key, (l1, l2))
        if t: a.text(t[1], t[2], t[0], fontsize=6.3, ha=t[3], va='center')
    a.axhline(1, color='0.75', lw=0.5, zorder=0); a.set(xlim=xl, xlabel='$r$ (Å)', ylabel='$g(r)$')
ax[0].plot([], [], color=ML, label='ML/MM'); ax[0].plot([], [], color=MM, ls='--', label='CGenFF'); ax[0].legend(loc='lower right', fontsize=6.5)
spec = [(6, 'g1', r'$g_1(r)=\langle\cos\theta_{ij}\rangle$', (-0.3, 0.45), 0.0), (7, 'g2', r'$g_2(r)=\langle P_2(\cos\theta_{ij})\rangle$', (-0.1, 0.25), 0.0), (8, 'anti_frac', 'antiparallel fraction', (0.1, 0.45), 0.25), (9, 'GK', r'cumulative $G_\mathrm{K}(r)$', (-1.2, 2.2), 1.0)]
for k, key, yl, yr, base in spec:
    a = ax[k]; letter(a, k); a.set_title('acetone', fontsize=6.8, loc='right', pad=3, color='0.25')
    for tag, c, ls in (('mlmm', ML, '-'), ('cgenff', MM, '--')):
        rc = o[tag]['rc']; m, e = mse(o[tag]['c'][key]); a.fill_between(rc, m - e, m + e, color=c, alpha=0.3, lw=0); a.plot(rc, m, color=c, lw=1.0, ls=ls)
    a.axhline(base, color='0.5', lw=0.5, ls=':'); a.set(xlim=(3.6 if key != 'GK' else 0, 15), ylim=yr, xlabel='$r$ (Å)', ylabel=yl)
# (k) pair fractions within the first shell: antiparallel (cos < -0.5) and parallel (cos > 0.5), random 0.25
a = ax[10]; letter(a, 10); a.set_title('acetone', fontsize=6.8, loc='right', pad=3, color='0.25'); x = 0; tick = []
for kind, hat, nm in (('anti', None, 'antiparallel'), ('par', None, 'parallel')):
    for r1 in (6.0, 7.4):
        for d, (tag, c) in enumerate((('mlmm', ML), ('cgenff', MM))):
            cu = o[tag]['c']; rc = o[tag]['rc']; j = np.argmin(abs(rc + 0.125 - r1)); f, fe = mse(cu[kind][:, j:j + 1] / cu['nnb'][:, j:j + 1]); n_, _ = mse(cu['nnb'][:, j:j + 1])
            a.bar(x + d * 0.38, f[0], 0.36, color=c); a.errorbar(x + d * 0.38, f[0], fe[0], color='k', lw=0.8); print(f'  (k) {nm} r<{r1} {tag}: {f[0]:.3f} +- {fe[0]:.4f}, n {n_[0]:.1f}')
        tick.append((x + 0.19, f'{r1:.1f} Å')); x += 1
    x += 0.35
a.axhline(0.25, color='0.4', lw=0.7, ls=':'); a.set_xticks([t[0] for t in tick]); a.set_xticklabels([t[1] for t in tick]); a.set_ylim(0, 0.40); a.set_ylabel('pair fraction, $r<$ cutoff'); a.tick_params(axis='x', length=0)
a.text(0.69, 0.375, 'antiparallel', ha='center', fontsize=6.5); a.text(3.04, 0.375, 'parallel', ha='center', fontsize=6.5)
# (l) Kirkwood factor of the whole box
a = ax[11]; letter(a, 11); a.set_title('acetone', fontsize=6.8, loc='right', pad=3, color='0.25')
for d, (tag, c, nm) in enumerate((('mlmm', ML, 'ML/MM'), ('cgenff', MM, 'CGenFF'))):
    g, ge = o[tag]['GKbox']; a.bar(d, g, 0.55, color=c); a.errorbar(d, g, ge, color='k', lw=1.0, capsize=2); a.text(d, g + ge + 0.05, f'{g:.2f}', ha='center', fontsize=6.5, color=c); print(f'  (l) {nm} box G_K {g:.3f} +- {ge:.3f}')
a.axhline(1, color='0.4', lw=0.7, ls=':'); a.set_xticks([0, 1]); a.set_xticklabels(['ML/MM', 'CGenFF']); a.tick_params(axis='x', length=0); a.set_xlim(-0.6, 1.6); a.set_ylim(0, 2.3); a.set_ylabel(r'$G_\mathrm{K}$ of the box')
for a in ax[:10]: IR.ticks_inside(a)
fig.savefig(REPO / 'out/figS_structure.pdf'); print('figS_structure text overlaps:', find_overlapping_text(fig))
