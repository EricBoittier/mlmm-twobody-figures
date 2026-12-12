"""Data-supplement Fig. D7, v1: total structure factors F(Q)=S(Q)-1 of liquid DCM (NVT, F07_dcm308, final RI-MP2 ML/MM) vs CGenFF and experiment.
Reads ONLY data/figdata/v1_figD7_fq/ (extract/v1/figD7_fq_build_figdata.py).  Thin orange lines: the six 100 ps blocks.  Output: out/figD7_fq_v1.pdf."""
import csv, os, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO))
from figstyle import ROLE, find_overlapping_text, apply_plot_style, apply_palette, role_mk
import figstyle as _fst
apply_plot_style("nature"); apply_palette()
plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'legend.frameon': False}); _fst.apply_scientific()
ML, MM, K = ROLE['mlmm'], ROLE['cgenff'], ROLE['ref']
FD = REPO / 'data/figdata/v1_figD7_fq'
def tab(n): return np.genfromtxt(FD / n, delimiter=',', names=True, comments='#')
ml = tab('fq_mlmm.csv'); cg = tab('fq_cgenff.csv')
exp = {p: np.loadtxt(FD / f'fq_expt_{p}.csv', delimiter=',', comments='#', skiprows=5) for p in ('neutron', 'xray')}
fig, ax = plt.subplots(2, 1, figsize=(7, 5.2))
for a, p, xl, yl, lab, tit in ((ax[0], 'neutron', (0, 10), (-0.8, 0.7), '$F_{\\rm N}(Q)$', '(a) neutron, CD$_2$Cl$_2$'), (ax[1], 'xray', (0, 14), (-1.6, 0.8), '$F_{\\rm X}(Q)$', '(b) X-ray')):
    a.plot(*exp[p].T, 'o', ms=2.2, mfc='none', mec=K, mew=0.5, label='Expt. (digitised)', zorder=2)
    a.plot(cg['Q_invA'], cg[p], '-', color=MM, lw=1.2, label='CGenFF', zorder=3, **role_mk('cgenff', 0.09, 0.045, 3.0))   # greyscale: open squares; ML/MM filled circles
    for i in range(6): a.plot(ml['Q_invA'], ml[f'{p}_b{i + 1}'], '-', color=ML, lw=0.4, alpha=0.5, zorder=3, label='ML/MM, 6 blocks' if i == 0 else None)
    a.plot(ml['Q_invA'], ml[p], '-', color=ML, lw=1.3, label='ML/MM', zorder=4, **role_mk('mlmm', 0.09, 0.0, 3.0))
    a.axhline(0, color='#8a8f94', lw=0.5, zorder=0); a.set_xlim(*xl); a.set_ylim(*yl); a.set_ylabel(lab); a.set_xlabel('$Q$ (Å$^{-1}$)')
    a.text(0.0, 1.02, tit, transform=a.transAxes, fontsize=8, va='bottom')
h, l = ax[0].get_legend_handles_labels(); o = [l.index(x) for x in ('Expt. (digitised)', 'ML/MM', 'ML/MM, 6 blocks', 'CGenFF')]
h[l.index('ML/MM, 6 blocks')] = plt.Line2D([], [], color=ML, lw=0.6, alpha=0.6)
ax[0].legend([h[i] for i in o], [l[i] for i in o], loc='upper right', fontsize=7)
fig.tight_layout(h_pad=1.8); os.makedirs(REPO / 'out', exist_ok=True); fig.savefig(REPO / 'out/figD7_fq_v1.pdf'); print('figD7 text overlaps:', find_overlapping_text(fig))
