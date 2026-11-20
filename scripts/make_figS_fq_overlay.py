"""SI Fig. S1 (si:fig:fq): total structure factors F(Q) = S(Q) - 1 of liquid DCM, ML/MM and CGenFF NVT vs the digitised
experiment of Pothoczki, Kohara, Pusztai (2010) Fig. 1; out/figS_fq_overlay.pdf.
Source: <manuscript>/analysis/check_items_2026-11-19/compare_fq.py (manuscript commit 2e6fd3d). Plotting code unchanged except input
paths (data/), output (out/), palette import (figstyle.ROLE, same hex values) and the peak/rms statistics, which are printed but no
longer written to stats.json (the manuscript numbers are in the manuscript repo's analysis/check_items_2026-11-19/fq_stats.json).
Data:
  data/expt_rdf/dcm_fq_{neutron,xray}.csv   digitised experimental points (method and uncertainty in the file header; the original plot read
                                            the same points with Q to 4 decimals, here rounded to 3: no visible difference)
  data/figdata/fq_overlay/{mlmm,cgenff}_nvt_SQ_{neutronCD2Cl2_0.3-10,xray_0.3-16}.csv   model F(Q) (columns Q_invA, S_total_minus1) from
                                            analysis/dcm_partial_rdf/csv/ (dcm_partials.py + postprocess.py; provenance extract/fig03_figS_fq_embedded/build_figdata.py)
"""
import json, os, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from figstyle import ROLE
H = REPO / 'data/figdata/fq_overlay'
exp = {p: np.loadtxt(REPO / f'data/expt_rdf/dcm_fq_{p}.csv', delimiter=',', comments='#', skiprows=5) for p in ['neutron', 'xray']}
tags = {'neutron': 'neutronCD2Cl2_0.3-10', 'xray': 'xray_0.3-16'}
mod = {}
for k in ['mlmm_nvt', 'cgenff_nvt']:
    for p in tags:
        d = np.genfromtxt(H / f'{k}_SQ_{tags[p]}.csv', delimiter=',', names=True); mod[(k, p)] = (d['Q_invA'], d['S_total_minus1'])
def pk(Q, F, lo, hi):
    m = (Q >= lo) & (Q <= hi); i = np.where(m)[0][np.argmax(F[m])]
    s = slice(max(i - 3, 0), i + 4); c = np.polyfit(Q[s], F[s], 2); q = -c[1] / (2 * c[0]); return q, np.polyval(c, q)
def trough(Q, F, lo, hi):
    m = (Q >= lo) & (Q <= hi); i = np.where(m)[0][np.argmin(F[m])]; return Q[i], F[i]
stats = {}
for p, (lo, hi, rl) in {'neutron': (1.2, 1.9, [(0.7, 9.0), (0.7, 2.5), (2.5, 9.0)]), 'xray': (1.3, 2.0, [(0.8, 14.0), (0.8, 3.0), (3.0, 14.0)])}.items():
    Q, F = exp[p].T
    stats[p] = {'expt_peak': pk(Q, F, lo, hi), 'expt_trough_2-4': trough(Q, F, 2, 4)}
    for k in ['mlmm_nvt', 'cgenff_nvt']:
        qm, fm = mod[(k, p)]; s = {'peak': pk(qm, fm, lo, hi), 'trough_2-4': trough(qm, fm, 2, 4)}
        for a, b in rl:
            m = (Q >= a) & (Q <= b); s[f'rms_{a}-{b}'] = float(np.sqrt(np.mean((np.interp(Q[m], qm, fm) - F[m]) ** 2)))
        stats[p][k] = s
print(json.dumps(stats, indent=1, default=float))
# plot
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.linewidth': 0.8})
fig, ax = plt.subplots(2, 1, figsize=(7, 5), sharex=False)
C = {'mlmm_nvt': (ROLE['mlmm'], 'ML/MM'), 'cgenff_nvt': (ROLE['cgenff'], 'CGenFF')}
for a, p, xl, lab in [(ax[0], 'neutron', (0, 10), '$F_{\\rm N}(Q)$'), (ax[1], 'xray', (0, 14), '$F_{\\rm X}(Q)$')]:
    Q, F = exp[p].T
    a.plot(Q, F, 'o', ms=2.2, mfc='none', mec=ROLE['ref'], mew=0.5, label='Expt. (digitised)', zorder=2)
    for k, (c, n) in C.items():
        qm, fm = mod[(k, p)]; a.plot(qm, fm, '-', color=c, lw=1.3, label=n, zorder=3)
    a.axhline(0, color='#8a8f94', lw=0.5, zorder=0); a.set_xlim(*xl); a.set_ylabel(lab); a.set_xlabel('$Q$ (Å$^{-1}$)')
    for s in ['top', 'right']: a.spines[s].set_visible(False)
ax[0].set_ylim(-0.8, 0.7); ax[1].set_ylim(-1.6, 0.8)
ax[0].legend(frameon=False, loc='upper right', ncol=1)
ax[0].text(0.0, 1.02, '(a) neutron, CD$_2$Cl$_2$', transform=ax[0].transAxes, fontsize=8, va='bottom')
ax[1].text(0.0, 1.02, '(b) X-ray', transform=ax[1].transAxes, fontsize=8, va='bottom')
fig.tight_layout(h_pad=1.8)
os.makedirs(REPO / 'out', exist_ok=True)
fig.savefig(REPO / 'out/figS_fq_overlay.pdf', dpi=300)
