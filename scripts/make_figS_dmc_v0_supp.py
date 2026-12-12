"""SI figure: DMC walker-population convergence of the dimer D0 (ACO and DCM), out/figS_dmc_convergence_v0.pdf.
Data: data/figdata/dmc/conv_table_final.csv (training/acodcm_mp2/dmc/RESTART_2026-11-18/scripts/conv_table.py; provenance in data/figdata/dmc/README.md).
D0 = De - (E0_dimer - 2 E0_mono)/349.755 (De ACO 5.6435, DCM 3.5621 kcal/mol). Open markers: unfinished runs (checkpoint read).
Panel (a): D0 vs N (log), dt = 5 au, all finished runs. Panel (b): ACO warm-start ladder, D0 vs 1/N with the two 1/N fits of E0.
"""
import sys, os, csv
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figstyle import apply_plot_style, ROLE, apply_palette
apply_plot_style("nature"); apply_palette()
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'legend.fontsize': 6.2, 'legend.frameon': False})
import figstyle as _fst; _fst.apply_scientific()
CM = 349.755
DE = {'aco': 5.6435, 'dcm': 3.5621}; HARM = {'aco': 4.40, 'dcm': 3.09}
COL = {'aco': ROLE['mp2_light'], 'dcm': ROLE['mp2_dark']}; NAME = {'aco': 'acetone', 'dcm': 'DCM'}
rows = list(csv.DictReader(open(REPO / 'data/figdata/dmc/conv_table_final.csv')))
for r in rows:
    for k in ('D0', 'D0_se', 'E0', 'N', 'dt', 'se'):
        r[k] = float(r[k]) if r[k] not in ('', None) else np.nan
    r['done'] = r['done'] == 'True'
def sel(mol, dt=5.0):
    return [r for r in rows if r['mol'] == mol and r['system'] == 'dimer' and r['dt'] == dt and not np.isnan(r['D0'])]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={'width_ratios': [1.25, 1]})
a = ax[0]
for mol in ('aco', 'dcm'):
    rs = sel(mol); warm = [r['warm'] == 'True' or 'warm' in r['run'] or 'w1M' in r['run'] for r in rs]
    for r, w in zip(rs, warm):
        a.errorbar(r['N'] * (1.04 if w else 0.96), r['D0'], r['D0_se'], fmt='o' if w else 's', ms=3.6, lw=0.8, capsize=1.5,
                   mfc=COL[mol] if r['done'] else 'none', mec=COL[mol], color=COL[mol])
    a.axhline(HARM[mol], color=COL[mol], ls=':', lw=0.8); a.axhline(DE[mol], color=COL[mol], ls='--', lw=0.8)
    a.plot([], [], 'o', color=COL[mol], ms=3.6, label=NAME[mol])
a.plot([], [], 's', color=ROLE['ink2'], ms=3.6, label='cold start'); a.plot([], [], 'o', color=ROLE['ink2'], ms=3.6, label='warm start')
a.set_xscale('log'); a.set_xlabel('walkers $N$'); a.set_ylabel(r'$D_0$ (kcal mol$^{-1}$)'); a.set_ylim(2.0, 6.0); a.set_xlim(1.2e4, 1.6e6)
a.legend(loc='upper center', bbox_to_anchor=(0.5, 1.16), ncol=4, fontsize=6.5, handletextpad=0.2, columnspacing=0.9)
a.text(-0.17, 1.04, '(a)', transform=a.transAxes, fontsize=8, fontweight='bold')
b = ax[1]
rs = [r for r in sel('aco') if ('warm' in r['run'] or 'w1M' in r['run']) and r['done']]
mono = np.mean([r['E0'] for r in rows if r['mol'] == 'aco' and r['system'] == 'mono' and r['N'] == 20000 and r['dt'] == 5.0 and r['done']])
Ns = sorted({r['N'] for r in rs}); E = np.array([np.mean([r['E0'] for r in rs if r['N'] == n]) for n in Ns]); Nn = np.array(Ns)
d0 = lambda e: DE['aco'] - (e - 2 * mono) / CM
xs = np.linspace(0, 1 / 1.5e4, 50); res = {}
for lab, m, ls in (('all four', Nn > 0, '-'), (r'$N\geq10^5$', Nn >= 1e5, '--')):
    p = np.polyfit(1 / Nn[m], E[m], 1); res[lab] = d0(p[1])
    b.plot(xs * 1e5, d0(np.polyval(p, xs)), ls, color=COL['aco'], lw=0.9, label=f'1/$N$ fit, {lab}: $D_0^\\infty$={d0(p[1]):.1f}')
for n, e in zip(Nn, E):
    b.plot(1e5 / n, d0(e), 'o', color=COL['aco'], ms=4)
    b.annotate(f'{int(n/1000)}k' if n < 1e6 else '1M', (1e5 / n, d0(e)), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=6.5)
b.set_xlabel(r'$10^5/N$'); b.set_ylabel(r'acetone dimer $D_0$ (kcal mol$^{-1}$)'); b.set_xlim(-0.2, 5.6); b.set_ylim(2.2, 5.3)
b.legend(loc='lower left', fontsize=6)
b.text(-0.2, 1.04, '(b)', transform=b.transAxes, fontsize=8, fontweight='bold')
fig.tight_layout(); os.makedirs(REPO / 'out', exist_ok=True)
fig.savefig(REPO / 'out/figS_dmc_convergence_v0.pdf'); print(res)
