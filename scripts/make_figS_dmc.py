"""SI figure si:fig:dmc-conv (v1, FINAL RI-MP2 acetone model): D0 of the acetone dimer against 1/N (N = walkers), two seeds, with the three-point 1/N extrapolation of E0 per seed.
Reads ONLY data/figdata/dmc/dmc_summary_final_aco_100k.json (= dmc_summary_final_aco.json + the 100 000-walker rows, warm from 50 000, sciCORE jobs 35832406/7; 20k/50k from metatomic-runs/analysis/analysis_small_results_2026-12-06/out/dmc_summary.json; dt = 5 au, 0 holes).
D0 = 2 E0(mono) + D_e - E0(dimer); D_e = 4.784 kcal/mol (final model), harmonic D0 4.18.  Populations: 20 000 (cold), 50 000 (warm, from 20 000) and 100 000 (warm, from 50 000); three-point least-squares 1/N fit per seed.
The earlier two-panel version (D0 vs N for acetone and DCM, older model with D_e = 5.64) is superseded; no final-model DCM ladder exists.
Output: out/figS_dmc_convergence_v1.{pdf,png}."""
import sys, json
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figstyle import apply_plot_style, ROLE, apply_palette, find_overlapping_text
apply_plot_style("nature"); apply_palette()
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.5, 'legend.frameon': False, 'axes.unicode_minus': True})
import figstyle as _fst; _fst.apply_scientific()
J = json.load(open(REPO / 'data/figdata/dmc/dmc_summary_final_aco_100k.json'))
COL, INK2 = ROLE['mlmm'], ROLE['ink2']
fig, a = plt.subplots(figsize=(3.4, 2.7)); xs = np.array([0, 5.4])
ext = J['extrap_1_over_N']['three_point']['per_seed']
for s, mk, dx in ((0, 'o', -0.06), (1, 's', 0.06)):
    pts = [(1e5 / float(n), r['D0_kcal'], r['D0_se_kcal'], r['E0']) for n, L in J['ladder'].items() for r in L['rows'] if r['seed'] == s]
    pts.sort(); x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts]); e = np.array([p[2] for p in pts]); d_inf = ext[s]['D0_inf_kcal']
    cE = np.polyfit(x, np.array([p[3] for p in pts]), 1)  # E0 = Einf + slope*x, x = 1e5/N; D0 = const - E0/K
    a.plot(xs, d_inf - cE[0] / 349.7550882 * xs, '--', color=COL, lw=0.8, zorder=2)
    a.errorbar(x + dx, y, e, fmt=mk, color=COL, ms=4, capsize=1.6, lw=0.8, zorder=4, label=f'seed {s}')
    a.plot(0, d_inf, mk, mfc='white', mec=COL, ms=4.6, mew=1.0, zorder=5)
    print(f'seed {s}: x {x} D0 {y} SE {e}; D0(1/N->0) {d_inf:.3f}')
for n, xp in (('20k', 1e5 / 2e4), ('50k', 1e5 / 5e4), ('100k', 1e5 / 1e5)): a.text(xp, 1.95, n, ha='center', va='bottom', fontsize=6.8, color=INK2)
a.axhline(J['D0_harm_kcal'], color=INK2, ls=':', lw=0.8, zorder=1); a.axhline(J['De_kcal'], color=INK2, ls='-.', lw=0.8, zorder=1)
a.text(5.4, J['D0_harm_kcal'] - 0.05, 'harmonic $D_0$', ha='right', va='top', fontsize=6.3, color=INK2); a.text(5.4, J['De_kcal'] + 0.05, '$D_e$', ha='right', va='bottom', fontsize=6.3, color=INK2)
a.plot([], [], '--', color=COL, lw=0.8, label='three-point $1/N$ fit'); a.plot([], [], 'o', mfc='white', mec=COL, ms=4.6, ls='', label=r'$N\to\infty$')
a.set_xlim(-0.35, 5.6); a.set_ylim(1.9, 5.3); a.set_xlabel(r'$10^5/N$ (walkers$^{-1}$)'); a.set_ylabel(r'acetone dimer $D_0$ (kcal mol$^{-1}$)')
a.legend(loc='lower left', bbox_to_anchor=(0.0, 0.07), fontsize=6.3, handletextpad=0.3)
fig.tight_layout(); (REPO / 'out').mkdir(exist_ok=True)
fig.savefig(REPO / 'out/figS_dmc_convergence_v1.pdf'); fig.savefig(REPO / 'out/figS_dmc_convergence_v1.png', dpi=220)
print('overlapping text pairs:', find_overlapping_text(fig))
