"""Numerical-validation figures of the data supplement, final RI-MP2 models.
Reads ONLY data/figdata/supp_numerics/ and data/figdata/v1_fig01/.  Writes out/supp_numerics_{stress,engines,nve}.pdf."""
import csv, os, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO))
from figstyle import ROLE, find_overlapping_text, apply_plot_style, apply_palette
import figstyle as _fst
apply_plot_style("nature"); apply_palette()
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7.5, 'xtick.labelsize': 6.6, 'ytick.labelsize': 6.6, 'legend.frameon': False, 'pdf.fonttype': 42}); _fst.apply_scientific()
SD = REPO / 'data/figdata/supp_numerics'; V1 = REPO / 'data/figdata/v1_fig01'; OUT = REPO / 'out'; os.makedirs(OUT, exist_ok=True)
def load(p, comment='#'): return list(csv.DictReader(l for l in open(p) if not l.startswith(comment)))
C32, C64 = ROLE['mlmm'], ROLE['jaxmd']
def tag(a, s, **k): a.set_title(s, loc='left', fontsize=8, fontweight='bold', pad=3, **k)

# ---- stress vs strain step
rows = load(SD / 'stress_fd.csv')
fig, ax = plt.subplots(figsize=(4.2, 2.9), constrained_layout=True)
for mol, nm, c in (('dcm', 'DCM', ROLE['dcm']), ('aco', 'acetone', ROLE['acetone'])):
    for prec, ls, mk in (('float32', '-', 'o'), ('float64', '--', 's')):
        r = sorted((x for x in rows if x['liquid'] == mol and x['ml_precision'] == prec), key=lambda x: -float(x['strain_step']))
        ax.plot([float(x['strain_step']) for x in r], [float(x['max_abs_dsigma_atm']) for x in r], ls=ls, marker=mk, ms=3.5, color=c, label=f'{nm}, {prec}')
ax.set(xscale='log', yscale='log', xlabel='strain step', ylabel=r'max $|\Delta\sigma|$ (atm)'); ax.invert_xaxis(); ax.legend(loc='upper left', fontsize=6.5)
print('stress overlaps', find_overlapping_text(fig)); fig.savefig(OUT / 'supp_numerics_stress.pdf'); plt.close(fig)

# ---- engine parity
ex = load(SD / 'engine_dF_exceedance.csv'); dP = load(SD / 'engine_dP_per_frame.csv')
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), constrained_layout=True, gridspec_kw={'width_ratios': [1.15, 1]})
ax = axs[0]
VC = {'f64': (ROLE['jaxmd'], 'float64'), 'f32xhi': (ROLE['jaxmd_f64'], 'float32 network, highest precision'), 'f32x': (ROLE['mlmm'], 'float32 network, default (TF32)')}
for mol, ls, nm in (('dcm', '-', 'DCM'), ('aco', '--', 'acetone')):
    for v, (c, lab) in VC.items():
        r = [x for x in ex if x['liquid'] == mol and x['jaxmd_variant'] == v]
        t = np.array([float(x['threshold_kcal_mol_A']) for x in r]); f = np.array([float(x['fraction_components_above']) for x in r])
        ax.plot(t, np.where(f > 0, f, np.nan), ls=ls, color=c, lw=1.1, label=f'{lab}, {nm}' if False else None)
ax.set(xscale='log', yscale='log', xlim=(1e-8, 3), ylim=(1e-5, 1.3), xlabel=r'$|\Delta F|$ vs CHARMM/MLpot (\kcalA)'.replace(r'\kcalA', 'kcal mol$^{-1}$ Å$^{-1}$'), ylabel='fraction of force components above')
h = [plt.Line2D([], [], color=c, lw=1.4, label=lab) for v, (c, lab) in VC.items()] + [plt.Line2D([], [], color='0.3', ls='-', label='DCM'), plt.Line2D([], [], color='0.3', ls='--', label='acetone')]
ax.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.2); tag(ax, '(a)')
ax = axs[1]
cats = [('f32x', 'fd', 'float32\n(TF32), fd'), ('f32xhi', 'fd', 'float32\nhighest, fd'), ('f64', 'fd64, h=1e-5', 'fd64')]
w = 0.36
for j, (mol, nm, c) in enumerate((('dcm', 'DCM', ROLE['dcm']), ('aco', 'acetone', ROLE['acetone']))):
    for i, (v, pv, lab) in enumerate(cats):
        d = np.array([float(x['dP_jaxmd_minus_charmm_viri_atm']) for x in dP if x['liquid'] == mol and x['jaxmd_variant'] == v and x['pressure_variant'] == pv])
        xx = i + (j - 0.5) * w
        ax.bar(xx, np.sqrt((d ** 2).mean()), w, color=c, label=None)
        ax.plot(xx, np.abs(d).max(), marker='v', ms=4, color=ROLE['ref'], mec='white', mew=0.4, ls='none', label=None)
ax.set(yscale='log', ylabel=r'JAX-MD $-$ CHARMM pressure (atm)', xticks=range(3), xticklabels=[c[2] for c in cats], ylim=(0.5, 8000)); ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ROLE['dcm'], label='DCM, RMS'), plt.Rectangle((0, 0), 1, 1, color=ROLE['acetone'], label='acetone, RMS'), plt.Line2D([], [], marker='v', ls='none', ms=5, color=ROLE['ref'], label='maximum')], loc='upper left', ncol=3, fontsize=6.4, columnspacing=1.0, handletextpad=0.5); tag(ax, '(b)')
print('engines overlaps', find_overlapping_text(fig)); fig.savefig(OUT / 'supp_numerics_engines.pdf'); plt.close(fig)

# ---- NVE
def trace(name):
    r = load(V1 / name); return np.array([float(x['t_ns']) for x in r]) * 1000, np.array([float(x['dE_per_mol_kcal']) for x in r]) * 1e3
rep = load(SD / 'nve_aco_f64_replicas_traces.csv'); summ = load(SD / 'nve_summary.csv')
fig = plt.figure(figsize=(7.0, 4.9), constrained_layout=True); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05])
a1, a2, a2b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]); a3 = fig.add_subplot(gs[1, :])
YL = r'$\Delta E_\mathrm{tot}$ per molecule ($10^{-3}$ kcal mol$^{-1}$)'
for a, f32, x64, nm, t in ((a1, 'nve_mp2_dcm_f32.csv', 'nve_mp2_dcm_x64.csv', 'DCM, 1 ns', '(a)'), (a2, 'nve_mp2_aco_f32.csv', 'nve_mp2_aco_x64.csv', 'acetone, 1 ns', '(b)')):
    tt, y = trace(f32); a.plot(tt[::2], y[::2], color=C32, lw=0.8, label='float32')
    tt, y = trace(x64); a.plot(tt[::2], y[::2], color=C64, lw=0.8, label='float64')
    a.set(xlabel='time (ps)', ylabel=YL, xlim=(0, 1010)); a.set_title(nm, loc='right', fontsize=6.8, pad=3, color='0.25'); tag(a, t)
    a.legend(loc='lower right', fontsize=6.2, ncol=2)
a1.set_ylim(-5, 40); a2.set_ylim(-5, 9)
cm = plt.get_cmap('YlGn')
for i in range(7):
    r = [x for x in rep if int(x['replica']) == i]; tb = np.array([float(x['t_ps']) for x in r]).reshape(-1, 20).mean(1); yb = np.array([float(x['dE_per_mol_kcal']) * 1e3 for x in r]).reshape(-1, 20).mean(1)
    a2b.plot(tb, yb, color=[ROLE['jaxmd'], ROLE['jaxmd_f64'], ROLE['mlmm_gas'], ROLE['q_ft3'], ROLE['cgenff'], ROLE['lam'], ROLE['ink2']][i], lw=0.8, label=f'{i + 1}')
a2b.set(xlabel='time (ps)', ylabel=YL, xlim=(0, 505), ylim=(-3, 5)); a2b.set_title('0.5 ns, 5 ps means', loc='right', fontsize=6.8, pad=3, color='0.25'); tag(a2b, '(c)')
a2b.legend(loc='upper left', ncol=7, fontsize=5.8, title='replica', title_fontsize=5.8, columnspacing=0.6, handlelength=1.0, handletextpad=0.3)
order = ['DCM_F19', 'DCM_F16', 'DCM_F20', 'DCM_F21', 'DCM_F22', 'DCM_F23', 'ACO_F18', 'ACO_F17', 'ACO_F24', 'ACO_F25', 'ACO_F26'] + [f'ACO_rep{i}' for i in range(7)]
LAB = {'DCM_F19': 'float64\n1 ns', 'DCM_F16': 'float32\n1 ns', 'ACO_F18': 'float64\n1 ns', 'ACO_F17': 'float32\n1 ns'}
for n, k in enumerate(['DCM_F20', 'DCM_F21', 'DCM_F22', 'DCM_F23']): LAB[k] = f'50 ps\nrep. {n + 1}'
for n, k in enumerate(['ACO_F24', 'ACO_F25', 'ACO_F26']): LAB[k] = f'40 ps\nrep. {n + 1}'
for n in range(7): LAB[f'ACO_rep{n}'] = f'0.5 ns\nrep. {n + 1}'
S = {x['run']: x for x in summ}
for i, k in enumerate(order):
    x = S[k]; col = C32 if x['ml_precision'] == 'float32' else C64
    a3.errorbar(i, float(x['slope_box_kcal_mol_ns']), float(x['se_box']), fmt='o', ms=3.5, color=col, capsize=1.5, lw=0.9)
a3.axhline(0, color='0.5', lw=0.6, zorder=0); a3.axvline(5.5, color='0.7', lw=0.6, ls=':')
a3.set_yscale('symlog', linthresh=0.1); a3.set_ylim(-4, 12); a3.set_yticks([-3, -1, -0.3, -0.1, 0, 0.1, 0.3, 1, 3]); a3.set_yticklabels(['$-3$', '$-1$', '$-0.3$', '$-0.1$', '0', '0.1', '0.3', '1', '3']); a3.minorticks_off()
a3.set_xlim(-0.6, len(order) - 0.4); a3.set_xticks(range(len(order))); a3.set_xticklabels([LAB[k] for k in order], fontsize=5.8)
a3.set_ylabel(r'$E_\mathrm{tot}$ slope per box (kcal mol$^{-1}$ ns$^{-1}$)'); tag(a3, '(d)')
a3.text(2.5, 6.0, 'DCM', ha='center', fontsize=7, color='0.25'); a3.text(11.5, 6.0, 'acetone', ha='center', fontsize=7, color='0.25')
a3.legend(handles=[plt.Line2D([], [], marker='o', ls='none', color=C32, label='float32'), plt.Line2D([], [], marker='o', ls='none', color=C64, label='float64')], loc='lower right', fontsize=6.4)
print('nve overlaps', find_overlapping_text(fig)); fig.savefig(OUT / 'supp_numerics_nve.pdf'); plt.close(fig)
