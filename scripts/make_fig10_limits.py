"""Main-text figure 'limits of the two-body model and cost' (fig10_limits): (a) dHvap(T) stock / lambda_eps-fitted / target, (b) B2(300 K) deviation
on LJ fitting, (c) many-body energy per molecule of 20-mer clusters, (d) MD throughput. Data: figdata/limits/*.csv, figdata/mwo_kow_lj/kowlj_e_B2_vs_lambda_eps.csv,
analysis/figure_uq_audit/data/manybody_clusters.csv. Panels (a)-(c) were SI figures S12/S13, (d) SI Table si:tab:engine."""
import sys, os, csv
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from figstyle import apply_plot_style, find_overlapping_text, ROLE, apply_palette
apply_plot_style('nature'); apply_palette()
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.frameon': False})
FD = REPO / 'data/figdata'; K = ROLE['ref']; ST, LAM, CG = ROLE['mlmm'], ROLE['lam'], ROLE['cgenff']
def load(p): return list(csv.DictReader(l for l in open(p) if not l.startswith('#')))
fig, axs = plt.subplots(2, 2, figsize=(6.0, 4.4)); axs = axs.ravel()
fig.subplots_adjust(left=0.1, right=0.985, bottom=0.1, top=0.95, wspace=0.32, hspace=0.42)
def letter(ax, s): ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=8, fontweight='bold', ha='left', va='bottom')
# (a)
ax = axs[0]; letter(ax, '(a)'); R = load(FD / 'limits/dhvap_T_scan.csv')
for liq, mk in (('DCM', 'o'), ('acetone', 's')):
    r = sorted((x for x in R if x['liquid'] == liq), key=lambda x: float(x['T_K'])); T = np.array([float(x['T_K']) for x in r])
    g = lambda k: np.array([float(x[k]) for x in r])
    ax.plot(T, g('target'), '-', color=K, lw=1.0, zorder=1)
    ax.errorbar(T, g('stock'), yerr=g('se'), fmt=mk, ms=3.2, color=ST, mec=ST, elinewidth=0.6, ls='none', zorder=3)
    ax.plot(T, g('fit'), mk, ms=3.2, mfc='w', mec=LAM, mew=1.0, ls='none', zorder=4)
ax.text(256, 8.55, 'acetone', fontsize=6.5); ax.text(256, 6.35, 'DCM', fontsize=6.5)
ax.set(xlabel='T (K)', ylabel=r'isobaric $\Delta H_\mathrm{vap}$ (kcal mol$^{-1}$)', ylim=(5.6, 9.1), xlim=(253, 347)); ax.set_xticks([260, 280, 300, 320, 340])
ax.text(0.97, 0.97, 'stock', color=ST, transform=ax.transAxes, ha='right', va='top', fontsize=6.5)
ax.text(0.97, 0.89, r'fitted $\lambda_\epsilon$', color='#8f6c0d', transform=ax.transAxes, ha='right', va='top', fontsize=6.5)
ax.text(0.97, 0.80, 'target', color=K, transform=ax.transAxes, ha='right', va='top', fontsize=6.5)
# (b)
ax = axs[1]; letter(ax, '(b)'); E = load(FD / 'mwo_kow_lj/kowlj_e_B2_vs_lambda_eps.csv')
val = lambda m, lab: next(float(x['B2_300K_cm3mol']) for x in E if x['molecule'] == m and x['label'].startswith(lab))
for y, (m, exp) in enumerate((('dcm', 'experiment NH1970'), ('aco', 'experiment LS2006'))):
    ref = val(m, exp); d = lambda lab: 100 * (val(m, lab) / ref - 1)
    ax.annotate('', xy=(d('tuned'), y), xytext=(d('stock'), y), arrowprops=dict(arrowstyle='-|>', color='0.35', lw=0.9, shrinkA=3, shrinkB=3, mutation_scale=7))
    ax.plot(d('stock'), y, 'o', ms=4.2, color=ST); ax.plot(d('tuned'), y, 'o', ms=4.2, mfc='w', mec=LAM, mew=1.1); ax.plot(d('CGenFF'), y + 0.22, 'D', ms=3.2, color=CG)
    ax.text(d('tuned'), y - 0.2, f"$\\lambda_\\epsilon={float([x for x in E if x['molecule'] == m and x['label'] == 'tuned'][0]['lambda_eps']):.3f}$", fontsize=6, ha='center', va='top', color='0.25')
    print(f'  (b) {m}: stock {d("stock"):+.1f} %, tuned {d("tuned"):+.1f} %, CGenFF {d("CGenFF"):+.1f} %')
ax.axvline(0, color=K, lw=0.9); ax.set_yticks([0, 1]); ax.set_yticklabels(['DCM', 'acetone'], rotation=90, va='center'); ax.set_ylim(-0.6, 1.75); ax.set_xlim(-42, 12)
ax.set_xlabel(r'weaker $\leftarrow$ $B_2$ deviation (%)'); ax.text(0.03, 0.97, 'stock', color=ST, transform=ax.transAxes, va='top', fontsize=6.5); ax.text(0.17, 0.97, r'fitted $\lambda_\epsilon$', color='#8f6c0d', transform=ax.transAxes, va='top', fontsize=6.5); ax.text(0.40, 0.97, 'CGenFF', color=CG, transform=ax.transAxes, va='top', fontsize=6.5)
# (c)
ax = axs[2]; letter(ax, '(c)'); M = load(REPO / 'data/analysis/figure_uq_audit/data/manybody_clusters.csv'); rng = np.random.default_rng(0)
for x, (m, c) in enumerate((('DCM', ROLE['dcm']), ('acetone', ROLE['acetone']))):
    r = [q for q in M if q['mol'].lower() == m.lower()]; y = np.array([float(q['Emb_per_mol_kcal']) for q in r]); md = np.array([q['source'].startswith('ML/MM') for q in r])
    j = x + rng.uniform(-0.2, 0.2, len(y)); ax.plot(j[md], y[md], 'o', ms=2.2, color=c, alpha=0.6, mew=0); ax.plot(j[~md], y[~md], '^', ms=2.4, mfc='none', mec=c, mew=0.6, alpha=0.8)
    ax.errorbar(x, y.mean(), yerr=y.std(ddof=1) / np.sqrt(len(y)), fmt='s', ms=3.5, color=K, zorder=5); print(f'  (c) {m}: n={len(y)} mean {y.mean():+.3f} SE {y.std(ddof=1)/np.sqrt(len(y)):.3f}')
ax.axhline(0, color='0.5', lw=0.6); ax.set_xticks([0, 1]); ax.set_xticklabels(['DCM', 'acetone']); ax.set_xlim(-0.5, 1.5); ax.set_ylabel(r'$E_\mathrm{many\text{-}body}$ (kcal mol$^{-1}$ per molecule)')
# (d)
ax = axs[3]; letter(ax, '(d)'); P = load(FD / 'limits/throughput.csv'); eng = ['CHARMM/MLpot', 'JAX-MD', 'JAX-MD fast path', 'CGenFF (16 CPU cores)']
lab = ['CHARMM/\nMLpot', 'JAX-MD', 'JAX-MD\nfast path', 'CGenFF\n16 cores']; col = [ROLE['charmm'], ROLE['jaxmd'], ROLE['jaxmd'], CG]
for i, e in enumerate(eng):
    for k, liq in enumerate(('DCM', 'acetone')):
        v = next(float(q['nsday']) for q in P if q['engine'] == e and q['liquid'] == liq); xx = i + (k - 0.5) * 0.38
        ax.bar(xx, v, 0.34, color=col[i], alpha=1.0 if k == 0 else 0.5, hatch='//' if e == 'JAX-MD fast path' else None, edgecolor='w', lw=0.4); ax.text(xx, v * 1.12, f'{v:g}' if v < 10 else f'{v:.0f}', ha='center', va='bottom', fontsize=5.6)
ax.set_yscale('log'); ax.set_ylim(0.3, 130); ax.set_yticks([1, 10, 100]); ax.set_yticklabels(['1', '10', '100']); ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=5.8); ax.set_ylabel(r'NVE speed (ns day$^{-1}$)')
ax.text(0.03, 0.97, 'DCM dark, acetone light', transform=ax.transAxes, fontsize=6, va='top', color='0.25')
fig.savefig(REPO / 'out/fig10_limits.pdf')
print('fig10_limits text overlaps:', find_overlapping_text(fig))
