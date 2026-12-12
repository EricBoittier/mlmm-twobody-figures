"""Main-text figure 'limits of the two-body model and cost' (fig10_limits): (a) POV-Ray renders of the systems, (b) many-body energy per molecule
of 20-mer clusters, (c) MD throughput. Data: figdata/limits/throughput.csv, analysis/figure_uq_audit/data/manybody_clusters.csv, renders/{dcm,aco}_20mer.png and the box renders."""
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
import figstyle as _fst; _fst.apply_scientific()
FD = REPO / 'data/figdata'; K = ROLE['ref']; ST, LAM, CG = ROLE['mlmm'], ROLE['lam'], ROLE['cgenff']
def load(p): return list(csv.DictReader(l for l in open(p) if not l.startswith('#')))
REN = REPO / 'data/renders'
fig = plt.figure(figsize=(7.0, 2.75))
letter = lambda x, y, t: fig.text(x, y, t, fontsize=8, fontweight='bold', ha='left', va='top')
def crop(p):
    im = plt.imread(p); a = im[..., 3] > 0.02; r = np.where(a.any(1))[0]; c_ = np.where(a.any(0))[0]; im = im[r[0]:r[-1] + 1, c_[0]:c_[-1] + 1]
    return im[..., :3] * im[..., 3:] + (1 - im[..., 3:])
# (a) renders of the systems: one 20-mer per liquid (same clusters as panel b) and the periodic boxes they were cut from
letter(0.005, 0.985, '(a)')
for k, (nm, t, c) in enumerate((('dcm_20mer', 'DCM, 20-mer', ROLE['ink']), ('aco_20mer', 'acetone, 20-mer', ROLE['ink']))):
    ax = fig.add_axes([0.015, 0.50 - 0.485 * k, 0.17, 0.40]); ax.imshow(crop(REN / f'{nm}.png')); ax.set_xticks([]); ax.set_yticks([]); ax.axis('off'); ax.set_title(t, fontsize=6.8, color=c, pad=2)
for k, (nm, t, c) in enumerate((('dcm439_36A_box', 'DCM, 439 in 36 Å', ROLE['ink']), ('aco379_36A_box', 'acetone, 379 in 36 Å', ROLE['ink']))):
    ax = fig.add_axes([0.19, 0.50 - 0.485 * k, 0.17, 0.40]); ax.imshow(crop(REN / f'{nm}.png')); ax.set_xticks([]); ax.set_yticks([]); ax.axis('off'); ax.set_title(t, fontsize=6.8, color=c, pad=2)
# (b) many-body energy; red line: a pairwise-additive MM energy (CHARMM/CGenFF) has none by construction
ax = fig.add_axes([0.45, 0.16, 0.20, 0.74]); letter(0.385, 0.985, '(b)')
M = load(REPO / 'data/analysis/figure_uq_audit/data/manybody_clusters.csv'); rng = np.random.default_rng(0)
QF = FD / 'limits/mb20_qm.csv'; Q = load(QF) if QF.exists() else []   # QM pilot (one row per finished cluster and level); columns appear when data exist
LV = [('PET-OMol-L', ROLE['qm_pet'], 'o', True), ('wB97M-V', ROLE['qm_dft'], 'D', False), ('DLPNO-MP2', ROLE['mp2'], '^', True)]
LBL = {'wB97M-V': r'$\omega$B97M-V'}
for x, m in enumerate(('DCM', 'acetone')):
    S = [('PET-OMol-L', np.array([float(q['Emb_per_mol_kcal']) for q in M if q['mol'].lower() == m.lower()]))]
    S += [(l, y) for l in ('wB97M-V', 'DLPNO-MP2') if len(y := np.array([float(q['Emb_per_mol_kcal']) for q in Q if q['mol'].lower() == m.lower() and q['level'] == l]))]
    w = 0.8 / len(S)
    for k, (l, y) in enumerate(S):
        _, c, mk, fill = next(t for t in LV if t[0] == l); xc = x + (k - (len(S) - 1) / 2) * w
        ax.plot(xc + rng.uniform(-0.36, 0.36, len(y)) * w, y, mk, ms=2.2 if l == 'PET-OMol-L' else 4.2, mfc=c if fill else 'w', mec=c, mew=0 if fill else 0.9, alpha=0.35 if l == 'PET-OMol-L' else 1.0, ls='none', zorder=3)
        if len(y) > 4: ax.errorbar(xc, y.mean(), yerr=y.std(ddof=1) / np.sqrt(len(y)), fmt='s', ms=3.6, color=c, zorder=5, capsize=2)
        print(f'  (b) {m} {l}: n={len(y)} mean {y.mean():+.3f}' + (f' SE {y.std(ddof=1)/np.sqrt(len(y)):.3f}' if len(y) > 1 else ''))
used = ['PET-OMol-L'] + [l for l in ('wB97M-V', 'DLPNO-MP2') if any(q['level'] == l for q in Q)]
for k, l in enumerate(used):
    _, c, mk, fill = next(t for t in LV if t[0] == l); ax.plot([], [], mk, ms=4, mfc=c if fill else 'w', mec=c, ls='none', label=LBL.get(l, l))
ax.legend(loc='upper right', fontsize=6, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.25)
ax.axhline(0, color=ROLE['charmm'], lw=1.3, zorder=1)
ax.set_xticks([0, 1]); ax.set_xticklabels(['DCM', 'acetone']); ax.set_xlim(-0.5, 1.5); ax.set_ylabel(r'$E_\mathrm{many\text{-}body}$ (kcal mol$^{-1}$ per molecule)', labelpad=1)
yy = [float(q['Emb_per_mol_kcal']) for q in M] + [float(q['Emb_per_mol_kcal']) for q in Q]; ax.set_ylim(min(-0.085, min(yy) - 0.05), max(0.20, max(yy) + 0.085))
# (c) throughput
ax = fig.add_axes([0.735, 0.16, 0.258, 0.74]); letter(0.68, 0.985, '(c)'); P = load(FD / 'limits/throughput.csv'); eng = ['CHARMM/MLpot', 'JAX-MD', 'JAX-MD fast path', 'CGenFF (16 CPU cores)']
lab = ['CHARMM/\nMLpot', 'JAX-MD', 'JAX-MD\nfast path', 'CGenFF\n16 cores']; col = [ROLE['charmm'], ROLE['jaxmd'], ROLE['jaxmd'], CG]
for i, e in enumerate(eng):
    for k, liq in enumerate(('DCM', 'acetone')):
        v = next(float(q['nsday']) for q in P if q['engine'] == e and q['liquid'] == liq); xx = i + (k - 0.5) * 0.40
        fl = ROLE['jaxmd_f64'] if e.startswith('JAX-MD') else col[i]   # pale green: float32 ML evaluation (as Figs 1b, D5)
        ax.bar(xx, v, 0.34, fc=fl if k == 0 else 'w', ec=col[i], hatch='///' if e == 'JAX-MD fast path' else None, lw=0.8); ax.text(xx, v * 1.12, f'{v:g}' if v < 10 else f'{v:.0f}', ha='center', va='bottom', fontsize=6.0)
ax.set_yscale('log'); ax.set_ylim(0.3, 130); ax.set_yticks([1, 10, 100]); ax.set_yticklabels(['1', '10', '100']); ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=6.2); ax.set_ylabel(r'NVE speed (ns day$^{-1}$)')
ax.text(0.03, 0.97, 'filled: DCM, open: acetone', transform=ax.transAxes, fontsize=6.6, va='top', color='0.25')
fig.savefig(REPO / 'out/fig10_limits_v0.pdf')
print('fig10_limits text overlaps:', find_overlapping_text(fig))
