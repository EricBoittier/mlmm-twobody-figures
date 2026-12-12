"""Main-text figure 'limits of the two-body model and cost' (fig10_limits): (a) POV-Ray renders of the systems, (b) per-trimer three-body energies
of 20-mer clusters, (c) MD throughput. Data: figdata/limits/throughput.csv, figdata/v1_threebody/trimers_all.csv, renders/{dcm,aco}_20mer.png and the box renders."""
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
# (b) per-trimer three-body energy: parity of DLPNO-MP2 (counterpoise, uncorrected) and PET-OMol-L against RI-MP2 counterpoise (8 liquid 20-mers per liquid, all trimers < 8 A)
ax = fig.add_axes([0.432, 0.16, 0.222, 0.222 * 7.0 / 2.75]); letter(0.385, 0.985, '(b)')
T = load(FD / 'v1_threebody/trimers_all.csv'); LIQ = {'DCM': 'o', 'Acetone': '^'}
LV = [('dlpno_cp', 'DLPNO-MP2 CP', ROLE['mp2']), ('dlpno_unc', 'DLPNO-MP2 uncorr.', ROLE['cgenff']), ('pet', 'large oracle', ROLE['mlmm'])]
x_all = np.array([float(q['ri_cp']) for q in T])
for zo, (key, lab, c) in enumerate(reversed(LV)):
    for liq, mk in LIQ.items():
        s = [q for q in T if q['liquid'] == liq]; x = np.array([float(q['ri_cp']) for q in s]); y = np.array([float(q[key]) for q in s]); g = np.isfinite(x) & np.isfinite(y)
        ax.plot(x[g], y[g], mk, ms=2.6, mfc='none', mec=c, mew=0.45, alpha=0.85, ls='none', zorder=3 + zo)
lim = 0.42; ax.plot([-lim, lim], [-lim, lim], '-', color=ROLE['ink'], lw=0.6, zorder=2); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal', adjustable='box')
ax.set_xticks([-0.3, 0, 0.3]); ax.set_yticks([-0.3, 0, 0.3])
ax.set_xlabel(r'RI-MP2 CP $\Delta E_3$ (kcal mol$^{-1}$)', labelpad=1); ax.set_ylabel(r'$\Delta E_3$, other level (kcal mol$^{-1}$)', labelpad=1)
ST_ = {}
for key, lab, c in LV:
    x = np.array([float(q['ri_cp']) for q in T]); y = np.array([float(q[key]) for q in T]); g = np.isfinite(x) & np.isfinite(y)
    ST_[key] = (np.sqrt(np.mean((y[g] - x[g]) ** 2)), np.corrcoef(x[g], y[g])[0, 1]); print(f'  (b) {lab}: n={g.sum()} rms {ST_[key][0]:.4f} r {ST_[key][1]:.3f}')
hl = [ax.plot([], [], 'o', ms=3.4, mfc='none', mec=c, mew=0.7, ls='none', label=f'{lab}: {ST_[key][0]:.3f}, {ST_[key][1]:.3f}')[0] for key, lab, c in LV]
l1 = ax.legend(handles=hl, loc='lower left', bbox_to_anchor=(-0.02, 1.01), fontsize=5.4, handletextpad=0.2, borderaxespad=0, labelspacing=0.2, title='level: rms (kcal mol$^{-1}$), $r$', title_fontsize=5.4, alignment='left'); ax.add_artist(l1)
ax.legend(handles=[ax.plot([], [], mk, ms=3.4, mfc='none', mec='0.3', mew=0.7, ls='none', label=liq.lower() if liq == 'Acetone' else liq)[0] for liq, mk in LIQ.items()], loc='lower right', fontsize=5.6, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.2)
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
fig.savefig(REPO / 'out/fig10_limits.pdf'); fig.savefig(REPO / 'out/fig10_limits_v1.pdf'); fig.savefig(REPO / 'out/fig10_limits_v1.png', dpi=250)
print('fig10_limits text overlaps:', find_overlapping_text(fig))
