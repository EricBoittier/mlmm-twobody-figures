"""Fig. 2 of manuscript v1 (training data of the final RI-MP2 models): out/fig02_data_v1.pdf.
Rows DCM / acetone: (a,d) liquid box (PET-MAD-xs MD frame, raster render data/renders/v1_fig02/); (b,e) centroid distance of the training
dimers, stacked by source; (c,f) intramolecular C-H bond lengths of all monomer blocks (monomers and dimer fragments) by source.
Data: data/figdata/v1_fig02/{dimer_rcom_hist,rch_hist,train_counts}.csv (histogram counts cut from the label files by
extract/v1/fig02_build_figdata.py; the histograms are redrawn from the counts with the same bin edges).
Run: python scripts/make_fig02_data_v1.py"""
import sys, os, csv
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import Patch
from matplotlib.gridspec import GridSpec
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from figstyle import apply_plot_style, find_overlapping_text, ROLE, apply_palette
import figstyle as _fst

OUT = str(REPO / 'out') + '/'
os.makedirs(OUT, exist_ok=True)
FD = REPO / 'data/figdata/v1_fig02'
RENDER = REPO / 'data/renders/v1_fig02'
apply_plot_style('nature'); apply_palette()
plt.rcParams.update({'font.size': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.titlesize': 8, 'lines.linewidth': 1.0, 'pdf.fonttype': 42})
_fst.apply_scientific()
SRC = [('nm', 'normal modes', ROLE['ink2']), ('r1sel', 'round 1, selected', ROLE['mlmm']), ('r1rand', 'round 1, random', ROLE['lam']),
       ('r2dense', 'round 2, dense grid', ROLE['q_ft3']), ('stretch', 'bond stretch', ROLE['flag'])]


def table(name):
    return list(csv.DictReader(l for l in open(FD / name) if not l.startswith('#')))


HR, HC, TC = table('dimer_rcom_hist.csv'), table('rch_hist.csv'), table('train_counts.csv')
counts = lambda r: np.array([float(r[k]) for k in r if k.startswith('b')])
fig = plt.figure(figsize=(7.0, 4.6))
gs = GridSpec(2, 3, figure=fig, width_ratios=[0.85, 1.1, 1.1], left=0.01, right=0.985, top=0.95, bottom=0.10, wspace=0.40, hspace=0.50)
EDGE = np.arange(2.5, 12.01, 0.25); REDGE = np.linspace(0.6, 4.0, 86)
for row, (mol, name) in enumerate((('dcm', 'DCM'), ('aco', 'acetone'))):
    tc = {r['source']: r for r in TC if r['mol'] == mol}
    ntr = {k: int(tc[k]['n_train_source']) for k, _, _ in SRC}; n_train = int(tc['nm']['n_train_total'])
    # (a/d) render
    ax = fig.add_subplot(gs[row, 0]); ax.axis('off')
    ax.imshow(mpimg.imread(RENDER / f'{mol}_box_md.png'))
    ax.text(0.0, 1.02, ('(a)', '(d)')[row], transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='left')
    ax.text(0.14, 1.02, f'{name}, liquid box', transform=ax.transAxes, fontsize=7.5, va='bottom', ha='left')
    # (b/e) centroid distance of training dimers, stacked by source (histogram counts, same edges)
    ax = fig.add_subplot(gs[row, 1])
    hr = {r['source']: r for r in HR if r['mol'] == mol}
    mids = 0.5 * (EDGE[1:] + EDGE[:-1])
    xs, ws, cs, ls, nd = [], [], [], [], {}
    for k, lab_, c_ in SRC:
        if k in hr:
            xs.append(mids); ws.append(counts(hr[k])); cs.append(c_); ls.append(lab_); nd[lab_] = int(hr[k]['n_dimers'])
    ax.hist(xs, EDGE, weights=ws, stacked=True, color=cs, lw=0, alpha=0.95)
    ax.axvspan(4.5, 6.0, color='0.90', lw=0, zorder=0)
    ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= ax.get_ylim()[1]])
    ax.set_xlim(2.5, 12); ax.set_xlabel(r'centroid distance $R_{AB}$ (Å)', labelpad=1); ax.set_ylabel('dimers per 0.25 Å')
    ax.text(-0.20, 1.02, ('(b)', '(e)')[row], transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='left')
    ax.text(0.0, 1.02, 'dimers', transform=ax.transAxes, fontsize=7.5, va='bottom', ha='left')
    print(f'{mol}: dimers per source', nd)
    # (c/f) intramolecular C-H lengths of all monomer blocks
    ax = fig.add_subplot(gs[row, 2])
    hc = {r['source']: r for r in HC if r['mol'] == mol}
    for k, lab_, c_ in SRC:
        hh = counts(hc[k])
        ax.stairs(np.where(hh > 0, hh, np.nan), REDGE, color=c_, lw=1.1 if k != 'stretch' else 1.3)
        print(f"{mol} {k}: r_CH {float(hc[k]['r_min_A']):.3f}-{float(hc[k]['r_max_A']):.3f} A ({hc[k]['n_bonds']} bonds)")
    ax.set_yscale('log'); ax.set_xlim(0.6, 4.0); ax.set_ylim(0.8, 3e9); ax.set_yticks([1, 1e2, 1e4, 1e6, 1e8])
    ax.set_xlabel(r'$r_{\rm CH}$ (Å)', labelpad=1); ax.set_ylabel('C–H bonds per 0.04 Å')
    ax.text(-0.20, 1.02, ('(c)', '(f)')[row], transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='left')
    ax.text(0.0, 1.02, 'C–H bond lengths', transform=ax.transAxes, fontsize=7.5, va='bottom', ha='left')
    lg = [f'{lab_} ({ntr[k]:,})' for k, lab_, _ in SRC]
    leg = ax.legend([Patch(facecolor=c_, lw=0) for _, _, c_ in SRC], lg, loc='upper right', frameon=False, handlelength=1.0,
                    borderaxespad=0.1, labelspacing=0.2, fontsize=6.6, title=f'training set ({n_train:,})', title_fontsize=6.6)
    leg._legend_box.align = 'left'
fig.savefig(OUT + 'fig02_data_v1.pdf')
print('[fig02_data_v1] overlapping text pairs:', find_overlapping_text(fig))
