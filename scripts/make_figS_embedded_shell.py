"""SI Fig. S2 (si:fig:embedded): embedded-shell QM calculation for 120 liquid acetone conformers; out/figS_embedded_shell.pdf.
(a) |mu| embedded / |mu| gas (QM); (b) least-squares far-field scale (r >= 6 A) of the model ESP onto the embedded QM ESP for
CGenFF and the fine-tuned DCMnet n=3, n=4 charges (mean +- SE over 120 conformers).
Source: <manuscript>/analysis/check_items_2026-11-19/make_embedded_fig.py (manuscript commit 5b15fa4). Plotting code unchanged except
input paths (data/), output (out/) and the palette import (figstyle.ROLE, same hex values). Note: the bar colours of (b) are kept as
in the published figure (CGenFF caramel, n=3 teal, n=4 moss), i.e. they do not follow the ROLE semantics used elsewhere (cgenff = teal).
Data:
  data/figdata/embedded_shell/embed_dipoles.npz     mug, mue: gas and embedded QM dipoles (D), from analysis/dcmnet_rescore/v2/embed_summary.npz
  data/figdata/embedded_shell/embedded_scales.json  far-field scales, from extract/fig03_figS_fq_embedded/embedded_scales.py (needs the
                                                    per-conformer embedded ESP grids qm_embed/emb_*.npz, not shipped)
"""
import json, os, sys
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from figstyle import ROLE
D = REPO / 'data/figdata/embedded_shell'
R = json.load(open(D / 'embedded_scales.json')); S = np.load(D / 'embed_dipoles.npz')
ink, car, teal, moss = ROLE['ink'], ROLE['mlmm'], ROLE['cgenff'], ROLE['jaxmd']
ra = np.linalg.norm(S['mue'], axis=1) / np.linalg.norm(S['mug'], axis=1)
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': ink, 'text.color': ink, 'axes.labelcolor': ink, 'xtick.color': ink, 'ytick.color': ink})
f, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1, 1.1]))
a.hist(ra, bins=np.arange(0.98, 1.42, 0.03), color=teal, edgecolor='white')
a.axvline(ra.mean(), color=car, lw=1.6)
a.set_xlim(0.95, 1.5); a.text(1.48, 20, f'mean {ra.mean():.2f}', color=car, ha='right', va='top', fontsize=8)
a.set_xlabel(r'$|\mu|$ embedded / $|\mu|$ gas (QM)'); a.set_ylabel('conformers'); a.set_title('(a) 120 liquid conformers', loc='left', fontsize=9)
names = ['CGenFF', 'fine-tuned\nn=3', 'fine-tuned\nn=4']; keys = ['cgenff', 'ft_n3', 'ft_n4']; cols = [car, teal, moss]
v = [R[k]['mean'] for k in keys]; e = [R[k]['se'] for k in keys]
b.bar(range(3), v, yerr=e, color=cols, capsize=3, ecolor=ink, width=0.65); b.axhline(1, color=ink, lw=0.8, ls='--')
for i, x in enumerate(v): b.text(i, 0.45, f'{x:.2f}', ha='center', fontsize=9, color='white')
b.set_xticks(range(3)); b.set_xticklabels(names, fontsize=8); b.set_ylim(0, 1.25); b.set_ylabel('far-field scale (r $\\geq$ 6 Å)')
b.set_title('(b) model vs embedded QM potential', loc='left', fontsize=9)
for x in (a, b): x.spines[['top', 'right']].set_visible(False)
f.tight_layout(); os.makedirs(REPO / 'out', exist_ok=True)
f.savefig(REPO / 'out/figS_embedded_shell.pdf')
print({k: R[k] for k in keys}, 'emb/gas mean', ra.mean())
