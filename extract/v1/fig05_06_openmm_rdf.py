"""Provenance only: OpenMM stock-CGenFF RDF curves, SEs (over 3 replicas) and first maxima for Fig. 5/6(b) ->
data/figdata/v1_fig05|v1_fig06/rdf_openmm.csv and peaks_openmm.csv (model/series openmm_nvt = NVT at the experimental-density 32 A box, openmm_npt = stock 10 ns NpT).
Source: metatomic-runs/analysis/cgenff_openmm_2026-12-06/{rdf_openmm_perrep.npz, results_rdf.json} (rdf_openmm.py; estimators as the CHARMM numbers: DCM 0.02 A bins,
5-bin running mean + find_peaks; acetone 0.1 A bins, argmax r>=2 A, O-H(methyl) first local max above 0.3).  Maxima = mean over the 3 replicas of the per-replica maxima."""
import csv, json, os
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]; A = Path(os.environ.get("MLMM_ROOT", os.path.expanduser("~/metatomic-runs"))) / "analysis/cgenff_openmm_2026-12-06"
Z = np.load(A / 'rdf_openmm_perrep.npz'); RES = json.load(open(A / 'results_rdf.json'))
for mol, D, keys, pre in (('dcm', REPO / 'data/figdata/v1_fig05', ['CC', 'ClCl', 'HCl'], 'g_'), ('aco', REPO / 'data/figdata/v1_fig06', ['CC', 'OH', 'OO'], '')):
    dr = 0.02 if mol == 'dcm' else 0.1; rows = []; prow = []
    for ens in ('nvt', 'npt'):
        G = {k: Z[f'stock_{mol}_{ens}__{k}'] for k in keys}; nb = G[keys[0]].shape[1]; r = (np.arange(nb) + 0.5) * dr
        for i in range(nb):
            rows.append([f'openmm_{ens}', f'{r[i]:.3f}'] + [f'{G[k][:, i].mean():.5f}' for k in keys] + [f'{G[k][:, i].std(ddof=1) / np.sqrt(3):.5f}' for k in keys])
        R = RES[f'stock_{mol}_{ens}']
        for k in keys: prow.append([f'openmm_{ens}', pre + k, f"{R[k]['mean'][0]:.4f}", f"{R[k]['mean'][1]:.5f}"])
    with open(D / 'rdf_openmm.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['model', 'r_A'] + [pre + k for k in keys] + ['se_' + k for k in keys]); w.writerows(rows)
    with open(D / 'peaks_openmm.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['series', 'pair', 'r1_A', 'g1']); w.writerows(prow)
    print(mol, len(rows))
