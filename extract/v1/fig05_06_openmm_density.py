"""Provenance only: cut the OpenMM stock-CGenFF density traces of Fig. 5 (DCM) and Fig. 6 (acetone) into
data/figdata/v1_fig05|v1_fig06/density_cgenff_openmm.csv (kept ALONGSIDE density_cgenff.csv = the single CHARMM replica of fig05_06_build_figdata.py).
Also density_cgenff_openmm_fswitch.csv: same protocol with the CHARMM force switch (vfswitch 10-12 A) for LJ (fswitch_2026-12-06/runs_r*/*/d00_r2*, job array 280462).
Source: metatomic-runs/analysis/ljfit_2026-12-03/cgenff/stock_long_2026-12-06/runs_r{0,1,2}/{dcm,aco}/d00_r1{0,1,2}/T300.npz (job array 280446):
stock CGenFF (lambda = 1) in OpenMM, 32 A box (308 DCM / 266 acetone), MC barostat, LangevinMiddle, 2 fs, HBonds constraints, 10 ns NpT at 300 K, 1 atm,
1 ps samples; t = 0 is the start of NpT after the 50 ps NVT prep (Veq_nm3 = the discarded first 1000 ps, npt_V_nm3 = production).  Columns:
model, replica, t_ps, rho_g_cm3, plus meta rows in density_openmm_meta.csv (discard_ps, n_mol, engine)."""
import csv, json, os
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("MLMM_ROOT", os.path.expanduser("~/metatomic-runs")))
SL = ROOT / "analysis/ljfit_2026-12-03/cgenff/stock_long_2026-12-06"
NA = 0.602214076
SETS = [('density_cgenff_openmm.csv', 'cgenff_openmm', lambda mol, r: SL / f'runs_r{r}/{mol}/d00_r1{r}/T300.npz', 'o'),
        ('density_cgenff_openmm_fswitch.csv', 'cgenff_openmm_fswitch', lambda mol, r: ROOT / f'analysis/ljfit_2026-12-03/cgenff/fswitch_2026-12-06/runs_r{r}/{mol}/d00_r2{r}/T300.npz', 'f')]
for mol, D in (('dcm', REPO / 'data/figdata/v1_fig05'), ('aco', REPO / 'data/figdata/v1_fig06')):
    for fn, model, path, pre in SETS:
        rows = []
        if not all(path(mol, r).exists() for r in range(3)): print('missing', mol, model); continue
        for r in range(3):
            z = np.load(path(mol, r)); meta = json.loads(str(z['meta']))
            V = np.concatenate([z['Veq_nm3'], z['npt_V_nm3']]); rho = meta['n_mol'] * meta['M_mol'] / (NA * V * 1e3)
            t = (np.arange(len(V)) + 1) * meta['sample_ps']
            rows += [[model, f'{pre}{r + 1}', f'{ti:.1f}', f'{ri:.5f}'] for ti, ri in zip(t, rho)]
            n = meta['n_mol']; disc = meta['npt_discard_ps']
        with open(D / fn, 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['model', 'replica', 't_ps', 'rho_g_cm3']); w.writerows(rows)
        print(mol, model, len(rows))
    with open(D / 'density_openmm_meta.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['key', 'value']); w.writerows([['discard_ps', disc], ['n_mol', n], ['engine', 'OpenMM 8 MC barostat, CGenFF']])
