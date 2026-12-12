"""Fig. 1(d) v1: 1 ns NVE runs of the final RI-MP2 models (recreate rows F16-F19) -> data/figdata/v1_fig01/nve_mp2_<mol>_<prec>.csv
in the format of figdata/pbc_charges_ir/pbc_c_nve_drift_rep_*.csv ([Etot(t)-Etot(0)]/n_mol in kcal/mol per molecule, t in ns).
F16 (DCM, float32 ML) and F19 (DCM, float64 ML) start from the same F16 NVT state; F17/F18 likewise for acetone.
F18 was killed at the 30 h limit at 375 ps; its continuation F18c (6 x 105 ps, chained from the F18 t=375 ps frame) is stitched on
(t_total = 375 ps + segment time) so F18 covers 1005 ps (complete=1)."""
import h5py, numpy as np
from pathlib import Path
import os
RC = Path(os.environ['MLMM_ROOT']) / 'analysis/mp2_dataset_2026-12-02/recreate/runs'   # MLMM_ROOT = directory holding the raw runs (cluster side; provenance only)
OUT = Path(__file__).resolve().parents[2] / 'data/figdata/v1_fig01'
EVK = 23.060548
for liq, mol, n, tag, prec, sub in (('DCM', 'dcm', 308, 'F16', 'f32', 'dcm_final_s2/F16_dcm308/nve001'),
                                    ('DCM', 'dcm', 308, 'F19', 'x64', 'dcm_final_s2/F19_dcm308/nve000'),
                                    ('acetone', 'aco', 266, 'F17', 'f32', 'aco_final_s0/F17_aco266/nve001'),
                                    ('acetone', 'aco', 266, 'F18', 'x64', 'aco_final_s0/F18_aco266/nve000')):
    h = h5py.File(RC / sub / 'pbc_nve_jaxmd_nve.h5', 'r')
    t = np.array(h['time_ps']); E = np.array(h['total_energy']); T = np.array(h['temperature'])
    if tag == 'F18':   # stitch continuation segments F18c/nve000..005 (each restarts at t=0 from the previous last frame)
        for i in range(6):
            g = h5py.File(RC / f'aco_final_s0/F18c_aco266/nve{i:03d}/pbc_nve_jaxmd_nve.h5', 'r')
            t = np.concatenate([t, t[-1] + np.array(g['time_ps'])]); E = np.concatenate([E, np.array(g['total_energy'])])
            T = np.concatenate([T, np.array(g['temperature'])])
        sub += ' + aco_final_s0/F18c_aco266/nve000-005'
    t = np.concatenate([[0.0], t]) if t[0] > 0 else t
    E = np.concatenate([[E[0]], E]) if len(E) < len(t) else E; T = np.concatenate([[T[0]], T]) if len(T) < len(t) else T
    y = (E - E[0]) * EVK / n; comp = int(t[-1] >= 999.0)
    hdr = (f'# engine=JAX-MD RI-MP2; run=mp2_{tag}_{prec}; path=fast {"float64" if prec == "x64" else "float32"} ML, final RI-MP2 model '
           f'(recreate row {tag}, {sub}); t_end_ps={t[-1]:.2f}; complete={comp}; [Etot(t)-Etot(0)]/n_mol (kcal/mol per molecule; n_mol={n}); '
           f'NVE dt=0.5 fs; every 0.25 ps record; instantaneous T (K).\n')
    with open(OUT / f'nve_mp2_{mol}_{prec}.csv', 'w') as f:
        f.write(hdr); f.write('liquid,t_ns,dE_per_mol_kcal,T_K\n')
        for a, b, c in zip(t / 1e3, y, T):
            f.write(f'{liq},{a:.5f},{b:.7f},{c:.3f}\n')
    print(tag, prec, len(t), f'{t[-1]:.1f} ps', 'complete' if comp else 'PARTIAL')
