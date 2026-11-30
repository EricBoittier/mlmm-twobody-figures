"""POV-Ray snapshots of water/methanol slab mixing (K_ow model, replica r0): NVT frames at 1 (demixed start), 100, 500 and 1500 ps. Water: red; methanol: grey. Output data/renders/mix_<t>ps.png."""
import os, sys; W = os.environ['MLMM_ROOT'] + '/analysis/mixing_rerun_22Nov'; os.environ['RENDER_WORK'] = W + '/_pov'; os.makedirs(W + '/_pov', exist_ok=True)
sys.path.insert(0, os.environ['PAPER'] + '/renders')
import make_renders as R, numpy as np, h5py
from pathlib import Path
from ase.io import read
from ase import Atoms
R.OUT = Path(sys.argv[1] if len(sys.argv) > 1 else 'data/renders').resolve(); R.OUT.mkdir(parents=True, exist_ok=True)
L = read(W + '/boxes/slabm_L32_s0.extxyz').cell.lengths()[0]
h = h5py.File(W + '/runs/md_slabm_L32_s0_m_nvt_r0/pbc_nvt_jaxmd_nvt.h5', 'r'); Z = np.array(h.attrs['atomic_numbers']); t = h['time_ps'][:]
mols = []; i = 0
while i < len(Z): n = 3 if Z[i] == 8 and i + 2 < len(Z) and Z[i + 1] == 1 and Z[i + 2] == 1 else 6; mols.append((i, i + n)); i += n
assert all((sorted(Z[a:b]) == [1, 1, 8] or sorted(Z[a:b]) == [1, 1, 1, 1, 6, 8]) for a, b in mols), 'molecule table'
for tp in (1, 100, 500, 1500):
    X = h['positions'][int(np.argmin(abs(t - tp)))].astype(float)
    o = np.zeros(len(Z), int)
    for a, b in mols:                                  # whole molecules, wrapped by their first atom
        d = X[a:b] - X[a]; d -= L * np.round(d / L); X[a:b] = X[a] - L * np.floor(X[a] / L) + d
    bonds = [(p, q) for a, b in mols for p in range(a, b) for q in range(p + 1, b) if np.linalg.norm(X[p] - X[q]) < (1.25 if 1 in (Z[p], Z[q]) else 1.65) and not (Z[p] == 1 and Z[q] == 1)]
    at = Atoms(numbers=Z, positions=X - L / 2, cell=[L] * 3, pbc=True); col, rad, tr = R.style(Z, 0.95); col = [tuple(c) for c in col]; rad = list(rad)
    for a, b in mols:
        for k in range(a, b):
            if b - a == 6: col[k] = (0.42, 0.44, 0.47) if Z[k] != 1 else (0.60, 0.62, 0.64); rad[k] *= 1.25
            else: col[k] = (0.80, 0.13, 0.08) if Z[k] == 8 else (0.93, 0.62, 0.58); rad[k] *= 1.35
    R.render(f'mix_{tp}ps', at, bonds, col, rad, tr, 900, meta=dict(source=f'slabm_L32_s0 r0, t={tp} ps', box_length_A=float(L), n_water=sum(b - a == 3 for a, b in mols), n_methanol=sum(b - a == 6 for a, b in mols)))
    print(tp, 'ok', len(mols))
