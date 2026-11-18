"""Step 4b: the same E_i / r_CO test on 30 stored full-CGenFF liquid frames (NVE IR run, s2 position cache), for the ML/MM-vs-CGenFF comparison.
Output data/coupling_cgenff.npz (frames, E (30,266), r_CO (30,266))."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import envlib
R = Path('/mmhome/boittier/home/metatomic-runs'); D = Path(__file__).resolve().parents[1]/'data'
X = np.load(R/'handoff/pbc_mlmm_2026-09-26/data/s2_dipoles/cgenff_aco_liquid_pos.npy', mmap_mode='r'); nf = X.shape[0]; print('cgenff frames', X.shape)
idx = np.linspace(2500, nf-1, 30).round().astype(int)
E = []; r = []; P = []
for f in idx:
    x = np.asarray(X[f], np.float64).reshape(266, 10, 3); x = x[:, :1]+(x-x[:, :1]-32.0*np.round((x-x[:, :1])/32.0))
    E.append(envlib.energies(x)); r.append(np.linalg.norm(x[:, 0]-x[:, 1], axis=-1)); P.append(x.astype(np.float32))
E = np.array(E); r = np.array(r)
np.savez_compressed(D/'coupling_cgenff.npz', frame=idx, E=E.astype(np.float32), r_CO=r.astype(np.float32))
print('CGenFF <E_i>', E.mean(), ' -E/2+RT(303K)', -E.mean()/2+0.0019872*303, ' <rCO>', r.mean(), ' r(E,rCO)', np.corrcoef(E.ravel(), r.ravel())[0, 1], 'slope A/kcal', np.polyfit(E.ravel(), r.ravel(), 1)[0])
