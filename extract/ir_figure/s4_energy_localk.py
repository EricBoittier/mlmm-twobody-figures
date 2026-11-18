"""Step 4: per-molecule intermolecular nonbonded energy (CGenFF charges + LJ, the MM term of the hybrid; real-space, molecular switch on the centroid distance RON->ROFF, default 10->12 A like the CGenFF cutoff) on the 30 stored localk frames, for all 266 molecules,
joined to the per-molecule local C=O force constants / bond lengths of the 16 sampled molecules (results/epi/localk_prod_v2_best.json).
E_i = 1/2? NO: E_i here = sum_j E_ij (full pair sum seen by molecule i); the liquid mean intermolecular energy per molecule is <E_i>/2.
The ML first-shell two-body correction of the real hybrid is NOT included (CPU model evaluation not done): see PATCH_PROPOSAL / README.
Output: data/localk_energy_table.csv (480 rows), data/localk_energy_summary.json."""
import json, numpy as np
from pathlib import Path
D = Path(__file__).resolve().parents[1]/'data'; L = 32.0
z = np.load(D/'localk_frames.npz'); P = z['pos'].astype(np.float64)       # (30,266,10,3)
q = np.array([-0.48, 0.40, -0.23, -0.23] + [0.09]*6)
# LJ: eps (kcal/mol), Rmin/2 (A): O OG2D3 ?, C CG2O5, CH3 CG331, H HGA3
LJ = {'O': (0.0, 0.0), 'C1': (0.090, 2.00), 'CH3': (0.078, 2.05), 'H': (0.024, 1.34)}
import sys
EPS_O, RM_O = float(sys.argv[1]), float(sys.argv[2])
eps = np.array([EPS_O, 0.090, 0.078, 0.078] + [0.024]*6); rmh = np.array([RM_O, 2.00, 2.05, 2.05] + [1.34]*6)
KC = 332.0716
RON, ROFF = float(sys.argv[3]), float(sys.argv[4])
def taper(R, ron=None, roff=None):
    ron = RON if ron is None else ron; roff = ROFF if roff is None else roff
    x = np.clip((R-ron)/(roff-ron), 0, 1); return 1 - x*x*x*(10 - 15*x + 6*x*x)       # quintic: 1 at ron, 0 at roff
rows = []; Eall = []
for f in range(P.shape[0]):
    X = P[f]; n = len(X); com = X.mean(1)
    dc = com[:, None]-com[None]; dc -= L*np.round(dc/L); Rc = np.linalg.norm(dc, axis=-1)
    # atom-atom MIC distances between all molecule pairs (use centroid-image shift so that atoms of j sit near i)
    sh = (com[:, None]-com[None]) - dc            # image shift to apply to molecule j
    Ei = np.zeros(n)
    for i in range(n):
        nb = np.where((Rc[i] < ROFF) & (np.arange(n) != i))[0]
        Xj = X[nb] + sh[i, nb][:, None, :]            # (m,10,3)
        d = X[i][None, :, None, :] - Xj[:, None, :, :]; r = np.linalg.norm(d, axis=-1)    # (m,10,10)
        ec = KC*q[None, :, None]*q[None, None, :]/r
        rm = rmh[:, None]+rmh[None, :]; e = np.sqrt(eps[:, None]*eps[None, :]); s6 = (rm[None]/r)**6
        el = e[None]*(s6*s6 - 2*s6)
        Ei[i] = ((ec+el).sum((1, 2))*taper(Rc[i, nb])).sum()
    Eall.append(Ei)
Eall = np.array(Eall)                                # (30,266) kcal/mol
mu_red = float(z['mu_red']); CONV = 9648.533212; THZ = 33.35641
for f in range(P.shape[0]):
    for m, k, rc in zip(z['mols'][f], z['k_i'][f], z['r_CO'][f]):
        rows.append((int(z['frame'][f]), int(m), float(Eall[f, m]), float(k), float(rc), float(np.sqrt(k*CONV/mu_red)/(2*np.pi)*THZ)))
import csv
with open(D/'localk_energy_table.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['frame', 'mol', 'E_i_kcal', 'k_i_eV_A2', 'r_CO_A', 'nu_local_cm1']); w.writerows(rows)
np.save(D/'localk_E_all.npy', Eall.astype(np.float32))
rco_all = np.linalg.norm(P[:, :, 0]-P[:, :, 1], axis=-1)
np.savez_compressed(D/'coupling_mlmm.npz', frame=z['frame'], E=Eall.astype(np.float32), r_CO=rco_all.astype(np.float32), sampled_mols=z['mols'], k_gas_mean=z['k_gas_mean'], nu_gas_local=z['nu_gas_local'], shift_local=z['shift_local'])
RT = 0.0019872043*302.45
nblk = 5; fm = Eall.mean(1); blk = np.array([b.mean() for b in np.array_split(fm, nblk)])
print('eps_O,Rmin/2_O', EPS_O, RM_O, ' <E_i> =', Eall.mean(), ' +- frame-SE', fm.std(ddof=1)/np.sqrt(len(fm)), ' -<E_i>/2+RT =', -Eall.mean()/2+RT)
json.dump(dict(E_i_mean=float(Eall.mean()), E_i_se_frames=float(fm.std(ddof=1)/np.sqrt(len(fm))), minus_half_plus_RT=float(-Eall.mean()/2+RT), RT=RT, T_liq=302.45, n_frames=30, n_mol=266,
               ron=RON, roff=ROFF, lj=dict(eps=eps.tolist(), rmin_half=rmh.tolist())), open(D/'localk_energy_summary.json', 'w'), indent=1)
