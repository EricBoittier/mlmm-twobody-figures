"""CGenFF-form intermolecular nonbonded energy per molecule (charges + LJ of acetone from par_all36_cgenff.prm; real-space, centroid switch 10->12 A)."""
import numpy as np
L = 32.0; KC = 332.0716; RON, ROFF = 10.0, 12.0
q = np.array([-0.48, 0.40, -0.23, -0.23] + [0.09]*6)                     # ACO: O1 C1 C2 C3 H x6
eps = np.array([0.050, 0.090, 0.078, 0.078] + [0.024]*6)                 # kcal/mol  OG2D3 CG2O5 CG331 HGA3
rmh = np.array([1.70, 2.00, 2.05, 2.05] + [1.34]*6)                      # Rmin/2 (A)
def taper(R):
    x = np.clip((R-RON)/(ROFF-RON), 0, 1); return 1 - x*x*x*(10 - 15*x + 6*x*x)
def energies(X):
    """X (266,10,3) whole molecules -> E_i (266,) kcal/mol, sum over all partners within ROFF (centroid distance)."""
    n = len(X); com = X.mean(1); dc = com[:, None]-com[None]; dc -= L*np.round(dc/L); Rc = np.linalg.norm(dc, axis=-1); sh = (com[:, None]-com[None]) - dc
    rm = rmh[:, None]+rmh[None, :]; e = np.sqrt(eps[:, None]*eps[None, :]); Ei = np.zeros(n)
    for i in range(n):
        nb = np.where((Rc[i] < ROFF) & (np.arange(n) != i))[0]; Xj = X[nb] + sh[i, nb][:, None, :]
        r = np.linalg.norm(X[i][None, :, None, :]-Xj[:, None, :, :], axis=-1); s6 = (rm[None]/r)**6
        Ei[i] = (((KC*q[None, :, None]*q[None, None, :]/r) + e[None]*(s6*s6 - 2*s6)).sum((1, 2))*taper(Rc[i, nb])).sum()
    return Ei
