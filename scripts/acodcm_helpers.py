"""Helpers vendored from the original analysis directory (acodcm_store/analyze.py), reduced to the functions the figure
scripts use: trajectory loading, whole-molecule centres of mass and the FFT mean-squared displacement."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# NOTE: the original analysis module (analyze.py) set these global rcParams at import time, and the SI figure script imports it in
# figure S06; every SI figure drawn after S06 in the same process (S10, S11, ...) therefore carries this styling in the manuscript
# PDFs. The side effect is reproduced here on purpose so that the reproduced PDFs match the published ones.
from figstyle import ROLE
INK, INK2, GRID = ROLE["ink"], ROLE["ink2"], ROLE["grid"]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 160, "lines.linewidth": 1.6,
})

S = Path(__file__).resolve().parent.parent / "data" / "analysis" / "acodcm_store"
DIR = S / "exp_ir"


def traj(name):
    p = S / "traj" / f"{name}.npz"
    if not p.exists():
        return None
    return dict(np.load(p, allow_pickle=True))


def whole_com(pos, box, resid, masses):
    """Molecule COMs with each molecule made whole about its first atom (MIC)."""
    nres = resid.max() + 1
    first = np.zeros(nres, int)
    first[resid[::-1]] = np.arange(resid.size)[::-1]
    d = pos - pos[first[resid]]
    d -= box * np.round(d / box)
    w = masses[:, None]
    com = np.zeros((nres, 3))
    np.add.at(com, resid, (pos[first[resid]] + d) * w)
    return com / np.bincount(resid, weights=masses)[:, None]


def unwrap_com(tj, sel):
    box = tj["box"][sel].astype(float)
    coms = np.array([whole_com(tj["pos"][f].astype(float), box[i], tj["resid"], tj["masses"])
                     for i, f in enumerate(np.where(sel)[0])])
    d = np.diff(coms, axis=0)
    d -= box[1:, None, :] * np.round(d / box[1:, None, :])
    return np.concatenate([coms[:1], coms[:1] + np.cumsum(d, axis=0)]), box


def msd_fft(x):
    """MSD(lag) averaged over molecules and time origins; x: (nt, nmol, 3)."""
    nt = x.shape[0]
    D = np.square(x).sum(-1)
    D = np.append(D, np.zeros((1, x.shape[1])), axis=0)
    Q = 2 * D.sum(0)
    S1 = np.zeros((nt, x.shape[1]))
    for m in range(nt):
        Q = Q - D[m - 1] - D[nt - m]
        S1[m] = Q / (nt - m)
    F = np.fft.rfft(x, n=2 * nt, axis=0)
    ac = np.fft.irfft(F * F.conj(), axis=0)[:nt].sum(-1) / (nt - np.arange(nt))[:, None]
    return (S1 - 2 * ac).mean(1)
