"""Orientational ordering of liquid acetone from whole-molecule centroids and dipole vectors (ordering_frames_*.npz).
mu_i = sum_k q_k (r_k - centroid) with CGenFF charges (same definition as analysis/dielectric/analyze.py gk_r)."""
import numpy as np
RMAX = 15.0; DR = 0.25
EDGES = np.arange(0.0, RMAX + 1e-9, DR)

def frame_hist(com, mu, box):
    """histograms over ordered pairs i != j of one frame: counts, sum cos, sum P2, sum mu_i.mu_j, n(cos<-.5), n(cos>.5)"""
    n = len(com); d = com[:, None] - com[None]; d -= box*np.round(d/box); r = np.linalg.norm(d, axis=-1)
    iu = np.triu_indices(n, 1); r = r[iu]
    dots = (mu@mu.T)[iu]; mag = np.linalg.norm(mu, axis=-1); c = dots/(mag[:, None]*mag[None])[iu]
    out = []
    for w in (np.ones_like(r), c, 1.5*c**2-0.5, dots, (c < -0.5).astype(float), (c > 0.5).astype(float)):
        out.append(2*np.histogram(r, EDGES, weights=w)[0])      # x2: ordered pairs
    return np.array(out), float((mag**2).mean()), n

def block_stats(com, mu, box, nblk=5):
    nf = len(com); B = np.array_split(np.arange(nf), nblk); res = []
    for idx in B:
        H = 0; m2 = 0
        for f in idx:
            h, m, n = frame_hist(com[f].astype(np.float64), mu[f].astype(np.float64), box[f].astype(np.float64)); H = H+h; m2 += m
        res.append((H/len(idx), m2/len(idx), n))
    return res

def curves(res, rho):
    """per-block curves; returns dict of arrays (nblk, nbins) + shell centres"""
    rc = 0.5*(EDGES[1:]+EDGES[:-1]); vol = 4/3*np.pi*(EDGES[1:]**3-EDGES[:-1]**3)
    out = {k: [] for k in ('g', 'g1', 'g2', 'GK', 'anti', 'par', 'anti_frac', 'par_frac')}
    for H, m2, n in res:
        cnt = H[0]; safe = np.where(cnt > 0, cnt, np.nan)
        out['g'].append(cnt/n/(rho*vol)); out['g1'].append(H[1]/safe); out['g2'].append(H[2]/safe)
        out['GK'].append(1 + np.cumsum(H[3]/n)/m2); out['anti_frac'].append(H[4]/safe); out['par_frac'].append(H[5]/safe)
        out['anti'].append(np.cumsum(H[4]/n)); out['par'].append(np.cumsum(H[5]/n))
    return rc, {k: np.array(v) for k, v in out.items()}
