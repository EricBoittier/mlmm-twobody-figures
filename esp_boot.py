"""Conformer-level bootstrap of binned rms ESP errors (unit of resampling = the 120 liquid acetone conformers, NOT grid points).
binned_rms_boot(conf, bin_idx, err, nbin): returns est, lo, hi (2.5/97.5 %) and the bootstrap replicates (B, nbin)."""
import numpy as np
def binned_rms_boot(conf, bin_idx, err, nbin, B=400, seed=0, mask=None):
    conf = np.asarray(conf); uc = np.unique(conf); ci = np.searchsorted(uc, conf)
    ok = (bin_idx >= 0) & (bin_idx < nbin) & (np.ones_like(bin_idx, bool) if mask is None else mask)
    SS = np.zeros((len(uc), nbin)); N = np.zeros((len(uc), nbin))
    np.add.at(SS, (ci[ok], bin_idx[ok]), err[ok] ** 2); np.add.at(N, (ci[ok], bin_idx[ok]), 1)
    est = np.sqrt(SS.sum(0) / np.maximum(N.sum(0), 1)); est[N.sum(0) < 1] = np.nan
    rng = np.random.default_rng(seed); W = rng.multinomial(len(uc), np.ones(len(uc)) / len(uc), size=B).astype(float)
    rep = np.sqrt((W @ SS) / np.maximum(W @ N, 1))
    return est, np.nanpercentile(rep, 2.5, axis=0), np.nanpercentile(rep, 97.5, axis=0), rep
