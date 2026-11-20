import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import ordering_lib as ol
D = Path(__file__).resolve().parents[1]/'data'
for tag in ('mlmm', 'cgenff'):
    z = np.load(D/f'ordering_frames_{tag}.npz'); n = z['com'].shape[1]; rho = n/np.prod(z['box'][0])
    res = ol.block_stats(z['com'], z['mu'], z['box']); rc, c = ol.curves(res, rho)
    np.savez(D/f'ordering_curves_{tag}.npz', rc=rc, **c)
    i = np.argmin(abs(rc-15.25)); 
    # first-shell: RDF minimum after first peak
    gm = c['g'].mean(0); pk = np.argmax(gm[(rc > 3)&(rc < 8)])+np.argmax(rc > 3); mn = pk+np.argmin(gm[pk:pk+16]); print(tag, 'g peak', rc[pk], gm[pk], 'first min r', rc[mn], gm[mn])
    for r1 in (6.0, 7.0, rc[mn]):
        j = np.argmin(abs(rc+0.125-r1))
        a = c['anti'][:, j]; p = c['par'][:, j]; nn = np.array([np.cumsum(h[0]/nn_)[j] for h, m, nn_ in res])
        print(f'  r<{r1:.2f}: n_nb {nn.mean():.2f}  anti (cos<-.5)/mol {a.mean():.3f}+-{a.std(ddof=1)/5**.5:.3f}  frac {np.mean(a/nn):.3f}+-{np.std(a/nn,ddof=1)/5**.5:.3f}  par frac {np.mean(p/nn):.3f}+-{np.std(p/nn,ddof=1)/5**.5:.3f} (isotropic 0.25/0.25)')
    for r1 in (5.0, 7.0):
        j = np.argmin(abs(rc+0.125-r1)); g1 = np.cumsum  # noqa
    for r in (5.25, 6.25, 8.25, 10.25, 11.25, 14.75):
        j = np.argmin(abs(rc-r)); print(f'  r={rc[j]:.2f} GK {c["GK"][:,j].mean():.3f}+-{c["GK"][:,j].std(ddof=1)/5**.5:.3f}  g1 shell {np.nanmean(c["g1"][:,j]):.3f}  g2 shell {np.nanmean(c["g2"][:,j]):.3f}')
    print('  GK at L/2=16 -> end of table', c['GK'][:, -1].mean(), '+-', c['GK'][:, -1].std(ddof=1)/5**.5)
