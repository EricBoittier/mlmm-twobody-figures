"""POV-Ray renders of one liquid 20-mer per liquid (cluster 0 of refcheck_2026-11-17/clusters.npz), same style as renders/make_renders.py."""
import os, sys; os.environ['RENDER_WORK']='' + os.environ['MLMM_ROOT'] + '/analysis/mb20_qm_2026-11-30/_pov'; os.makedirs(os.environ['RENDER_WORK'],exist_ok=True)
sys.path.insert(0,'' + os.environ['PAPER'] + '/renders')
import make_renders as R, numpy as np
from pathlib import Path
from ase import Atoms
from ase.data import covalent_radii as rc
R.OUT=Path('data/renders')
c=np.load('' + os.environ['MLMM_ROOT'] + '/analysis/refcheck_2026-11-17/clusters.npz')
for m,n,nm in (('dcm',5,'dcm_20mer'),('aco',10,'aco_20mer')):
    k=int(np.argmin(c[m+'_rmax'])); Z,X=c[m+'_Z'][k],c[m+'_X'][k]; X=X-X.mean(0)
    b=[(i,j) for a in range(0,len(Z),n) for i in range(a,a+n) for j in range(i+1,a+n) if np.linalg.norm(X[i]-X[j])<1.2*(rc[Z[i]]+rc[Z[j]])]
    at=Atoms(numbers=Z,positions=X); col,rad,tr=R.style(Z,0.45); R.render(nm,at,b,col,rad,tr,900,meta=dict(source=f'clusters.npz {m} index {k}, tag {c[m+"_tag"][k]}',n_mol=20))
