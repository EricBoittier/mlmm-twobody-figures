"""Step 2: extract whole-molecule centroids, CGenFF-charge dipoles and C=O unit vectors from the stored NVT trajectories
(ML/MM aco_nvt_long: 225 frames x 4 ps, t = 104..1000 ps, analysis window = t >= 604 ps as in s12_dielectric; full CGenFF aco266_32A_nvt300: 1 ps frames, stride 4).
Writes data/ordering_frames_{mlmm,cgenff}.npz (small float32 arrays; the figure script reads only these)."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, __import__('os').environ['MLMM_ROOT'] + '/analysis/dielectric')
import traj_io
OUT = Path(__file__).resolve().parents[1]/'data'
reg = traj_io.registry()
for name, tag, stride in (('aco_nvt_long', 'mlmm', 1), ('cgenff_aco266_32A_nvt300', 'cgenff', 4)):
    t = reg[name]; frames = np.arange(0, t.nf, stride)
    X = t.loader(slice(0, t.nf))[frames] if t.nf < 3000 else None
    q = t.charges; names = t.names
    com = X.mean(2)                                         # centroid (as in gk_r)
    mu = (q[None, None, :, None]*(X - com[:, :, None])).sum(2)  # e A
    iO = names.index('O1'); iC = names.index('C1')
    co = X[:, :, iO] - X[:, :, iC]; co /= np.linalg.norm(co, axis=-1, keepdims=True)
    print(name, X.shape, 'T', t.T_K, 'box', t.box[0], 't0', t.t_ps[frames[0]], 'mean|mu| D', np.linalg.norm(mu, axis=-1).mean()*4.80320, 'cos(mu,CO) mean', (mu*co).sum(-1).mean()/np.linalg.norm(mu, axis=-1).mean())
    np.savez_compressed(OUT/f'ordering_frames_{tag}.npz', com=com.astype(np.float32), mu=mu.astype(np.float32), co=co.astype(np.float32), box=np.asarray(t.box[frames], np.float32),
                        t_ps=np.asarray(t.t_ps[frames]), T_K=t.T_K, engine=t.engine, electrostatics=t.electrostatics, traj=name)
