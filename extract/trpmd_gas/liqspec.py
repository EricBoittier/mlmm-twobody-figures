#!/usr/bin/env python3
"""IR and velocity spectra of liquid DCM from TRPMD runs (308 molecules, atoms per molecule C,H,H,Cl,Cl).

usage: python liqspec.py OUT.npz RUNDIR [--discard-ps 2] [--maxlag-ps 2] [--nframes 0]

Dipoles: the gas-phase E3x mp2clean monomer dipole of each molecule (no induction: the liquid dipole is the sum of
monomer dipoles), bead-averaged (Kubo-transformed TRPMD correlation). Molecules are made whole by the minimum image
about their carbon. Two IR spectra:
  ir_self = sum over molecules of FT<mu_i_dot(0).mu_i_dot(t)>   (single-molecule term; best converged, used for peaks)
  ir_tot  = FT<M_dot(0).M_dot(t)>, M = sum_i mu_i              (collective; includes cross terms)
VDOS: FT<v(0).v(t)> of centroid velocities per element (H/D, C, Cl), summed over atoms.
"""
import argparse, glob, os, re, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("run")
ap.add_argument("--discard-ps", type=float, default=2.0); ap.add_argument("--maxlag-ps", type=float, default=2.0)
ap.add_argument("--nframes", type=int, default=0, help="limit frames per bead (smoke test)")
ap.add_argument("--chunk", type=int, default=16384)
ap.add_argument("--dipole-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dipole_e3x"))
a = ap.parse_args()
sys.path.insert(0, a.dipole_dir)
import jax, jax.numpy as jnp, e3x  # noqa: E402
import load_dipole as L  # noqa: E402

model, params = L.load(os.path.join(a.dipole_dir, "mp2clean"))
Z = np.array([6, 1, 1, 17, 17]); n = 5
dst, src = (jnp.asarray(x) for x in e3x.ops.sparse_pairwise_indices(n))
Mirr = jnp.asarray(np.linalg.inv(np.asarray(e3x.so3.tensor_to_irreps(jnp.eye(3), degree=1))))


@jax.jit
def dip_batch(R):  # (B,5,3) -> (B,3) e*A, same call as spectra.py (gas)
    def one(r):
        out = model.apply({"params": params}, r.astype(jnp.float32), jnp.asarray(Z, jnp.int32), jnp.zeros(1), jnp.ones(1), dst, src,
                          batch_segments=jnp.zeros(n, jnp.int32), batch_size=1, atom_mask=jnp.ones(n, jnp.float32),
                          edge_mask=jnp.ones(len(dst), jnp.float32))
        return out["multipoles"][0, 1:4] @ Mirr
    return jax.vmap(one)(R)


def read_traj(path, nmax=0):
    """i-PI xyz trajectory -> (T,N,3) float32 and the cell edge (cubic, from the first comment line)."""
    with open(path, "rb") as f:
        N = int(f.readline()); L0 = float(re.search(rb"abcABC\):\s+(\S+)", f.readline()).group(1)); f.seek(0)
        txt = f.read()
    lines = txt.split(b"\n"); T = len(lines) // (N + 2)
    if nmax: T = min(T, nmax)
    out = np.empty((T, N, 3), np.float32)
    for t in range(T):
        blk = lines[t * (N + 2) + 2:(t + 1) * (N + 2)]
        out[t] = np.array(b" ".join(blk).split(), dtype=object).reshape(N, 4)[:, 1:].astype(np.float32)
    return out, L0


def acf_spectrum(x, dt_fs, maxlag):
    """x (T,d): <x(0).x(t)> summed over d, Hann-windowed, cosine transform -> (w_cm, S). As spectra.py (gas)."""
    T = len(x); nfft = 1 << int(np.ceil(np.log2(2 * T)))
    X = np.fft.rfft(x - x.mean(0), n=nfft, axis=0)
    c = np.fft.irfft((X * X.conj()).real.sum(1), n=nfft)[:maxlag] / (T - np.arange(maxlag))
    c *= np.hanning(2 * maxlag)[maxlag:]
    S = np.fft.rfft(np.concatenate([c, c[-1:0:-1]])).real
    w = np.fft.rfftfreq(2 * maxlag - 1, d=dt_fs * 1e-15) / 2.99792458e10
    return w, S


def stride_fs(xml, name):
    s = open(xml).read(); dt = float(re.search(r"<timestep[^>]*>([\d.]+)<", s).group(1))
    return dt * int(re.search(rf"filename='{name}' stride='(\d+)'", s).group(1))


t0 = time.time(); rd = a.run
dpos, dvel = stride_fs(f"{rd}/input.xml", "pos"), stride_fs(f"{rd}/input.xml", "vc")
pf = sorted(glob.glob(f"{rd}/sim.pos_*.xyz")); P = len(pf)
skip = int(round(a.discard_ps * 1000 / dpos)); maxlag = int(round(a.maxlag_ps * 1000 / dpos))
mu_sum = None
for b, p in enumerate(pf):
    R, L0 = read_traj(p, a.nframes); R = R[skip:]; T, N, _ = R.shape; M = N // 5
    R = R.reshape(T, M, 5, 3)
    R = R[:, :, :1] + (R - R[:, :, :1]) - L0 * np.round((R - R[:, :, :1]) / L0)   # whole molecules (minimum image about C)
    Rf = R.reshape(-1, 5, 3); CH = a.chunk; pad = (-len(Rf)) % CH
    Rp = np.concatenate([Rf, np.repeat(Rf[-1:], pad, 0)]) if pad else Rf
    mu = np.concatenate([np.asarray(dip_batch(jnp.asarray(Rp[i:i + CH]))) for i in range(0, len(Rp), CH)])[:len(Rf)].reshape(T, M, 3)
    mu_sum = mu.astype(np.float64) if mu_sum is None else mu_sum[:T] + mu[:len(mu_sum)]
    print(f"bead {b}: {T} frames, L={L0:.4f} A, {time.time() - t0:.0f} s", flush=True)
mu = mu_sum / P; T = len(mu)
mudot = np.gradient(mu, dpos, axis=0)                                   # (T,M,3)
w, Sself = acf_spectrum(mudot.reshape(T, -1), dpos, maxlag)            # sum over molecules of self terms
_, Stot = acf_spectrum(mudot.sum(1), dpos, maxlag)
mol = [acf_spectrum(mudot[:, i], dpos, maxlag)[1] for i in range(0, mudot.shape[1])]   # per molecule, for a bootstrap
V, _ = read_traj(f"{rd}/sim.vc.xyz", int(round(a.nframes * dpos / dvel)) if a.nframes else 0)
V = V[int(round(a.discard_ps * 1000 / dvel)):]; Tv, N, _ = V.shape; V = V.reshape(Tv, N // 5, 5, 3)
mlv = int(round(a.maxlag_ps * 1000 / dvel)); res = {}
for key, idx in (("vdos_H", [1, 2]), ("vdos_C", [0]), ("vdos_Cl", [3, 4])):
    wv, res[key] = acf_spectrum(V[:, :, idx].reshape(Tv, -1), dvel, mlv)
np.savez(a.out, w_cm=w, ir_self=Sself, ir_tot=Stot, ir_mol=np.asarray(mol, np.float32), w_vdos_cm=wv, **res,
         run=os.path.basename(rd.rstrip("/")), nbeads=P, length_ps=T * dpos / 1000, dt_pos_fs=dpos, dt_vel_fs=dvel,
         mu_mean_D=np.linalg.norm(mu, axis=2).mean() * 4.8032)
band = (w > 1800) & (w < 3400); bv = (wv > 1800) & (wv < 3400)
print(f"{rd}: P={P} {T * dpos / 1000:.1f} ps used, <|mu|>={np.linalg.norm(mu, axis=2).mean() * 4.8032:.3f} D, "
      f"ir_self peak {w[band][np.argmax(Sself[band])]:.0f}, vdos_H peak {wv[bv][np.argmax(res['vdos_H'][bv])]:.0f} cm-1, {time.time() - t0:.0f} s")
