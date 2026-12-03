#!/usr/bin/env python3
"""IR and velocity spectra from gas-monomer TRPMD/classical runs (run_trpmd_gas.sh output).

usage: python spectra.py OUT.npz RUNDIR [RUNDIR ...]   [--discard-ps 5] [--dt-fs 0.25] [--stride 8] [--maxlag-ps 2]

IR: mu(t) = bead average of the mp2clean E3x dipole (e*A) over all bead positions (pos_*.xyz);
    I(w) ∝ FT[<mu_dot(0).mu_dot(t)>] (Kubo-transformed for TRPMD; classical for P=1), Hann window over maxlag.
VDOS: FT[<v_c(0).v_c(t)>] of the centroid velocities, per element (H/D, C, Cl).
Spectra are averaged over runs (equal weight); per-run spectra are kept for the run-to-run spread.
"""
import argparse, glob, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("runs", nargs="+")
ap.add_argument("--discard-ps", type=float, default=5.0); ap.add_argument("--dt-fs", type=float, default=0.25)
ap.add_argument("--stride", type=int, default=8); ap.add_argument("--maxlag-ps", type=float, default=2.0)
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
def dip_batch(R):  # R (B,5,3) -> (B,3) e*A
    def one(r):
        out = model.apply({"params": params}, r.astype(jnp.float32), jnp.asarray(Z, jnp.int32), jnp.zeros(1), jnp.ones(1), dst, src,
                          batch_segments=jnp.zeros(n, jnp.int32), batch_size=1, atom_mask=jnp.ones(n, jnp.float32),
                          edge_mask=jnp.ones(len(dst), jnp.float32))
        return out["multipoles"][0, 1:4] @ Mirr
    return jax.vmap(one)(R)


def read_xyz(path):
    """All frames of an i-PI xyz trajectory of the 5-atom monomer -> (T,5,3)."""
    with open(path) as f:
        lines = f.read().split("\n")
    fr = []
    for i in range(0, len(lines) - 6, 7):
        if not lines[i].strip():
            break
        fr.append([[float(x) for x in lines[i + 2 + k].split()[1:4]] for k in range(5)])
    return np.asarray(fr)


def acf_spectrum(x, dt_fs, maxlag):
    """x (T,d): <x(0).x(t)> up to maxlag, Hann-windowed, cosine transform -> (w_cm, S)."""
    T = len(x); nfft = 1 << int(np.ceil(np.log2(2 * T)))
    X = np.fft.rfft(x - x.mean(0), n=nfft, axis=0)
    c = np.fft.irfft((X * X.conj()).real.sum(1), n=nfft)[:maxlag] / (T - np.arange(maxlag))
    c *= np.hanning(2 * maxlag)[maxlag:]
    S = np.fft.rfft(np.concatenate([c, c[-1:0:-1]])).real
    w = np.fft.rfftfreq(2 * maxlag - 1, d=dt_fs * 1e-15) / 2.99792458e10  # cm^-1
    return w, S


dts = a.dt_fs * a.stride; skip = int(round(a.discard_ps * 1000 / dts)); maxlag = int(round(a.maxlag_ps * 1000 / dts))
res = {"ir": [], "vdos_H": [], "vdos_C": [], "vdos_Cl": [], "runs": [], "nbeads": [], "length_ps": []}
for rd in a.runs:
    pf = sorted(glob.glob(os.path.join(rd, "sim.pos_*.xyz")))
    if not pf:
        print("no bead trajectories in", rd); continue
    beads = [read_xyz(p) for p in pf]; T = min(len(b) for b in beads)
    R = np.stack([b[:T] for b in beads], 1)[skip:]                     # (T,P,5,3)
    Rf = R.reshape(-1, 5, 3); CH = 256; pad = (-len(Rf)) % CH
    Rp = np.concatenate([Rf, np.repeat(Rf[-1:], pad, 0)]) if pad else Rf          # fixed chunk shape: one compile
    mu = np.concatenate([np.asarray(dip_batch(jnp.asarray(Rp[i:i + CH]))) for i in range(0, len(Rp), CH)])[:len(Rf)]
    mu = mu.reshape(len(R), len(pf), 3).mean(1)
    mudot = np.gradient(mu, dts, axis=0)
    w, S = acf_spectrum(mudot, dts, maxlag); res["ir"].append(S)
    v = read_xyz(os.path.join(rd, "sim.vc.xyz"))[skip:T]
    for key, idx in (("vdos_H", [1, 2]), ("vdos_C", [0]), ("vdos_Cl", [3, 4])):
        res[key].append(acf_spectrum(v[:, idx].reshape(len(v), -1), dts, maxlag)[1])
    res["runs"].append(rd); res["nbeads"].append(len(pf)); res["length_ps"].append(len(R) * dts / 1000)
    print(f"{rd}: P={len(pf)} {len(R)*dts/1000:.1f} ps used, <|mu|>={np.linalg.norm(mu,axis=1).mean()*4.8032:.3f} D")
np.savez(a.out, w_cm=w, **{k: np.asarray(v) for k, v in res.items()})
for key in ("ir", "vdos_H"):
    S = np.mean(res[key], 0); band = (w > 1800) & (w < 3400)
    pk = w[band][np.argsort(S[band])[-1]]
    print(f"{key}: strongest peak in 1800-3400 cm-1 at {pk:.0f} cm-1 (mean of {len(res[key])} runs)")
