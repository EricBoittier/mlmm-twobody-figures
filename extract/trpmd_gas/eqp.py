#!/usr/bin/env python3
"""Equipartition check: per-molecule kinetic energy split into COM translation, rigid rotation and vibration.

usage: python eqp.py OUT.npz --vel V.xyz --pos P1.xyz [P2.xyz ...] [--apm 5] [--dt-fs 20] [--win-ps 1] [--fixcom]
  --vel: i-PI xyz trajectory of velocities (atomic units; velocities or v_centroid)
  --pos: i-PI xyz trajectory(ies) of positions in angstrom at the same frames; several files (beads) are averaged (centroid)
Temperatures per degree of freedom: COM 3N (-3 with --fixcom), rotation 3N, vibration 3*apm*N - 6N.
"""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--vel", required=True); ap.add_argument("--pos", nargs="+", required=True)
ap.add_argument("--apm", type=int, default=5); ap.add_argument("--dt-fs", type=float, default=20.0)
ap.add_argument("--win-ps", type=float, default=1.0); ap.add_argument("--fixcom", action="store_true")
a = ap.parse_args()
MASS = {"C": 12.011, "H": 1.00794, "D": 2.01410178, "Cl": 35.453}
AMU_ME = 1822.888486; KB_HA = 3.166811563e-6; BOHR_A = 0.529177210903


def frames(path):
    with open(path) as f:
        while True:
            line = f.readline()
            if not line.strip():
                return
            n = int(line); f.readline()
            rows = [f.readline().split() for _ in range(n)]
            yield [r[0] for r in rows], np.array([[float(x) for x in r[1:4]] for r in rows])


vel = frames(a.vel); pos = [frames(p) for p in a.pos]
Tc, Tr, Tv = [], [], []
m = None
for (el, v), *ps in zip(vel, *pos):
    if m is None:
        m = np.array([MASS[e] for e in el]); nmol = len(m) // a.apm; mm = m.reshape(nmol, a.apm)
        M = mm.sum(1)
        dof_c = 3 * nmol - (3 if a.fixcom else 0); dof_r = 3 * nmol; dof_v = 3 * a.apm * nmol - 6 * nmol
    x = np.mean([p[1] for p in ps], 0) / BOHR_A                                    # bohr
    v = v.reshape(nmol, a.apm, 3); x = x.reshape(nmol, a.apm, 3)
    w = mm[..., None] * AMU_ME                                                    # electron masses
    ktot = 0.5 * (w * v ** 2).sum()
    vc = (w * v).sum(1) / w.sum(1); kc = 0.5 * (w.sum(1)[:, 0] * (vc ** 2).sum(1)).sum()
    xc = (w * x).sum(1) / w.sum(1); r = x - xc[:, None]; u = v - vc[:, None]
    L = (w * np.cross(r, u)).sum(1)                                               # (nmol,3)
    I = (w[..., None] * ((r ** 2).sum(-1)[..., None, None] * np.eye(3) - r[..., :, None] * r[..., None, :])).sum(1)
    om = np.linalg.solve(I, L[..., None])[..., 0]; kr = 0.5 * (L * om).sum()
    kv = ktot - kc - kr
    Tc.append(2 * kc / (dof_c * KB_HA) if dof_c else np.nan); Tr.append(2 * kr / (dof_r * KB_HA)); Tv.append(2 * kv / (dof_v * KB_HA))
Tc, Tr, Tv = map(np.array, (Tc, Tr, Tv)); t = np.arange(len(Tc)) * a.dt_fs / 1000
nw = max(1, int(round(a.win_ps * 1000 / a.dt_fs))); nb = len(t) // nw
blk = lambda y: y[:nb * nw].reshape(nb, nw).mean(1)
np.savez(a.out, t_ps=t, T_com=Tc, T_rot=Tr, T_vib=Tv, nmol=nmol)
print(f"{a.vel}: {len(t)} frames, {nmol} molecules, dof com/rot/vib = {dof_c}/{dof_r}/{dof_v}")
print(" window(ps)   T_com   T_rot   T_vib   (vib - mean(com,rot))")
for i in range(nb):
    c, r_, v_ = blk(Tc)[i], blk(Tr)[i], blk(Tv)[i]
    if i < 10 or i % 5 == 0 or i == nb - 1:
        print(f" {i*a.win_ps:5.0f}-{(i+1)*a.win_ps:<5.0f} {c:7.1f} {r_:7.1f} {v_:7.1f}   {v_ - np.nanmean([c, r_]):+6.1f}")
h = len(t) // 2
print(f"second half means: T_com {np.nanmean(Tc[h:]) if dof_c else float('nan'):.1f}  T_rot {Tr[h:].mean():.1f}  T_vib {Tv[h:].mean():.1f} K")
