#!/usr/bin/env python3
"""Build N-1 / N+1 molecule liquid boxes (CHARMM EXT PSF + CRD) from an equilibrated N-molecule box (pure single-species liquid).
usage: pm1_build.py <src.psf> <src.crd> <L> <atoms_per_mol> <minus|plus> <out_prefix> [seed=1]
 minus: drop the LAST molecule.
 plus : append a rigid copy of the last molecule (relaxed liquid geometry) placed at the largest void of the periodic box (grid scan, 0.5 A),
        with the orientation (of 4000 random ones) that maximises the minimum atom-atom distance to all existing atoms (minimum image).
All topology (bonds, angles, dihedrals, impropers, donors, acceptors, groups) is replicated per molecule; MD relaxation is left to the run protocol.
Writes <out_prefix>.psf/.crd and <out_prefix>.json (N, L, min distance, void position)."""
import sys, json, re
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

psf, crd, L, apm, mode, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
seed = int(sys.argv[7]) if len(sys.argv) > 7 else 1
rng = np.random.default_rng(seed)
_TOK = re.compile(r"\S+")

def crd_line(line, idx, rid, xyz=None):
    sp = [m.span() for m in _TOK.finditer(line)]
    reps = {0: str(idx), 1: str(rid), 8: str(rid)}
    if xyz is not None:
        reps.update({4: f"{xyz[0]:.10f}", 5: f"{xyz[1]:.10f}", 6: f"{xyz[2]:.10f}"})
    o = line
    for t in sorted(reps, reverse=True):
        a = sp[t - 1][1] if t > 0 else 0
        e = sp[t][1]
        o = o[:a] + reps[t].rjust(e - a) + o[e:]
    return o

cl = open(crd).read().split("\n")
hdr = [l for l in cl if l.startswith("*")]
body = [l for l in cl if l.strip() and not l.startswith("*")]
nat = int(body[0].split()[0]); rows = body[1:1 + nat]
X = np.array([[float(r.split()[4]), float(r.split()[5]), float(r.split()[6])] for r in rows])
nm = nat // apm
assert nm * apm == nat
# new molecule list: source molecule index per new molecule
if mode == "minus":
    src = list(range(nm - 1)); newX = X[: (nm - 1) * apm].copy(); info = {}
elif mode == "plus":
    donor = X[(nm - 1) * apm:].copy(); donor -= donor.mean(0)
    Xw = np.mod(X, L)
    tree = cKDTree(Xw, boxsize=L)
    g = np.arange(0.25, L, 0.5)
    G = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    d, _ = tree.query(G, workers=-1)
    cand = G[np.argsort(-d)[:60]]
    best = (-1.0, None, None)
    for c in cand:
        Rs = R.random(4000, random_state=int(rng.integers(1 << 30)))
        for q in range(0, 4000, 500):
            pos = np.einsum("rij,aj->rai", Rs[q:q + 500].as_matrix(), donor) + c      # (r, apm, 3)
            dm, _ = tree.query(np.mod(pos.reshape(-1, 3), L), workers=-1)
            dm = dm.reshape(len(pos), apm).min(1)
            k = int(np.argmax(dm))
            if dm[k] > best[0]:
                best = (float(dm[k]), pos[k].copy(), c.copy())
    newX = np.vstack([X, best[1]]); src = list(range(nm)) + [nm - 1]
    info = {"min_dist_A": best[0], "void_xyz": best[2].tolist(), "grid_best_void_dist_A": float(d.max())}
else:
    raise SystemExit("mode minus|plus")
nn = len(src); nnat = nn * apm

lines = open(psf).read().split("\n")
sec = {}
for i, l in enumerate(lines):
    if "!N" in l and l.strip().split()[0].isdigit():
        sec[l.split("!")[1].split(":")[0].split()[0]] = i
order = sorted(sec.values())
a0 = sec["NATOM"] + 1
ol = lines[:sec["NATOM"]]
atoms_out = []
for j, s in enumerate(src):
    for a in range(apm):
        al = lines[a0 + s * apm + a]
        atoms_out.append(f"{j * apm + a + 1:10d}" + al[10:20] + f"{j + 1:<8d}" + al[28:])
ol.append(f"{nnat:10d} !NATOM"); ol += atoms_out; ol.append("")

def read_section(name, size):
    s = sec[name]; cnt = int(lines[s].split()[0]); nxt = min(v for v in order if v > s)
    data = []; per = None; j = s + 1
    while j < nxt and len(data) < cnt * size:
        r = lines[j].split()
        if r:
            per = per or len(r); data += [int(x) for x in r]
        j += 1
    return (np.array(data).reshape(cnt, size) if cnt else np.zeros((0, size), int)), per or 8, s

def per_mol(d, s_mol):
    """entries whose positive atoms all lie in molecule s_mol (1-based atom idx)."""
    lo, hi = s_mol * apm + 1, (s_mol + 1) * apm
    pos = d > 0
    inside = np.where(pos, (d >= lo) & (d <= hi), True).all(1) & pos.any(1)
    return d[inside]

for name, size in [("NBOND", 2), ("NTHETA", 3), ("NPHI", 4), ("NIMPHI", 4), ("NDON", 2), ("NACC", 2)]:
    if name not in sec: continue
    d, per, s = read_section(name, size)
    outd = []
    cache = {}
    for j, sm in enumerate(src):
        if sm not in cache: cache[sm] = per_mol(d, sm)
        e = cache[sm]
        shift = (j - sm) * apm
        outd.append(np.where(e > 0, e + shift, 0))
    dd = np.vstack(outd) if outd else np.zeros((0, size), int)
    ol.append(f"{len(dd):10d} !{lines[s].split('!')[1]}")
    if len(dd) == 0: ol.append("")
    fl = dd.reshape(-1)
    for q in range(0, len(fl), per):
        ol.append("".join(f"{int(x):10d}" for x in fl[q:q + per]))
    ol.append("")
ol.append(lines[sec["NNB"]]); ol.append("")
ol += ["".join(f"{0:10d}" for _ in range(min(8, nnat - q))) for q in range(0, nnat, 8)]; ol.append("")
if "NGRP" in sec:
    sg = sec["NGRP"]; ng = int(lines[sg].split()[0]); data = []; j = sg + 1
    while len(data) < ng * 3:
        data += [int(x) for x in lines[j].split()]; j += 1
    gg = np.array(data).reshape(ng, 3); outg = []
    for j, sm in enumerate(src):
        e = gg[(gg[:, 0] >= sm * apm) & (gg[:, 0] < (sm + 1) * apm)].copy(); e[:, 0] += (j - sm) * apm; outg.append(e)
    g = np.vstack(outg)
    ol.append(f"{len(g):10d} {int(lines[sg].split()[1]):9d} !NGRP NST2")
    fl = g.reshape(-1)
    for q in range(0, len(fl), 9):
        ol.append("".join(f"{int(x):10d}" for x in fl[q:q + 9]))
    ol.append("")
ol += [f"{0:10d}{0:10d} !NUMLP NUMLPH", "", f"{0:10d} !NCRTERM: cross-terms", ""]
open(out + ".psf", "w").write("\n".join(ol) + "\n")
oc = list(hdr) + [f"{nnat:12d}  EXT"]
for j, s in enumerate(src):
    for a in range(apm):
        oc.append(crd_line(rows[s * apm + a], j * apm + a + 1, j + 1, newX[j * apm + a]))
open(out + ".crd", "w").write("\n".join(oc) + "\n")
info.update(mode=mode, n_mol=nn, n_atoms=nnat, L_A=L, seed=seed)
json.dump(info, open(out + ".json", "w"), indent=1)
print(json.dumps(info))
