"""POV-Ray overlays for Fig. 3 (v1, fig:holes): molecular pictures of the geometries behind each panel.

Renders transparent PNGs into figures/main/fig03_overlays/ (read by scripts/make_fig03_holes_v1.py):
  dcm_eq.png       DCM at the RI-MP2-like reference geometry (r_CH ~1.09 A)
  dcm_well.png     same, one C-H rigidly stretched to the false well of the normal-mode model (1.78 A)
  aco_106.png      acetone, held-out r3 bend scan HCHsym:8-1-9 at 106 deg
  aco_46.png       same scan at 46 deg (methyl H-H collapse region)
  rp_final.png     DCM ring polymer (P=32, 300 K), final model, typical frame
  rp_nm.png        DCM ring polymer (P=32, 300 K), normal-mode model, frame of largest bead r_CH
  rp_nm600.png     DCM ring polymer (P=16, 600 K), normal-mode model, H escaping (centroid r_CH > 2 A)
Sources (absolute, cluster-local): holescan_2026-12-02 (reference monomer, PIMD npz), label/r3/data/aco_r3al.npz.
Needs ASE and POV-Ray 3.7 (micromamba env 'povray').
"""
import os, shutil, subprocess
from pathlib import Path
import numpy as np
from ase import Atoms
from ase.io import read, write

H = Path(os.environ["MLMM_ROOT"]) / "analysis"   # raw-run directory (cluster side; provenance only)
HS = H / "holescan_2026-12-02"
REPO = Path(__file__).resolve().parents[4]
OUT = REPO / "figures/main/fig03_overlays"
OUT.mkdir(parents=True, exist_ok=True)
if os.environ.get("POVRAY_BIN"): os.environ["PATH"] = os.environ["POVRAY_BIN"] + os.pathsep + os.environ["PATH"]   # optional: directory holding the povray binary
assert shutil.which("povray"), "povray not on PATH"

# muted CPK in the figure palette family (no blue): C graphite, H warm white, Cl olive, O rust
COL = {1: (0.95, 0.93, 0.90), 6: (0.33, 0.32, 0.31), 8: (0.75, 0.31, 0.18), 17: (0.47, 0.58, 0.22)}
HI = (0.79, 0.54, 0.24)   # caramel: the atoms the scan moves
RAD = {1: 0.30, 6: 0.55, 8: 0.55, 17: 0.80}


def frame(R, a, b, c):
    """Rotate so that atom a is the origin, a->b along +x, c in the xy plane."""
    R = R - R[a]
    x = R[b] / np.linalg.norm(R[b])
    y = R[c] - (R[c] @ x) * x; y /= np.linalg.norm(y)
    return R @ np.stack([x, y, np.cross(x, y)]).T


def render(name, Z, R, rot="-20x,15y,0z", trans=None, radii_scale=1.0, bonds=True, width=900, hi=()):
    at = Atoms(numbers=Z, positions=R)
    colors = [HI if i in hi else COL[int(z)] for i, z in enumerate(Z)]
    radii = [RAD[int(z)] * radii_scale for z in Z]
    kw = dict(rotation=rot, radii=radii, colors=colors, show_unit_cell=0)
    pov = dict(canvas_width=width, transparent=True, background=(1, 1, 1), camera_type="perspective angle 10", camera_dist=60.0,
               celllinewidth=0.0, textures=["jmol"] * len(Z),
               area_light=[(2.0, 3.0, 40.0), "White", 0.7, 0.7, 3, 3], depth_cueing=False)
    if trans is not None:
        pov["transmittances"] = list(trans)
    if bonds:
        from ase.io.pov import get_bondpairs
        pov["bondatoms"] = get_bondpairs(at, radius=1.15)
        pov["bondlinewidth"] = 0.16
    cwd = os.getcwd(); os.chdir(OUT)
    try:
        write(f"{name}.pov", at, format="pov", povray_settings=pov, **kw).render()
    finally:
        os.chdir(cwd)
    for ext in (".pov", ".ini"):
        p = OUT / f"{name}{ext}"
        if p.exists():
            p.unlink()
    from PIL import Image
    im = Image.open(OUT / f"{name}.png"); bb = im.getchannel("A").point(lambda a: 255 if a > 8 else 0).getbbox()
    pad = 12; im.crop((max(bb[0] - pad, 0), max(bb[1] - pad, 0), min(bb[2] + pad, im.width), min(bb[3] + pad, im.height))).save(OUT / f"{name}.png")
    print("rendered", OUT / f"{name}.png", im.size)


# --- DCM: reference monomer (C0 H1 H2 Cl3 Cl4), rigid stretch of C0-H2 (scan CH:0-2)
dcm = read(HS / "scans/dcm_ref_prod_s1.xyz")
Zd, Rd = dcm.numbers, frame(dcm.positions, 0, 2, 3)   # C-H2 along x, Cl3 in the image plane
render("dcm_eq", Zd, Rd, rot="-25x,0y,0z", hi=(2,))
u = Rd[2] / np.linalg.norm(Rd[2]); Rw = Rd.copy(); Rw[2] = 1.78 * u
render("dcm_well", Zd, Rw, rot="-25x,0y,0z", hi=(2,))

# --- acetone: held-out r3 bend scan, coordinate HCHsym:8-1-9 (C1 methyl, H8 and H9 bent together)
z = np.load(H / "mp2_dataset_2026-12-02/label/r3/data/aco_r3al.npz", allow_pickle=True)
m = np.where(z["coord"] == "HCHsym:8-1-9")[0]
for th in (106, 46):
    i = m[np.argmin(abs(z["theta_scan"][m] - th))]
    n = int(z["N"][i]); Za, Ra = z["Z"][i][:n], z["R"][i][:n]
    Ra = frame(Ra, 0, 3, 1)                           # C0 -> O3 along x, bent methyl C1 in the image plane
    render(f"aco_{th}", Za, Ra, rot="-35x,0y,0z", hi=(8, 9))

# --- ring polymers: all beads drawn, heavy atoms opaque at bead positions too (they barely spread)
def ring(name, f, rep, fr, P_scale=0.55):
    d = np.load(HS / f); X = d["frames"][fr, rep]       # (P, 5, 3)
    Zr = d["Z"]; P = X.shape[0]
    cen = X.mean(0)
    X = X - cen[0]                                       # C centroid at origin
    rH = np.linalg.norm(cen[1:3] - cen[0], axis=-1); hb = 1 + int(np.argmax(rH))
    Rc = frame(cen - cen[0], 0, hb, 3)                   # as dcm_eq: longer C-H along +x, Cl3 in the image plane
    rotm = np.linalg.lstsq(cen - cen[0], Rc, rcond=None)[0]
    X = X @ rotm
    # heavy atoms: centroid positions; hydrogens: every bead, translucent
    Zh = [6, 17, 17]; Rh = [X[:, 0].mean(0), X[:, 3].mean(0), X[:, 4].mean(0)]
    Zb = [1] * (2 * P); Rb = list(X[:, 1]) + list(X[:, 2])
    Zall = np.array(Zh + Zb); Rall = np.array(Rh + Rb)
    tr = [0.0] * 3 + [0.45] * (2 * P)
    render(name, Zall, Rall, rot="-25x,0y,0z", trans=tr, radii_scale=1.0, bonds=False, hi=tuple(range(3 + (hb - 1) * P, 3 + hb * P)))
    r = np.linalg.norm(d["frames"][fr, rep][:, 1:3] - d["frames"][fr, rep][:, 0:1], axis=-1)
    print(f"  {name}: frame {fr} rep {rep} max bead r_CH {r.max():.2f} A, centroid {r.mean(0).max():.2f} A")


ring("rp_final", "pimd_final/f1_pimd32_H_300.npz", 0, 2000)
ring("rp_nm", "pimd/s1_pimd32_H_300.npz", 0, 3361)
d = np.load(HS / "pimd/s1_pimd16_H_600.npz"); fr = d["frames"][:, 2]
cen = np.linalg.norm(fr[:, :, 1:3].mean(1) - fr[:, :, 0].mean(1)[:, None], axis=-1).max(1)
ring("rp_nm600", "pimd/s1_pimd16_H_600.npz", 2, int(np.argmax(cen > 2.0)))
