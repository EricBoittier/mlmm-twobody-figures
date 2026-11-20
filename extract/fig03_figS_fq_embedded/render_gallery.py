# Provenance copy (not run by reproduce_all.py); machine paths replaced by <MLMM_ROOT> (original analysis tree) and <home>.
"""POV-Ray renders for the DMC hole-repair figure (house recolour, fixed scale/orientation, transparent bg).
Same pipeline as training/acodcm_mp2/dmc/render_dmc.py (scene() from mmml-livebox), but with a fixed orthographic
field of view (so all cells share one Angstrom/pixel scale), no shadow-catcher plane, palette-matched atoms,
magenta rod on the shortest H...H pair."""
import re, subprocess, sys, json
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, "<home>/mmml-livebox")
import scripts.render_povray_style_catalog as RP
from ase import Atoms
POVRAY = "<home>/micromamba/envs/povray/bin/povray"
POV_INC = "<home>/micromamba/envs/povray/share/povray-3.7/include"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
HERE = Path(__file__).resolve().parent
OUT = HERE / "work/renders"; OUT.mkdir(parents=True, exist_ok=True)
# palette-matched atoms: C ink-grey, H cream, Cl moss (house #6B7F2A)
RP.COLORS.update({"C": (0.18, 0.20, 0.23), "H": (0.95, 0.92, 0.86), "Cl": (0.36, 0.45, 0.10)})
PX_PER_A = 110            # identical pixels per Angstrom for every render
ASPECT = 0.72             # canvas height / width


def shortest_hh(X, Z):
    h = np.where(Z == 1)[0]; best = (9e9, None)
    for a in range(len(h)):
        for b in range(a + 1, len(h)):
            d = np.linalg.norm(X[h[a]] - X[h[b]])
            if d < best[0]: best = (d, (h[a], h[b]))
    return best


def _rot_to(u, v):
    u = u / np.linalg.norm(u); v = v / np.linalg.norm(v); ax = np.cross(u, v); sn = np.linalg.norm(ax); c = float(u @ v)
    if sn < 1e-9: return np.eye(3) if c > 0 else -np.eye(3)
    k = ax / sn; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + sn * K + (1 - c) * K @ K


def orient(X, pair, Z):
    """Pair exactly perpendicular to the view direction (screen-horizontal), heavy-atom centroid screen-up."""
    X = X - X.mean(0)
    cam = np.array([1.15, 0.80, -2.7]); d = -cam / np.linalg.norm(cam)
    right = np.cross([0, 1.0, 0], d); right /= np.linalg.norm(right)
    up = np.cross(d, right)
    R1 = _rot_to(X[pair[1]] - X[pair[0]], right); X = X @ R1.T
    mid = 0.5 * (X[pair[0]] + X[pair[1]]); hv = X[Z > 1].mean(0) - mid
    hp = hv - (hv @ right) * right                      # part perpendicular to the pair axis
    ang = np.arctan2(np.dot(np.cross(hp, up), right), hp @ up) if np.linalg.norm(hp) > 1e-6 else 0.0
    # rotate about `right` by +ang so hp lands on `up`
    k = right; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R2 = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
    X = X @ R2.T
    k = up; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); t = np.radians(40)   # unfold Cl...Cl
    X = X @ (np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K).T
    return X - X.mean(0)


def render(X, Z, name, fov=7.0, aspect=ASPECT, rod=True, rod_r=0.15):
    W = int(round(fov * PX_PER_A)); H_ = int(round(W * aspect)); FOV = fov
    png = OUT / f"{name}.png"
    X = np.asarray(X, float); Z = np.asarray(Z)
    d, pair = shortest_hh(X, Z)
    Xo = orient(X, pair, Z)
    atoms = Atoms(numbers=Z, positions=Xo)
    txt = RP.scene(atoms, "glossy", "", vectors=False, geometry=False, font=FONT, width=W, height=H_, frame_scale=1.0)
    txt = "\n".join(l for l in txt.split("\n") if not l.startswith("plane {"))      # no shadow-catcher grey
    m = re.search(r"camera \{ orthographic location <([^>]*)> look_at <0,0,0> right x\*([0-9.eE+-]+) up y\*([0-9.eE+-]+) \}", txt)
    dist = float(np.linalg.norm([float(t) for t in m.group(1).split(",")]))
    ang = 2 * np.degrees(np.arctan(FOV / 2 / dist))
    new = f"camera {{ orthographic location <{m.group(1)}> look_at <0,0,0> angle {ang:.4f} right x*{FOV} up y*{FOV*H_/W:.4f} }}"
    txt = txt.replace(m.group(0), new)
    c = Xo - Xo.mean(0)
    if rod:
        a, b = c[pair[0]], c[pair[1]]
        txt += (f"\ncylinder {{ <{a[0]:.4f},{a[1]:.4f},{a[2]:.4f}>, <{b[0]:.4f},{b[1]:.4f},{b[2]:.4f}>, {rod_r} "
                "pigment { color rgbt <0.86,0.10,0.62,0.25> } finish { diffuse 0.6 phong 0.5 } no_shadow }\n")
    pov = OUT / f"{name}.pov"; pov.write_text(txt)
    subprocess.run([POVRAY, f"+I{pov.name}", f"+O{png.name}", f"+W{W}", f"+H{H_}", "+A0.1", "+UA", "+FN", "-D",
                    f"+L{POV_INC}", "Display=Off"], cwd=OUT, check=True, capture_output=True)
    return png, d


if __name__ == "__main__":
    TL = Path("<MLMM_ROOT>/training/acodcm_mp2")
    t = np.load(TL / "hole_tl/data/dcm_hole_test.npz", allow_pickle=True)
    info = {}
    for key, idx in (("ordinary", 25), ("monohole", 21), ("dimerhole", 0)):
        n = t["N"][idx]; p, d = render(t["R"][idx][:n], t["Z"][idx][:n], key, fov=(12.0 if n==10 else 7.0), aspect=(1.0 if n==10 else ASPECT), rod_r=(0.30 if n==10 else 0.15)); info[key] = dict(idx=int(idx), hh=float(d), png=str(p))
    r = np.load(TL / "dmc/runs/dcm/mono_w/hole_transfer_o1c150_lr5e-4_w20k_dt5_s0/dmc.npz")
    R, Z, V = r["R"], r["Z"], r["V"]
    best = min(range(len(R)), key=lambda i: shortest_hh(R[i], Z)[0])
    p, d = render(R[best], Z, "repaired_walker"); info["repaired_walker"] = dict(idx=int(best), hh=float(d), V_kcal=float(V[best] * 627.5095), png=str(p))
    # scan path insets (S10 held-out transfer path)
    s10 = json.load(open("<MLMM_ROOT>/handoff/pbc_mlmm_2026-09-26/results/s10_hole_path.json"))
    sc = s10["transfer"]["scan"]; Zs = np.array([6, 1, 1, 17, 17])
    ev = json.load(open(TL / "hole_tl/results/eval_o1c150_lr5e-4.json"))["transfer_path"]["hh"]
    for k in (0, 12, 22):
        X = np.array(sc[k]["X"]); p, d = render(X, Zs, f"scan{k}"); info[f"scan{k}"] = dict(k=k, hh=float(d), eval_hh=ev[k], png=str(p))
    json.dump(info, open(HERE / "work/render_info.json", "w"), indent=1); print(json.dumps(info, indent=1))
