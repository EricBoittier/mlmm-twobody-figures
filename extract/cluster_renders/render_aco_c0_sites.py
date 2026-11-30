"""POV-Ray render of acetone conformer 0 with fine-tuned n=3 DCMnet sites (positive dark purple, negative light purple; radius ~ |q|).
Same pipeline as render_gallery.py (scene() from mmml-livebox, fixed orthographic FOV, no shadow plane, transparent bg)."""
import re, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "<mmml-livebox>")
import scripts.render_povray_style_catalog as RP
from ase import Atoms
POVRAY = "<micromamba>/envs/povray/bin/povray"
POV_INC = "<micromamba>/envs/povray/share/povray-3.7/include"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
RP.COLORS.update({"C": (0.18, 0.20, 0.23), "O": (0.42, 0.45, 0.50), "H": (0.95, 0.92, 0.86)})
CAR, TEAL = (0.290, 0.102, 0.243), (0.831, 0.639, 0.784)    # dark / light DCMnet purple (figstyle q_ft4, q_released): q>0, q<0
d = np.load("data/analysis/dcmnet_rescore/v2/charges_120.npz")
ic = 0
Z = d["Z"]; R = d["R"][ic].astype(float); q = d["q_n3_cgenff"][ic].astype(float); P = d["p_n3_cgenff"][ic].astype(float)
keep = np.abs(q) > 1e-6; q = q[keep]; P = P[keep]
c0 = R.mean(0); R = R - c0; P = P - c0
# orientation: principal axes -> screen right / up / toward camera, then a modest tilt so depth reads
u, s, vt = np.linalg.svd(R); A = vt.copy()
if np.linalg.det(A) < 0: A[2] *= -1
def rot(ax, t):
    ax = np.array(ax, float); ax /= np.linalg.norm(ax); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
cam = np.array([1.15, 0.80, -2.7]); dirv = -cam / np.linalg.norm(cam)
right = np.cross([0, 1.0, 0], dirv); right /= np.linalg.norm(right); up = np.cross(dirv, right)
B = np.stack([right, up, -dirv])                 # screen basis (rows)
M = B.T @ A                                      # maps molecule principal coords into world
tilt = rot(right, np.radians(float(sys.argv[2]) if len(sys.argv) > 2 else 28)) @ rot(up, np.radians(float(sys.argv[3]) if len(sys.argv) > 3 else 25))
T = lambda X: (tilt @ (M @ (X @ A.T).T)).T if False else ((X @ A.T) @ M.T) @ tilt.T
Xo, Po = T(R), T(P)
FOV, PXA = 6.4, 260
W = int(FOV * PXA); H = W
atoms = Atoms(numbers=Z, positions=Xo)
txt = RP.scene(atoms, "glossy", "", vectors=False, geometry=False, font=FONT, width=W, height=H, frame_scale=1.0)
txt = "\n".join(l for l in txt.split("\n") if not l.startswith("plane {"))
m = re.search(r"camera \{ orthographic location <([^>]*)> look_at <0,0,0> right x\*([0-9.eE+-]+) up y\*([0-9.eE+-]+) \}", txt)
dist = float(np.linalg.norm([float(t) for t in m.group(1).split(",")]))
ang = 2 * np.degrees(np.arctan(FOV / 2 / dist))
txt = txt.replace(m.group(0), f"camera {{ orthographic location <{m.group(1)}> look_at <0,0,0> angle {ang:.4f} right x*{FOV} up y*{FOV:.4f} }}")
txt = re.sub(r"(sphere \{ <[^>]*>, )([0-9.]+)", lambda mm: mm.group(1) + f"{float(mm.group(2))*0.85:.4f}", txt)
txt = "\n".join(re.sub(r"color rgb <([^>]*)>", r"color rgbt <\1,0.30>", l) if l.startswith("sphere") else l for l in txt.split("\n"))
txt = txt.replace(", 0.105 pigment", ", 0.06 pigment")
# NB: scene() centred atoms on their mean; sites must use the same centre
cen = Xo.mean(0)
qmax = np.abs(q).max()
for p, qq in zip(Po - cen, q):
    r = 0.08 + 0.20 * np.sqrt(abs(qq) / qmax); col = CAR if qq > 0 else TEAL
    txt += (f"\nsphere {{ <{p[0]:.4f},{p[1]:.4f},{p[2]:.4f}>, {r:.4f} texture {{ pigment {{ color rgbt <{col[0]},{col[1]},{col[2]},0.20> }} finish {{ phong 0.6 phong_size 60 diffuse 0.7 }} }} no_shadow }}\n")
pov = OUT / "aco_c0_sites.pov"; pov.write_text(txt)
subprocess.run([POVRAY, f"+I{pov.name}", "+Oaco_c0_sites.png", f"+W{W}", f"+H{H}", "+A0.1", "+UA", "+FN", "-D", f"+L{POV_INC}", "Display=Off"], cwd=OUT, check=True, capture_output=True)
print("ok", W, H, len(q), "sites, qmax", qmax)
