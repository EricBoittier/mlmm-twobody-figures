"""POV-Ray pictograms of acetone for Fig. 6a' (gas vs liquid C=O stretch). Schematic only; not used for any number.
Input : aco_shell_s4.xyz (this directory): one ML/MM NpT acetone frame (t = 500 ps), central molecule + its 8 nearest neighbours,
        atom coordinates taken from the existing shell render $MLMM_ROOT/analysis/aco_npt_live/img/shell_s4.pov (no MD re-run).
Output: aco_gas.png (central molecule alone), aco_liquid.png (same molecule with its first shell, neighbours translucent).
Both scenes use the same rotation (C=O of the central molecule along +y), camera and lights; arrows mark the C=O stretch.
Usage : python render_ir_acetone.py [--povray /path/to/povray]   (POV-Ray 3.7; about 2 s per image)"""
import argparse, json, subprocess, shutil
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument('--povray', default=shutil.which('povray') or 'povray'); ap.add_argument('--size', type=int, default=900)
args = ap.parse_args()

lines = (HERE / 'aco_shell_s4.xyz').read_text().splitlines()
n = int(lines[0]); el = []; X = []
for l in lines[2:2 + n]:
    s = l.split(); el.append(s[0]); X.append([float(v) for v in s[1:4]])
el = np.array(el); X = np.array(X); mol = np.arange(n) // 10            # 10 atoms per molecule, order O, C(=O), C, C, 6 H
com = np.array([X[mol == m].mean(0) for m in range(mol.max() + 1)])
cen = int(np.argmin(np.linalg.norm(com - com.mean(0), axis=1)))           # central molecule: closest to the cluster centroid
Xc = X[mol == cen]; O, C1, Ca, Cb = Xc[0], Xc[1], Xc[2], Xc[3]
ey = (O - C1) / np.linalg.norm(O - C1); ez = np.cross(Ca - C1, Cb - C1); ez -= ez.dot(ey) * ey; ez /= np.linalg.norm(ez); ex = np.cross(ey, ez)
R = np.array([ex, ey, ez]); Y = (X - C1) @ R.T                            # central C=O along +y, molecular plane = image plane
# tilt slightly so the methyl H's read as 3D
th = np.radians(18); Rt = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]]); Y = Y @ Rt.T
th = np.radians(-12); Rx = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]]); Y = Y @ Rx.T

COL = {'O': (0.86, 0.16, 0.13), 'C': (0.30, 0.31, 0.34), 'H': (0.90, 0.90, 0.92)}
RAD = {'O': 0.36, 'C': 0.38, 'H': 0.23}
ML = tuple(int('B4581B'[i:i + 2], 16) / 255 for i in (0, 2, 4))
FIN = 'finish { ambient 0.18 diffuse 0.70 specular 0.45 roughness 0.015 phong 0.2 }'


def bonds(idx):
    out = []
    for i in idx:
        for j in idx:
            if j <= i or mol[i] != mol[j]:
                continue
            d = np.linalg.norm(X[i] - X[j]); lim = 1.25 if 'H' in (el[i], el[j]) else 1.75
            if d < lim:
                out.append((i, j))
    return out


def v(p):
    return f'<{p[0]:.4f},{p[1]:.4f},{p[2]:.4f}>'


CAM = [None]


def scene(include, halfw):
    idx = [i for i in range(n) if mol[i] in include]
    cx, cy = 0.5 * (Y[idx, 0].min() + Y[idx, 0].max()), 0.5 * (Y[idx, 1].min() + Y[idx, 1].max())
    halfw = max(halfw, 0.5 * max(np.ptp(Y[idx, 0]), np.ptp(Y[idx, 1])) + 0.5)
    CAM[0] = (cx, cy, halfw)
    s = ['#version 3.7;', 'global_settings { assumed_gamma 1.0 }', 'background { rgbt <1,1,1,1> }',
         f'camera {{ orthographic location <{cx:.3f},{cy:.3f},-40> look_at <{cx:.3f},{cy:.3f},0> right x*{2 * halfw:.3f} up y*{2 * halfw:.3f} }}',
         'light_source { <-20,30,-40> color rgb 0.95 area_light <4,0,0>,<0,4,0>,4,4 adaptive 1 jitter }',
         'light_source { <30,5,-30> color rgb 0.35 shadowless }']
    for i in idx:
        t = 0.0 if mol[i] == cen else 0.55
        c = COL[el[i]]
        s.append(f'sphere {{ {v(Y[i])}, {RAD[el[i]]} pigment {{ rgbt <{c[0]},{c[1]},{c[2]},{t}> }} {FIN} no_shadow }}' if t else
                 f'sphere {{ {v(Y[i])}, {RAD[el[i]]} pigment {{ rgb <{c[0]},{c[1]},{c[2]}> }} {FIN} }}')
    for i, j in bonds(idx):
        t = 0.0 if mol[i] == cen else 0.55; m = 0.5 * (Y[i] + Y[j]); r = 0.11
        for a, b, e in ((Y[i], m, el[i]), (m, Y[j], el[j])):
            c = COL[e]; s.append(f'cylinder {{ {v(a)}, {v(b)}, {r} pigment {{ rgbt <{c[0]},{c[1]},{c[2]},{t}> }} {FIN} {"no_shadow" if t else ""} }}')
    # C=O stretch: double-headed arrow beyond O (up) and below the carbonyl C (down), in the ML/MM colour
    o, c1 = Y[mol == cen][0], Y[mol == cen][1]; u = (o - c1) / np.linalg.norm(o - c1)
    for base, sgn in ((o + 0.48 * u, 1), (c1 - 0.50 * u, -1)):
        tip = base + sgn * 0.85 * u; neck = base + sgn * 0.45 * u
        s.append(f'cylinder {{ {v(base)}, {v(neck)}, 0.075 pigment {{ rgb <{ML[0]:.3f},{ML[1]:.3f},{ML[2]:.3f}> }} {FIN} }}')
        s.append(f'cone {{ {v(neck)}, 0.20, {v(tip)}, 0 pigment {{ rgb <{ML[0]:.3f},{ML[1]:.3f},{ML[2]:.3f}> }} {FIN} }}')
    return '\n'.join(s) + '\n'


# neighbours: the 8 molecules of the shell; keep those whose centroid lies within 4.8 A of the central centroid (first shell)
dcen = np.linalg.norm(com - com[cen], axis=1); shell = [m for m in range(len(com)) if dcen[m] < 4.8]
info = {'source': '$MLMM_ROOT/analysis/aco_npt_live/img/shell_s4.pov (ML/MM NpT acetone, t = 500 ps, central molecule + 8 nearest neighbours)',
        'renderer': 'POV-Ray 3.7.0.8, orthographic, transparent background (+UA)', 'central_molecule': cen,
        'neighbours_drawn_liquid': [int(m) for m in shell if m != cen], 'neighbour_centroid_distances_A': {int(m): round(float(dcen[m]), 2) for m in shell if m != cen},
        'purpose': "schematic pictograms for Fig. 6a' (C=O stretch, gas vs liquid); arrows are symbolic, not displacement amplitudes"}
for name, inc, hw in (('aco_gas', [cen], 3.0), ('aco_liquid', shell, 5.0)):
    (HERE / f'{name}.pov').write_text(scene(inc, hw))
    subprocess.run([args.povray, f'+I{name}.pov', f'+O{name}.png', f'+W{args.size}', f'+H{args.size}', '+UA', '+A0.1', '-D', '-V'], cwd=HERE, check=True, capture_output=True)
    from PIL import Image                                                  # crop the transparent margin (keeps the pixel scale)
    im = Image.open(HERE / f'{name}.png'); bb = im.getchannel('A').point(lambda t: 255 if t > 8 else 0).getbbox()
    bb = (max(bb[0] - 6, 0), max(bb[1] - 6, 0), min(bb[2] + 6, im.width), min(bb[3] + 6, im.height)); im.crop(bb).save(HERE / f'{name}.png')
    info[name] = {'png': f'{name}.png', 'pov': f'{name}.pov', 'crop_box_px': list(bb), 'A_per_px': round(2 * CAM[0][2] / args.size, 6), 'centre_A': [round(CAM[0][0], 3), round(CAM[0][1], 3)], 'half_width_A': round(CAM[0][2], 3), 'pixels': args.size,
                  'central_C_A': [round(float(Y[mol == cen][1][0]), 3), round(float(Y[mol == cen][1][1]), 3)]}
(HERE / 'render_info.json').write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
